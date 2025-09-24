#!/usr/bin/env python3
"""
MMLU-Redux 2.0 evaluator with interactive game mode.

Options:
  --prefetch : download all subjects to HF cache then exit
  --resume   : skip subjects whose JSONL already exists
  -t N       : cap thinking tokens (default 512)

Example:
    python run_mmlu_r_3.py --prefetch
    python run_mmlu_r_3.py --resume
    python run_mmlu_r_3.py -t 2048
"""

import os
import sys
import json
import argparse
import signal
import shutil
import textwrap
import time
import traceback
import random
import threading
import platform
from pathlib import Path
from typing import Iterator, List, Dict, Optional, Tuple
from datetime import datetime
import sys

# --- Debug Logging Setup ---
# To enable, run with --debug flag. All debug output is written to mmlu_debug.log
DEBUG_MODE = "--debug" in sys.argv
LOG_FILE = "mmlu_debug.log"

if DEBUG_MODE:
    with open(LOG_FILE, "w") as f:
        f.write(f"--- MMLU Redux Debug Log ---\n")
        f.write(f"Start time: {datetime.now().isoformat()}\n")
        f.write("--------------------------------\n")

def debug_print(message):
    """Writes a message to the debug log file if debug mode is enabled."""
    if DEBUG_MODE:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            # Basic cleaning of non-printable chars that might come from model output
            printable_message = "".join(
                c for c in str(message) if c.isprintable() or c in "\n\r\t"
            )
            f.write(f"{datetime.now().isoformat()} - {printable_message}\n")

debug_print("Standard libs imported.")

import httpx
debug_print("httpx imported.")
import tiktoken
debug_print("tiktoken imported.")
from datasets import load_dataset, get_dataset_config_names, DownloadMode
debug_print("datasets imported.")
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    Progress,
    BarColumn,
    TimeRemainingColumn,
    TimeElapsedColumn,
    TextColumn,
)
from rich.text import Text
from rich.table import Table
from rich.align import Align
debug_print("rich imported.")

# Try to initialize pygame for gamepad support
PYGAME_AVAILABLE = False
pygame = None
debug_print("Before pygame block.")
try:
    import pygame as _pygame
    debug_print("pygame imported.")

    pygame = _pygame
    pygame.init()
    debug_print("pygame.init() called.")
    pygame.joystick.init()
    debug_print("pygame.joystick.init() called.")
    PYGAME_AVAILABLE = True
except Exception as e:  # Broadly catch any issue with pygame
    debug_print(f"Pygame init failed: {e}")
    PYGAME_AVAILABLE = False
debug_print("After pygame block.")

# Try to import keyboard for better key handling
debug_print("Before keyboard block.")
KEYBOARD_AVAILABLE = False
# The 'keyboard' library can be unstable on macOS, causing bus errors.
# We will disable it on Darwin and use the termios fallback.
if platform.system() != "Darwin":
    try:
        import keyboard
        debug_print("keyboard imported.")
        KEYBOARD_AVAILABLE = True
    except ImportError:
        debug_print("keyboard import failed.")
        KEYBOARD_AVAILABLE = False

if not KEYBOARD_AVAILABLE:
    # Fallback to basic input for non-Windows systems
    if platform.system() != "Windows":
        import termios, tty, select
        debug_print("termios fallback imported.")
debug_print("After keyboard block.")

# PyObjC support removed in favor of cross-platform pygame.
PYOBJC_AVAILABLE = False

# ───────── CLI ──────────
debug_print("Setting up argparse.")
parser = argparse.ArgumentParser()
parser.add_argument(
    "--prefetch", action="store_true", help="download all subjects then exit"
)
parser.add_argument(
    "--resume",
    action="store_true",
    help="skip subjects already processed (jsonl exists)",
)
parser.add_argument(
    "-t", "--think-max", type=int, default=1024, help="max thinking tokens (default 1024)"
)
parser.add_argument(
    "--debug", action="store_true", help="Enable step-by-step debug output"
)
args = parser.parse_args()
debug_print("Args parsed.")

CONSOLE = Console()
debug_print("Rich Console initialized.")


# ───────── CONSTANTS ─────
ENDPOINT = os.getenv("LLM_ENDPOINT", "http://127.0.0.1:1234/v1/chat/completions")
MODEL = "qwen-30b-a3b"
TEMPERATURE = 0.7
THINK_MAX = args.think_max
THINK_STOP = "STOP"
THINK_HEIGHT = 48
QUESTION_HEIGHT = 11
ANSWER_HEIGHT = 3
RETRIES = 3
WRAP_WIDTH = shutil.get_terminal_size((80, 24)).columns - 4

ENC = tiktoken.get_encoding("cl100k_base")
debug_print("tiktoken encoder loaded.")
OUT_DIR = Path("mmlu_runs")
OUT_DIR.mkdir(exist_ok=True)
signal.signal(signal.SIGINT, lambda *_: (CONSOLE.print("\n[red]Abort"), sys.exit(1)))
# Art Messages """
WIN_MESSAGES = [
    """
  🎉 VICTORY! 🎉
    ╔══════════════════════════╗
    ║  YOU > SILICON BRAIN!    ║
    ║  The machines bow down!  ║
    ╚══════════════════════════╝
    """,
    """
    💪 HUMAN SUPREMACY! 💪
    ┌─────────────────────────┐
    │ Skynet postponed again! │
    │ Sarah Connor is proud!  │
    └─────────────────────────┘
    """,
    """
    🧠 BIG BRAIN TIME! 🧠
    ╭───────────────────────╮
    │ CPU: "I'm not even mad│
    │       that's amazing" │
    ╰───────────────────────╯
    """,
    """
    🏆 CHAMPION! 🏆
    ┏━━━━━━━━━━━━━━━━━━━━━┓
    ┃ You've got more IQ  ┃
    ┃ than a GPU cluster! ┃
    ┗━━━━━━━━━━━━━━━━━━━━━┛
    """,
    """
    🎯 NAILED IT! 🎯
    ╔═══════════════════════╗
    ║ AI: "gg no re"        ║
    ║ You: "ez clap"        ║
    ╚═══════════════════════╝
    """,
]

LOSE_MESSAGES = [
    """
    🤖 AI WINS! 🤖
    ╔════════════════════════╗
    ║ Don't worry, it can't  ║
    ║ feel satisfaction yet! ║
    ╚════════════════════════╝
    """,
    """
    💻 SILICON VICTORY! 💻
    ┌───────────────────────┐
    │ "I'll be back"        │
    │ - You, probably       │
    └───────────────────────┘
    """,
    """
    🔌 PLUGGED IN! 🔌
    ╭─────────────────────────╮
    │ The matrix has you...   │
    │ ...at trivia night      │
    ╰─────────────────────────╯
    """,
    """
    📊 CALCULATED! 📊
    ┏━━━━━━━━━━━━━━━━━━━━━━┓
    ┃ AI: "Beep boop, GG"   ┃
    ┃ Translation: "rekt"   ┃
    ┗━━━━━━━━━━━━━━━━━━━━━━┛
    """,
    """
    🎮 GAME OVER! 🎮
    ╔═══════════════════════╗
    ║ Press F to pay        ║
    ║ respects to humanity  ║
    ╚═══════════════════════╝
    """,
]

TIE_MESSAGES = [
    """
    🤝 IT'S A TIE! 🤝
    ╔═══════════════════════╗
    ║ Perfectly balanced,   ║
    ║ as all things should  ║
    ║ be...                 ║
    ╚═══════════════════════╝
    """,
    """
    ⚖️ DRAW! ⚖️
    ┌───────────────────────┐
    │ You're equally smart! │
    │ Now kiss?             │
    └───────────────────────┘
    """,
    """
    🎭 STALEMATE! 🎭
    ╭─────────────────────────╮
    │ Human == Machine        │
    │ The singularity is now! │
    ╰─────────────────────────╯
    """,
]

# ───────── Button mappings ─────
DUALSENSE_MAP = {  # physical-button-index : answer-letter
    2: "A",  # square  ▢
    3: "B",  # triangle △
    0: "C",  # cross   ✕
    1: "D",  # circle  ◯
    11: "E",  # R3      (only if 5th choice exists)
}
XBOX_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}  # unchanged

# ───────── Input handling ─────
class InputHandler:
    def __init__(self):
        debug_print("InputHandler.__init__ started")
        self.gamepad = None
        self.gamepad_available = False
        self.btn_map = XBOX_MAP  # default

        if PYGAME_AVAILABLE and pygame:
            debug_print("Checking for pygame joysticks")
            if pygame.joystick.get_count() > 0:
                debug_print(f"Found {pygame.joystick.get_count()} joysticks")
                try:
                    self.gamepad = pygame.joystick.Joystick(0)
                    self.gamepad.init()
                    self.gamepad_available = True

                    # Print gamepad info for debugging
                    debug_print(f"Gamepad initialized: {self.gamepad.get_name()}")
                    CONSOLE.print(
                        f"[green]🎮 Gamepad detected: {self.gamepad.get_name()}[/]"
                    )
                    CONSOLE.print(
                        f"[grey50]  Buttons: {self.gamepad.get_numbuttons()}, "
                        f"Axes: {self.gamepad.get_numaxes()}, "
                        f"Hats: {self.gamepad.get_numhats()}[/]"
                    )

                    # Test button mapping
                    CONSOLE.print(
                        "[grey50]  Press some buttons to test (detection will start shortly)...[/]"
                    )

                    # Detect controller type and set button mapping
                    name = self.gamepad.get_name().lower()
                    if "dual" in name or "ps5" in name or "ps4" in name:
                        self.btn_map = DUALSENSE_MAP
                        CONSOLE.print("[green]🎮 DualSense/PS controller detected![/]")
                    else:
                        self.btn_map = XBOX_MAP
                        CONSOLE.print("[green]🎮 Gamepad detected![/]")
                except Exception as e:
                    # Defensive: if SDL still blows up, fall back gracefully
                    CONSOLE.print(
                        f"[yellow]Gamepad initialization failed "
                        f"({e}). Falling back to keyboard.[/]"
                    )
                    debug_print(f"Gamepad init exception: {e}")
            else:
                CONSOLE.print("[yellow]No gamepad detected. Using keyboard.[/]")
        else:
            CONSOLE.print("[grey50]Pygame not available. Using keyboard only.[/]")
        debug_print("InputHandler.__init__ finished")

    def get_input(self, timeout: float = 0.1) -> Optional[str]:
        """Get input from gamepad or keyboard. Returns None if no input."""
        # Check pygame gamepad
        if self.gamepad_available and PYGAME_AVAILABLE and pygame:
            pygame.event.pump()

            # Check gamepad buttons using the mapping
            for idx, letter in self.btn_map.items():
                if idx < self.gamepad.get_numbuttons() and self.gamepad.get_button(idx):
                    debug_print(f"get_input (pygame): returning '{letter}'")
                    return letter

            # D-pad for navigation
            if self.gamepad.get_numhats() > 0:
                hat = self.gamepad.get_hat(0)
                if hat[1] > 0:
                    debug_print("get_input (pygame): returning 'UP'")
                    return "UP"
                if hat[1] < 0:
                    debug_print("get_input (pygame): returning 'DOWN'")
                    return "DOWN"
            if self.gamepad.get_button(7):
                debug_print("get_input (pygame): returning 'ENTER'")
                return "ENTER"  # Start button

        # Keyboard input
        if KEYBOARD_AVAILABLE:
            try:
                if keyboard.is_pressed("a"):
                    debug_print("get_input (keyboard): returning 'A'")
                    return "A"
                if keyboard.is_pressed("b"):
                    debug_print("get_input (keyboard): returning 'B'")
                    return "B"
                if keyboard.is_pressed("c"):
                    debug_print("get_input (keyboard): returning 'C'")
                    return "C"
                if keyboard.is_pressed("d"):
                    debug_print("get_input (keyboard): returning 'D'")
                    return "D"
                if keyboard.is_pressed("e"):
                    debug_print("get_input (keyboard): returning 'E'")
                    return "E"
                if keyboard.is_pressed("up"):
                    debug_print("get_input (keyboard): returning 'UP'")
                    return "UP"
                if keyboard.is_pressed("down"):
                    debug_print("get_input (keyboard): returning 'DOWN'")
                    return "DOWN"
                if keyboard.is_pressed("enter"):
                    debug_print("get_input (keyboard): returning 'ENTER'")
                    return "ENTER"
            except:
                pass
        else:
            # Basic fallback using select and termios
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                tty.setraw(sys.stdin.fileno())
                if select.select([sys.stdin], [], [], timeout)[0]:
                    key = sys.stdin.read(1)
                    if key == "\x1b":  # Arrow key escape sequence
                        # Non-blocking read for the rest of the sequence
                        if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                            key += sys.stdin.read(1)
                            if key[-1] == "[":
                                if (
                                    sys.stdin
                                    in select.select([sys.stdin], [], [], 0)[0]
                                ):
                                    key += sys.stdin.read(1)

                        if key == "\x1b[A":
                            return "UP"
                        if key == "\x1b[B":
                            return "DOWN"
                        return None
                    elif key.upper() in "ABCDE":
                        return key.upper()
                    elif key in ["\r", "\n"]:
                        return "ENTER"
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

        return None


# ───────── helpers ───────
def chat_req(msgs: List[Dict], *, stream=False):
    debug_print(f"chat_req called with stream={stream}, model={MODEL}")
    payload = {
        "model": MODEL,
        "messages": msgs,
        "temperature": TEMPERATURE,
        "stream": stream,
    }
    for k in range(RETRIES):
        try:
            debug_print(f"chat_req: attempt {k+1}/{RETRIES}")
            return (
                httpx.stream("POST", ENDPOINT, json=payload, timeout=None)
                if stream
                else httpx.post(ENDPOINT, json=payload, timeout=None)
            )
        except (httpx.ConnectError, httpx.RequestError, httpx.HTTPStatusError) as e:
            debug_print(f"chat_req error on attempt {k+1}: {e}")
            if isinstance(e, httpx.ConnectError):
                CONSOLE.print(
                    f"[bold red]Server reachable, but no models found. Please load a model.[/]"
                )
                CONSOLE.print(
                    "[yellow]Please ensure your LLM server is running and accessible.[/]"
                )
                sys.exit(1)
            if k == RETRIES - 1:
                raise
            time.sleep(2**k)


def iter_sse(cm) -> Iterator[str]:
    debug_print("iter_sse started")
    try:
        with cm as resp:
            debug_print(f"iter_sse: got response status {resp.status_code}")
            resp.raise_for_status()
            for raw in resp.iter_lines():
                if not raw:
                    continue
                s = raw.decode() if isinstance(raw, bytes) else raw
                if not s.startswith("data:"):
                    continue
                s = s[5:].strip()
                if s == "[DONE]":
                    break
                try:
                    data = json.loads(s)["choices"][0]
                    yield (
                        data.get("delta", {}).get("content", "")
                        if "delta" in data
                        else data.get("message", {}).get("content", "")
                    )
                except json.JSONDecodeError:
                    debug_print(f"iter_sse: JSONDecodeError on '{s}'")
                    continue
    except httpx.ConnectError as e:
        debug_print(f"iter_sse: ConnectError: {e}")
        CONSOLE.print(
            f"[bold red]Server reachable, but no models found. Please load a model.[/]"
        )
        CONSOLE.print(
            "[yellow]Please ensure your LLM server is running and accessible.[/]"
        )
        sys.exit(1)
    finally:
        debug_print("iter_sse finished")


def safe_load(subject):
    debug_print(f"safe_load started for subject: {subject}")
    for attempt in range(3):
        try:
            debug_print(f"safe_load: attempt {attempt+1}")
            return load_dataset(
                "edinburgh-dawg/mmlu-redux-2.0",
                subject,
                split="test",
                download_mode=DownloadMode.REUSE_CACHE_IF_EXISTS,
            )
        except Exception as e:
            debug_print(f"safe_load: attempt {attempt+1} failed with {e}")
            if attempt == 2:
                raise
            CONSOLE.print(f"[yellow]{subject}: download failed ({e}), retrying…[/]")
            time.sleep(2**attempt)


# ───────── prefetch mode ─────
if args.prefetch:
    CONSOLE.print("[bold cyan]Prefetching all subjects…[/]")
    for subj in get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0"):
        try:
            safe_load(subj)
            CONSOLE.print(f"[green]✓ {subj}[/]")
        except Exception as e:
            CONSOLE.print(f"[red]✗ {subj} ({e})[/]")
    CONSOLE.print("[bold green]Done.[/]")
    sys.exit(0)


# ───────── game mode ───────
def run_game_mode():
    debug_print("run_game_mode started")
    CONSOLE.clear()
    CONSOLE.print("[bold cyan]🎮 Game Mode - Race Against The Machine! 🤖[/]\n")

    # Initialize input handler
    input_handler = InputHandler()

    # Get list of subjects
    subjects = [
        s
        for s in get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0")
        if s != "default"
    ]

    # Select subject
    CONSOLE.print("[bold]Available subjects:[/]")
    # Display in columns for better readability
    cols = 3
    rows = (len(subjects) + cols - 1) // cols
    for row in range(rows):
        line = ""
        for col in range(cols):
            idx = row + col * rows
            if idx < len(subjects):
                line += f"  [{idx+1:2d}] {subjects[idx]:<25}"
        CONSOLE.print(line)

    while True:
        try:
            choice = (
                int(CONSOLE.input("\n[bold]Select subject (number): [/]").strip()) - 1
            )
            if 0 <= choice < len(subjects):
                break
        except ValueError:
            pass
        CONSOLE.print("[red]Invalid choice.[/]")

    subject = subjects[choice]
    debug_print(f"User selected subject: {subject}")
    CONSOLE.print(f"\n[green]Loading {subject}...[/]")

    try:
        ds = safe_load(subject)
        debug_print(f"Dataset for {subject} loaded successfully")
    except Exception as e:
        CONSOLE.print(f"[red]Failed to load subject: {e}[/]")
        return

    # Randomize questions
    questions = random.sample(list(ds), min(len(ds), 10))

    # Game state
    ai_score = 0
    user_score = 0
    questions_answered = 0

    # Controls info
    CONSOLE.clear()
    CONSOLE.print("[bold cyan]Controls:[/]")
    if input_handler.gamepad_available:
        CONSOLE.print("  🎮 Gamepad: A/B/X/Y buttons or D-pad + Start")
    else:
        CONSOLE.print("  ⌨️  Keyboard: A/B/C/D keys or Arrow keys + Enter")
    CONSOLE.print("\n[bold]Goal:[/] Answer correctly before the AI!")
    CONSOLE.print("[yellow]Press any key to start...[/]")
    CONSOLE.input()

    # Play questions
    for q_idx, samp in enumerate(questions):
        debug_print(f"Starting question {q_idx+1}/{len(questions)}")
        if questions_answered >= 10:
            debug_print("Reached 10 questions, ending game.")
            break

        CONSOLE.clear()

        # Question and choices
        qtxt = samp["question"]
        choices = [f"{chr(65+j)}. {c}" for j, c in enumerate(samp["choices"])]
        correct_idx = samp["answer"]
        correct_letter = chr(65 + correct_idx)

        # UI panels
        q_panel = Panel(
            Text(qtxt + "\n\n" + "\n".join(choices), style="bold white"),
            title=f"QUESTION {q_idx+1}",
            border_style="white",
            height=QUESTION_HEIGHT,
        )
        t_panel = Panel(
            "", title="AI THINKING...", border_style="cyan", height=THINK_HEIGHT
        )

        # Score table
        score_table = Table(
            show_header=True, header_style="bold magenta", box=None, width=60
        )
        score_table.add_column("🤖 AI", style="cyan", width=30)
        score_table.add_column("👤 YOU", style="green", width=30)
        score_table.add_row(
            f"Score: {ai_score}\nQuestions: {questions_answered}/10",
            f"Score: {user_score}\nQuestions: {questions_answered}/10",
        )
        score_panel = Panel(Align.center(score_table), border_style="magenta", height=5)

        # Game state
        user_answered = False
        ai_answered = False
        user_answer = None
        ai_answer = None
        selected_idx = 0  # For arrow navigation

        # Start AI thinking in background
        ai_reasoning = ""
        ai_done = threading.Event()

        def ai_think():
            debug_print("ai_think thread started")
            nonlocal ai_reasoning, ai_answer
            # Build the multi-line string of answer choices once
            choices_str = "\n".join(choices)
            think_prompt = (
                "You are a domain expert. Think step-by-step but stop after "
                f"{THINK_MAX} tokens or when you output `{THINK_STOP}`.\n\n"
                f"{qtxt}\n\n### Choices\n{choices_str}\n\n<think>"
            )
            t_msg = [
                {"role": "system", "content": "Mode: think"},
                {"role": "user", "content": think_prompt},
            ]

            tok = 0
            try:
                debug_print("ai_think: sending 'think' request")
                for chunk in iter_sse(chat_req(t_msg, stream=True)):
                    if user_answered:  # Stop if user already answered
                        debug_print("ai_think: user answered, stopping 'think' stream.")
                        break
                    tag = chunk.strip()
                    if tag in ("<think>", "</think>"):
                        continue
                    ai_reasoning += chunk
                    tok += len(ENC.encode(chunk))
                    if tok >= THINK_MAX or THINK_STOP in ai_reasoning:
                        break

                # Get AI answer
                if not user_answered:
                    debug_print("ai_think: sending 'answer' request")
                    choices_str = "\n".join(choices)
                    ans_prompt = (
                        f"{qtxt}\n\n### Your reasoning\n{ai_reasoning}\n\n### Choices\n{choices_str}\n\n"
                        "/no_think\nRespond with only ONE letter (A–D)."
                    )
                    ans_msg = [
                        {"role": "system", "content": "Mode: answer"},
                        {"role": "user", "content": ans_prompt},
                    ]

                    for chunk in iter_sse(chat_req(ans_msg, stream=True)):
                        for ch in chunk:
                            if ch.upper() in "ABCDE":
                                ai_answer = ch.upper()
                                break
                        if ai_answer:
                            break
            except Exception as e:
                debug_print(f"ai_think: exception occurred: {e}")
            finally:
                debug_print("ai_think: thread finished, setting ai_done event.")
                ai_done.set()

        ai_thread = threading.Thread(target=ai_think)
        ai_thread.start()
        debug_print("ai_think thread dispatched")

        # Main game loop
        flash_start = None
        flash_message = ""

        with Live(
            Group(q_panel, t_panel, score_panel), console=CONSOLE, refresh_per_second=20
        ):
            debug_print("Starting main game loop for question")
            while questions_answered < 10 and (
                not user_answered or not ai_done.is_set()
            ):
                # Update AI thinking panel
                if ai_reasoning:
                    wrapped = textwrap.wrap(ai_reasoning, width=WRAP_WIDTH) or [""]
                    t_panel.renderable = Text(
                        "\n".join(wrapped[-THINK_HEIGHT:]), style="cyan"
                    )

                # Handle flash message
                if flash_start and (time.time() - flash_start) > 0.2:
                    flash_start = None
                    flash_message = ""

                # Update question panel with selection highlight and flash
                display_choices = []
                for i, choice in enumerate(choices):
                    if i == selected_idx and not user_answered:
                        display_choices.append(f"[bold yellow]→ {choice}[/]")
                    else:
                        display_choices.append(f"  {choice}")

                q_text = qtxt + "\n\n" + "\n".join(display_choices)
                if flash_message:
                    q_text += f"\n\n[bold red]{flash_message}[/]"
                q_panel.renderable = Text.from_markup(q_text)

                # Check for user input
                inp = input_handler.get_input(0.05)

                if inp and not user_answered:
                    debug_print(f"Game loop: received input '{inp}'")
                    if inp == "UP" and selected_idx > 0:
                        selected_idx -= 1
                    elif inp == "DOWN" and selected_idx < len(choices) - 1:
                        selected_idx += 1
                    elif inp == "ENTER":
                        user_answer = chr(65 + selected_idx)
                        user_answered = True
                    elif inp in "ABCDE":
                        user_answer = inp
                        user_answered = True

                # Process user answer
                if user_answered and user_answer and not flash_start:
                    debug_print(f"Processing user answer: {user_answer}")
                    questions_answered += 1
                    if user_answer == correct_letter:
                        if not ai_answer:  # User beat AI!
                            user_score += 1
                            flash_message = "✓ CORRECT! +1"
                        else:
                            flash_message = "✓ Correct (but too slow)"
                    else:
                        user_score = max(0, user_score - 1)
                        flash_message = "✗ WRONG! -1"
                        flash_start = time.time()

                # Check if AI answered
                if ai_done.is_set() and ai_answer and not ai_answered:
                    debug_print(f"Processing AI answer: {ai_answer}")
                    ai_answered = True
                    if not user_answered:  # AI beat user!
                        questions_answered += 1
                        if ai_answer == correct_letter:
                            ai_score += 1
                            t_panel.title = f"AI ANSWERED: {ai_answer} ✓"
                        else:
                            ai_score = max(0, ai_score - 1)
                            t_panel.title = f"AI ANSWERED: {ai_answer} ✗"

                # Update scores
                score_table = Table(
                    show_header=True, header_style="bold magenta", box=None, width=60
                )
                score_table.add_column("🤖 AI", style="cyan", width=30)
                score_table.add_column("👤 YOU", style="green", width=30)
                score_table.add_row(
                    f"Score: {ai_score}\nQuestions: {questions_answered}/10",
                    f"Score: {user_score}\nQuestions: {questions_answered}/10",
                )
                score_panel.renderable = Align.center(score_table)

                time.sleep(0.05)

        # Show correct answer and wait
        CONSOLE.print(f"\n[bold]Correct answer: {correct_letter}[/]")
        if questions_answered < 10:
            CONSOLE.input("[grey50]Press Enter for next question...[/]")

    # Game over - show results
    debug_print("Game finished. Showing results.")
    CONSOLE.clear()
    if user_score > ai_score:
        msg = random.choice(WIN_MESSAGES)
        color = "green"
    elif ai_score > user_score:
        msg = random.choice(LOSE_MESSAGES)
        color = "red"
    else:
        msg = random.choice(TIE_MESSAGES)
        color = "yellow"

    CONSOLE.print(f"[bold {color}]{msg}[/]")
    CONSOLE.print(f"\n[bold]Final Score:[/]")
    CONSOLE.print(f"  🤖 AI: {ai_score}")
    CONSOLE.print(f"  👤 You: {user_score}")
    CONSOLE.print(f"\n[grey50]Questions answered: {questions_answered}/10[/]")
    CONSOLE.input("\n[bold]Press Enter to exit...[/]")


# ───────── evaluator (benchmark mode) ───────
def run_subject(name: str, ds, grand_c, grand_t) -> tuple[int, int]:
    debug_print(f"run_subject started for: {name}")
    correct = total = 0
    results = (OUT_DIR / f"{name}.jsonl").open("w")

    # Test connection BEFORE any UI setup
    debug_print("Testing connection to LLM endpoint")
    test_msg = [{"role": "system", "content": "ping"}]
    try:
        resp = chat_req(test_msg, stream=False)
        resp.raise_for_status()
    except Exception:
        results.close()
        raise

    progress = Progress(
        "{task.description}",
        BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        "•",
        TimeElapsedColumn(),
        "•",
        TimeRemainingColumn(),
        "•",
        TextColumn("{task.fields[spd]} it/s {task.fields[lat]} s/it"),
        "•",
        TextColumn("{task.fields[acc]}"),
        "•",
        TextColumn("{task.fields[g_acc]}"),
        console=CONSOLE,
        transient=True,
    )
    task = progress.add_task(
        f"[bold cyan]{name}",
        total=len(ds),
        spd="0.00",
        lat="—",
        acc="0/0 (0.0%)",
        g_acc="0/0 (0.0%)",
    )

    q_panel = Panel("", title="QUESTION", border_style="white", height=QUESTION_HEIGHT)
    t_panel = Panel("", title="THINKING", border_style="cyan", height=THINK_HEIGHT)
    a_panel = Panel("", title="ANSWER", border_style="green", height=ANSWER_HEIGHT)

    CONSOLE.clear()
    try:
        for i, samp in enumerate(ds):
            debug_print(f"run_subject: processing question {i+1}/{len(ds)}")
            tic = time.perf_counter()

            qtxt = samp["question"]
            choices = "\n".join(
                f"{chr(65+i)}. {c}" for i, c in enumerate(samp["choices"])
            )

            # THINKING
            reasoning = ""
            tok = 0
            think_prompt = (
                "You are a domain expert. Think step-by-step but stop after "
                f"{THINK_MAX} tokens or when you output `{THINK_STOP}`.\n\n"
                f"{qtxt}\n\n### Choices\n{choices}\n\n<think>"
            )
            t_msg = [
                {"role": "system", "content": "Mode: think"},
                {"role": "user", "content": think_prompt},
            ]

            try:
                debug_print("run_subject: sending 'think' request")
                check_connect = chat_req(t_msg, stream=True)
            except SystemExit as e:
                results.close()
                sys.exit(e.code)
            except Exception as e:
                results.close()
                raise

            q_panel.renderable = Text(qtxt + "\n\n" + choices, style="bold white")
            with Live(
                Group(q_panel, t_panel, a_panel, progress),
                console=CONSOLE,
                refresh_per_second=12,
                screen=True,
            ):
                try:
                    for chunk in iter_sse(check_connect):
                        tag = chunk.strip()
                        if tag in ("<think>", "</think>"):
                            continue
                        reasoning += chunk
                        tok += len(ENC.encode(chunk))
                        wrapped = textwrap.wrap(reasoning, width=WRAP_WIDTH) or [""]
                        t_panel.renderable = Text(
                            "\n".join(wrapped[-THINK_HEIGHT:]), style="cyan"
                        )
                        if tok >= THINK_MAX or THINK_STOP in reasoning:
                            break

                    # ANSWER
                    debug_print("run_subject: 'think' phase complete, starting 'answer' phase")
                    a_panel.renderable = Text("Thinking...", style="green")
                    choices_str = "\n".join(choices)
                    ans_prompt = (
                        f"{qtxt}\n\n### Your reasoning\n{reasoning}\n\n### Choices\n{choices_str}\n\n"
                        "/no_think\nRespond with only ONE letter (A–E)."
                    )
                    ans_msg = [
                        {"role": "system", "content": "Mode: answer"},
                        {"role": "user", "content": ans_prompt},
                    ]
                    letter = "?"
                    try:
                        debug_print("run_subject: sending 'answer' request")
                        for chunk in iter_sse(chat_req(ans_msg, stream=True)):
                            for ch in chunk:
                                if ch.upper() in "ABCDE":
                                    letter = ch.upper()
                                    break
                            if letter in "ABCDE":
                                break
                    except SystemExit:
                        results.close()
                        sys.exit(1)
                    a_panel.renderable = Text(
                        f"Model answered: {letter}. Actual answer: {chr(65 + samp['answer'])}",
                        style="bold green",
                    )

                    # update metrics
                    total += 1
                    if letter == chr(65 + samp["answer"]):
                        correct += 1
                    elapsed = time.perf_counter() - tic
                    debug_print(f"run_subject: question processed in {elapsed:.2f}s. Correct: {letter == chr(65 + samp['answer'])}")
                    progress.update(
                        task,
                        advance=1,
                        spd=f"{1/elapsed:.2f}",
                        lat=f"{elapsed:.2f}",
                        acc=f"{correct}/{total} ({correct/total:.1%})",
                        g_acc=(
                            f"{grand_c}/{grand_t} ({(grand_c/grand_t):.1%})"
                            if grand_t > 0
                            else f"{grand_c}/{grand_t} (n/a)"
                        ),
                    )

                    results.write(
                        json.dumps(
                            {
                                "q": qtxt,
                                "pred": letter,
                                "gold": chr(65 + samp["answer"]),
                                "reason": reasoning,
                            }
                        )
                        + "\n"
                    )
                except SystemExit:
                    results.close()
                    sys.exit(1)
        results.close()
        return correct, total
    except SystemExit:
        results.close()
        sys.exit(1)
    results.close()
    debug_print(f"run_subject for {name} finished. Result: {correct}/{total}")
    return correct, total


# ───────── MAIN ───────────
def main():
    debug_print("main() started")
    # Mode selection
    CONSOLE.clear()
    CONSOLE.print("[bold cyan]MMLU-Redux 2.0 - Human vs Machine[/]\n")
    CONSOLE.print("Select mode:")
    CONSOLE.print("  [bold]1[/] - 📊 Benchmark mode (evaluate model on all subjects)")
    CONSOLE.print("  [bold]2[/] - 🎮 Game mode (race against the AI!)")

    while True:
        mode = CONSOLE.input("\n[bold]Enter choice (1 or 2): [/]").strip()
        if mode in ["1", "2"]:
            debug_print(f"Mode selected: {mode}")
            break
        CONSOLE.print("[red]Invalid choice. Please enter 1 or 2.[/]")

    if mode == "2":
        # Game mode - race against AI
        debug_print("Starting game mode")
        run_game_mode()
        return

    # Benchmark mode
    debug_print("Starting benchmark mode")
    grand_c = 0
    grand_t = 0
    try:
        subjects = get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0")
        debug_print(f"Found subjects: {subjects}")
        for subj in subjects:
            if subj == "default":
                debug_print(f"Skipping subject: {subj} (default)")
                CONSOLE.print(f"[grey70]Skipping {subj} (default)[/]")
                continue
            if args.resume and (OUT_DIR / f"{subj}.jsonl").exists():
                debug_print(f"Skipping subject: {subj} (resume)")
                CONSOLE.print(f"[grey70]Skipping {subj} (exists)[/]")
                continue
            try:
                ds = safe_load(subj)
            except Exception as e:
                CONSOLE.print(f"[red]{subj}: failed after retries, skipping ({e})[/]")
                traceback.print_exc()
                continue
            c, t = run_subject(subj, ds, grand_c, grand_t)
            debug_print(f"Subject {subj} finished. Correct: {c}, Total: {t}")
            CONSOLE.print(f"{subj}: {c}/{t} = {c/t:.2%}")
            grand_c += c
            grand_t += t
        if grand_t > 0:
            CONSOLE.rule(f"[bold yellow]OVERALL ACCURACY: {grand_c / grand_t:.2%}")
        else:
            CONSOLE.print(
                "[red]No questions were processed. Accuracy not available.[/]"
            )
    except SystemExit as e:
        sys.exit(e.code)
    except Exception as e:
        CONSOLE.print(f"[red]Fatal error: {e}[/]")
        traceback.print_exc()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        CONSOLE.print("[bold red]An unhandled exception occurred.[/]")
        traceback.print_exc()
    finally:
        debug_print("Script finished.")
