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
    "-t",
    "--think-max",
    type=int,
    default=1024,
    help="max thinking tokens (default 1024)",
)
parser.add_argument(
    "--debug", action="store_true", help="Enable step-by-step debug output"
)
args = parser.parse_args()
debug_print("Args parsed.")

CONSOLE = Console()
debug_print("RCich Console initialized.")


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
}
XBOX_MAPplay
PS_ICONS = {"SQUARE": "□", "TRIANGLE": "△", "CROSS": "✕", "CIRCLE": "○"}
PS_ICON_MAP = {
    "A": PS_ICONS["SQUARE"],
    "B": PS_ICONS["TRIANGLE"],
    "C": PS_ICONS["CROSS"],
    "D": PS_ICONS["CIRCLE"],
}
XBOX_ICON_MAP = {"A": "(A)", "B": "(B)", "C": "(X)", "D": "(Y)"}


# ───────── Input handling ─────
class InputHandler:
    def __init__(self):
        debug_print("InputHandler.__init__ started")
        self.gamepad = None
        self.gamepad_available = False
        self.btn_map = XBOX_MAP  # default
        self.controller_type = "keyboard"
        self.axis_last_time = 0
        self.axis_cooldown = 0.15  # seconds
        self.hat_last_time = 0
        self.hat_cooldown = 0.15  # seconds
        self.button_last_time = {}  # Track last press time for each button
        self.button_cooldown = 0.3  # seconds

        # For termios fallback
        self.termios_active = False
        self.original_termios_settings = None
        self.fd = None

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

                    # Detect controller type and set button mapping
                    name = self.gamepad.get_name().lower()
                    if "dual" in name or "ps5" in name or "ps4" in name:
                        self.btn_map = DUALSENSE_MAP
                        self.controller_type = "dualsense"
                        CONSOLE.print("[green]🎮 DualSense/PS controller detected![/]")
                    else:
                        self.btn_map = XBOX_MAP
                        self.controller_type = "xbox"
                        CONSOLE.print("[green]🎮 Xbox/Generic controller detected![/]")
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

        if not KEYBOARD_AVAILABLE and platform.system() != "Windows":
            self.termios_active = True
            self.fd = sys.stdin.fileno()
        debug_print("InputHandler.__init__ finished")

    def start(self):
        """Set up terminal for raw input if needed."""
        if self.termios_active:
            try:
                self.original_termios_settings = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd)
                debug_print("Termios cbreak mode enabled.")
            except termios.error as e:
                debug_print(f"Failed to set termios cbreak mode: {e}")
                self.termios_active = False

    def stop(self):
        """Restore terminal settings."""
        if self.termios_active and self.original_termios_settings:
            termios.tcsetattr(
                self.fd, termios.TCSADRAIN, self.original_termios_settings
            )
            debug_print("Termios settings restored.")

    def get_input(self, timeout: float = 0.1) -> Optional[str]:
        """Get input from gamepad or keyboard. Returns None if no input."""
        # Check pygame gamepad
        if self.gamepad_available and PYGAME_AVAILABLE and pygame:
            pygame.event.pump()

            # Check gamepad buttons using the mapping
            now = time.time()
            for idx, letter in self.btn_map.items():
                if idx < self.gamepad.get_numbuttons() and self.gamepad.get_button(idx):
                    # Check cooldown for this button
                    last_press = self.button_last_time.get(idx, 0)
                    if now - last_press > self.button_cooldown:
                        self.button_last_time[idx] = now
                        debug_print(
                            f"get_input (pygame): button {idx} pressed, returning '{letter}'"
                        )
                        return letter

            # D-pad for navigation
            now = time.time()
            if now - self.hat_last_time > self.hat_cooldown:
                # D-pad as buttons (macOS)
                dpad_btn_map = {11: "UP", 12: "DOWN", 13: "LEFT", 14: "RIGHT"}
                for btn_idx, direction in dpad_btn_map.items():
                    if (
                        btn_idx < self.gamepad.get_numbuttons()
                        and self.gamepad.get_button(btn_idx)
                    ):
                        self.hat_last_time = now
                        debug_print(f"D-pad button {btn_idx} detected as {direction}")
                        return direction

                # D-pad as hat (Linux/Windows)
                if self.gamepad.get_numhats() > 0:
                    hat = self.gamepad.get_hat(0)
                    debug_print(f"D-pad state: {hat}")
                    if hat[1] > 0:  # Up
                        self.hat_last_time = now
                        debug_print("D-pad UP detected")
                        return "UP"
                    elif hat[1] < 0:  # Down
                        self.hat_last_time = now
                        debug_print("D-pad DOWN detected")
                        return "DOWN"
                    elif hat[0] < 0:  # Left
                        self.hat_last_time = now
                        debug_print("D-pad LEFT detected")
                        return "LEFT"
                    elif hat[0] > 0:  # Right
                        self.hat_last_time = now


                        debug_print("D-pad RIGHT detected")
                        return "RIGHT"

            # Analog stick for navigation
            now = time.time()
            if now - self.axis_last_time > self.axis_cooldown:
                # Check Left Stick (Axis 0 for X, Axis 1 for Y)
                x_axis_left = (
                    self.gamepad.get_axis(0) if self.gamepad.get_numaxes() > 0 else 0.0
                )
                y_axis_left = (
                    self.gamepad.get_axis(1) if self.gamepad.get_numaxes() > 1 else 0.0
                )

                # Check Right Stick (Axis 2 for X, Axis 3 for Y on macOS PS5)
                x_axis_right = (
                    self.gamepad.get_axis(2) if self.gamepad.get_numaxes() > 2 else 0.0
                )
                y_axis_right = (
                    self.gamepad.get_axis(3) if self.gamepad.get_numaxes() > 3 else 0.0
                )

                # Combine inputs from both sticks for navigation
                # Prioritize any significant movement
                deadzone = 0.4
                if y_axis_left < -deadzone or y_axis_right < -deadzone:
                    self.axis_last_time = now
                    debug_print(
                        f"Analog stick UP: y_axis_left={y_axis_left}, y_axis_right={y_axis_right}"
                    )
                    return "UP"
                elif y_axis_left > deadzone or y_axis_right > deadzone:
                    self.axis_last_time = now
                    debug_print(
                        f"Analog stick DOWN: y_axis_left={y_axis_left}, y_axis_right={y_axis_right}"
                    )
                    return "DOWN"
                elif x_axis_left < -deadzone or x_axis_right < -deadzone:
                    self.axis_last_time = now
                    debug_print(
                        f"Analog stick LEFT: x_axis_left={x_axis_left}, x_axis_right={x_axis_right}"
                    )
                    return "LEFT"
                elif x_axis_left > deadzone or x_axis_right > deadzone:
                    self.axis_last_time = now
                    debug_print(
                        f"Analog stick RIGHT: x_axis_left={x_axis_left}, x_axis_right={x_axis_right}"
                    )
                    return "RIGHT"

            # Quit buttons (L1/R1 or LB/RB)
            if self.controller_type == "dualsense":
                # PS5 mapping: Left Bumper (Button 4), Right Bumper (Button 5)
                if (
                    4 < self.gamepad.get_numbuttons() and self.gamepad.get_button(4)
                ) or (5 < self.gamepad.get_numbuttons() and self.gamepad.get_button(5)):
                    return "QUIT"
            else:  # xbox (already uses 4 and 5)
                if (
                    4 < self.gamepad.get_numbuttons() and self.gamepad.get_button(4)
                ) or (5 < self.gamepad.get_numbuttons() and self.gamepad.get_button(5)):
                    return "QUIT"

        # Keyboard input
        if KEYBOARD_AVAILABLE:
            try:
                if keyboard.is_pressed("a"):
                    return "A"
                if keyboard.is_pressed("b"):
                    return "B"
                if keyboard.is_pressed("c"):
                    return "C"
                if keyboard.is_pressed("d"):
                    return "D"
                if keyboard.is_pressed("e"):
                    return "E"
                if keyboard.is_pressed("up"):
                    return "UP"
                if keyboard.is_pressed("down"):
                    return "DOWN"
                if keyboard.is_pressed("left"):
                    return "LEFT"
                if keyboard.is_pressed("right"):
                    return "RIGHT"
                if keyboard.is_pressed("enter"):
                    return "ENTER"
            except:
                pass
        elif self.termios_active:
            # Basic fallback using select and termios
            if select.select([sys.stdin], [], [], timeout)[0]:
                key = sys.stdin.read(1)
                if key == "\x1b":  # Arrow key escape sequence
                    # Non-blocking read for the rest of the sequence
                    if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                        key += sys.stdin.read(1)
                        if key[-1] == "[":
                            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                                key += sys.stdin.read(1)

                    if key == "\x1b[A":
                        return "UP"
                    if key == "\x1b[B":
                        return "DOWN"
                    if key == "\x1b[C":
                        return "RIGHT"
                    elif key == "\x1b[D":
                        return "LEFT"
                    # ⇩  Not an escape sequence we recognise – fall through
                else:
                    # Handle regular keys (letters / ENTER)
                    if key.upper() in "ABCDE":
                        return key.upper()
                    elif key in ["\r", "\n"]:
                        return "ENTER"

        return None

    def clear_input(self):
        """Clear input state and consume any pending inputs."""
        if self.gamepad_available and PYGAME_AVAILABLE and pygame:
            pygame.event.clear()
        # Reset cooldown timers
        now = time.time()
        self.button_last_time = {k: now for k in self.button_last_time}
        self.axis_last_time = now
        self.hat_last_time = now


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
def run_game_mode(input_handler: InputHandler):
    """Runs the interactive game mode."""
    debug_print("run_game_mode started")
    CONSOLE.clear()
    CONSOLE.print("[bold cyan]🎮 Game Mode - Race Against The Machine! 🤖[/]\n")

    # Get list of subjects
    subjects = [
        s
        for s in get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0")
        if s != "default"
    ]

    # --- Subject Selection ---
    selected_idx = 0
    subject_panel = Panel("", title="[bold]Choose a subject:[/]", border_style="cyan")
    last_selected_idx = -1
    with Live(subject_panel, console=CONSOLE, refresh_per_second=20, screen=True):
        while True:
            if selected_idx != last_selected_idx:
                cols = 3
                rows = (len(subjects) + cols - 1) // cols
                lines = []
                for row in range(rows):
                    line = ""
                    for col in range(cols):
                        idx = row + col * rows
                        if idx < len(subjects):
                            subj_name = subjects[idx]
                            if idx == selected_idx:
                                line += f"  [bold yellow]→ {subj_name:<25}[/]"
                            else:
                                line += f"    {subj_name:<25}"
                    lines.append(line)
                lines.append(
                    f"\n[grey50]Use D-Pad/Arrows to navigate, ({PS_ICONS['CROSS']}/C/Enter) to select.[/]"
                )
                subject_panel.renderable = "\n".join(lines)
                last_selected_idx = selected_idx

            inp = input_handler.get_input(0.05)
            if inp == "UP":
                selected_idx = (selected_idx - 1 + len(subjects)) % len(subjects)
            elif inp == "DOWN":
                selected_idx = (selected_idx + 1) % len(subjects)
            elif inp == "LEFT":
                selected_idx = (selected_idx - rows + len(subjects)) % len(subjects)
            elif inp == "RIGHT":
                selected_idx = (selected_idx + rows) % len(subjects)
            elif inp in ["C", "ENTER"]:
                break
            time.sleep(0.05)

    subject = subjects[selected_idx]
    debug_print(f"User selected subject: {subject}")

    # --- Number of Questions Selection ---
    num_questions_options = [10, 15, 20]
    selected_q_idx = 0
    last_selected_q_idx = -1
    questions_panel = Panel(
        "", title=f"[bold]How many questions for {subject}?[/]", border_style="cyan"
    )
    with Live(questions_panel, console=CONSOLE, refresh_per_second=20, screen=True):
        while True:
            if selected_q_idx != last_selected_q_idx:
                lines = []
                for i, num in enumerate(num_questions_options):
                    if i == selected_q_idx:
                        lines.append(f"  [bold yellow]→ {num} questions[/]")
                    else:
                        lines.append(f"    {num} questions")
                lines.append(
                    f"\n[grey50]Use D-Pad/Arrows to navigate, ({PS_ICONS['CROSS']}/C/Enter) to select.[/]"
                )
                questions_panel.renderable = "\n".join(lines)
                last_selected_q_idx = selected_q_idx

            inp = input_handler.get_input(0.05)
            if inp == "UP":
                selected_q_idx = (
                    selected_q_idx - 1 + len(num_questions_options)
                ) % len(num_questions_options)
            elif inp == "DOWN":
                selected_q_idx = (selected_q_idx + 1) % len(num_questions_options)
            elif inp in ["C", "ENTER"]:
                break
            time.sleep(0.05)

    num_questions = num_questions_options[selected_q_idx]
    debug_print(f"User selected {num_questions} questions.")

    CONSOLE.print(f"\n[green]Loading {subject}...[/]")
    try:
        ds = safe_load(subject)
        debug_print(f"Dataset for {subject} loaded successfully")
    except Exception as e:
        CONSOLE.print(f"[red]Failed to load subject: {e}[/]")
        return False

    questions = random.sample(list(ds), min(len(ds), num_questions))
    ai_score = 0
    user_score = 0
    questions_answered = 0

    for q_idx, samp in enumerate(questions):
        if questions_answered >= num_questions:
            break
        CONSOLE.clear()
        qtxt = samp["question"]
        raw_choices = samp["choices"]
        correct_letter = chr(65 + samp["answer"])
        q_panel = Panel(
            "",
            title=f"QUESTION {q_idx+1}",
            border_style="white",
            height=QUESTION_HEIGHT,
        )
        t_panel = Panel(
            "", title="AI THINKING...", border_style="cyan", height=THINK_HEIGHT
        )
        score_table = Table(
            show_header=True, header_style="bold magenta", box=None, width=60
        )
        score_table.add_column("🤖 AI", style="cyan", width=30)
        score_table.add_column("👤 YOU", style="green", width=30)
        score_table.add_row(
            f"Score: {ai_score}\nQuestions: {questions_answered}/{num_questions}",
            f"Score: {user_score}\nQuestions: {questions_answered}/{num_questions}",
        )
        score_panel = Panel(Align.center(score_table), border_style="magenta", height=5)
        user_answered = False
        ai_answered = False
        user_answer = None
        ai_answer = None
        selected_idx = 0
        show_results_panel = False
        ai_reasoning = ""
        ai_done = threading.Event()

        def ai_think():
            nonlocal ai_reasoning, ai_answer
            choices_str = "\n".join(
                [f"{chr(65+j)}. {c}" for j, c in enumerate(raw_choices)]
            )
            think_prompt = f"You are a domain expert. Think step-by-step but stop after {THINK_MAX} tokens or when you output `{THINK_STOP}`.\n\n{qtxt}\n\n### Choices\n{choices_str}\n\n<think>"
            t_msg = [
                {"role": "system", "content": "Mode: think"},
                {"role": "user", "content": think_prompt},
            ]
            tok = 0
            try:
                for chunk in iter_sse(chat_req(t_msg, stream=True)):
                    if user_answered:
                        break
                    tag = chunk.strip()
                    if tag in ("<think>", "</think>"):
                        continue
                    ai_reasoning += chunk
                    tok += len(ENC.encode(chunk))
                    if tok >= THINK_MAX or THINK_STOP in ai_reasoning:
                        break
                if not user_answered:
                    ans_prompt = f"{qtxt}\n\n### Your reasoning\n{ai_reasoning}\n\n### Choices\n{choices_str}\n\n/no_think\nRespond with only ONE letter (A–E)."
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
            finally:
                ai_done.set()

        ai_thread = threading.Thread(target=ai_think)
        ai_thread.start()

        last_selected_idx = -1
        with Live(
            Group(q_panel, t_panel, score_panel),
            console=CONSOLE,
            refresh_per_second=20,
            screen=True,
        ):
            while not show_results_panel:
                if ai_reasoning and not user_answered:
                    wrapped = textwrap.wrap(ai_reasoning, width=WRAP_WIDTH) or [""]
                    t_panel.renderable = Text(
                        "\n".join(wrapped[-THINK_HEIGHT:]), style="cyan"
                    )
                if selected_idx != last_selected_idx or not user_answered:
                    display_choices = []
                    icon_map = (
                        PS_ICON_MAP
                        if input_handler.controller_type == "dualsense"
                        else XBOX_ICON_MAP
                    )
                    for i, choice in enumerate(raw_choices):
                        letter = chr(65 + i)
                        prefix = (
                            f"{icon_map.get(letter, ' ')}  {letter}."
                            if input_handler.gamepad_available
                            else f"{letter}."
                        )
                        choice_line = f"{prefix} {choice}"
                        if i == selected_idx and not user_answered:
                            display_choices.append(f"[bold yellow]→ {choice_line}[/]")
                        else:
                            display_choices.append(f"  {choice_line}")
                    q_panel.renderable = Text.from_markup(
                        qtxt + "\n\n" + "\n".join(display_choices)
                    )
                    last_selected_idx = selected_idx

                inp = input_handler.get_input(0.05)
                if inp and not user_answered:
                    if inp == "UP":
                        selected_idx = (selected_idx - 1 + len(raw_choices)) % len(
                            raw_choices
                        )
                    elif inp == "DOWN":
                        selected_idx = (selected_idx + 1) % len(raw_choices)
                    elif inp in "ABCDE":
                        user_answer, user_answered = inp, True
                    elif inp == "ENTER" or inp == "RIGHT":
                        user_answer, user_answered = chr(65 + selected_idx), True

                if user_answered:
                    if not ai_done.is_set():
                        ai_thread.join(timeout=0.5)
                    show_results_panel = True
                if ai_done.is_set() and ai_answer and not ai_answered:
                    ai_answered = True
                    if not user_answered:
                        show_results_panel = True

            if show_results_panel:
                questions_answered += 1
                user_correct = user_answer == correct_letter
                ai_correct = ai_answer == correct_letter
                if user_answered:
                    user_score += 1 if user_correct else -1
                elif ai_answered:
                    ai_score += 1 if ai_correct else -1
                user_score = max(0, user_score)
                ai_score = max(0, ai_score)

                icon_map = (
                    PS_ICON_MAP
                    if input_handler.controller_type == "dualsense"
                    else XBOX_ICON_MAP
                )
                correct_icon = icon_map.get(correct_letter, "")
                result_lines = []
                if user_answered:
                    user_icon = icon_map.get(user_answer, "")
                    if user_correct:
                        result_lines.append(
                            f"[bold green]✓ You answered {user_icon} {user_answer}. Correct![/]"
                        )
                    else:
                        result_lines.append(
                            f"[bold red]✗ You answered {user_icon} {user_answer}. Wrong![/]"
                        )
                else:
                    result_lines.append("[bold yellow]You were too slow![/]")
                result_lines.append(
                    f"  The correct answer was {correct_icon} {correct_letter}."
                )
                if ai_answered:
                    result_lines.append(
                        f"  The AI answered {icon_map.get(ai_answer, '')} {ai_answer}."
                    )

                result_text = "\n".join(result_lines)
                q_panel.renderable = Text(result_text)
                q_panel.title = "RESULT"
                t_panel.renderable = ""
                t_panel.title = "AI REASONING"
                t_panel.border_style = "grey50"
                score_table.add_row(
                    f"Score: {ai_score}\nQuestions: {questions_answered}/{num_questions}",
                    f"Score: {user_score}\nQuestions: {questions_answered}/{num_questions}",
                )
                score_panel.renderable = Align.center(score_table)

                if questions_answered < num_questions:
                    q_panel.renderable = (
                        result_text
                        + f"\n\n[grey50]Press ({PS_ICONS['CROSS']}/C/Enter) to continue...[/]"
                    )
                    input_handler.clear_input()
                    time.sleep(0.3)
                    while True:
                        inp = input_handler.get_input()
                        if inp in ["C", "ENTER"]:
                            input_handler.clear_input()
                            break
                        time.sleep(0.05)

    CONSOLE.clear()
    if user_score > ai_score:
        msg, color = random.choice(WIN_MESSAGES), "green"
    elif ai_score > user_score:
        msg, color = random.choice(LOSE_MESSAGES), "red"
    else:
        msg, color = random.choice(TIE_MESSAGES), "yellow"
    CONSOLE.print(f"[bold {color}]{msg}[/]")
    CONSOLE.print(
        f"\n[bold]Final Score:[/]\n  🤖 AI: {ai_score}\n  👤 You: {user_score}"
    )
    CONSOLE.print(
        f"\n[grey50]Questions answered: {questions_answered}/{num_questions}[/]"
    )
    CONSOLE.print(f"\n[bold]Play Again ({PS_ICONS['CROSS']}/A) or Quit (L1/R1)?[/]")
    while True:
        inp = input_handler.get_input()
        if inp in ["A", "ENTER"]:
            return True
        if inp == "QUIT":
            return False
        time.sleep(0.05)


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
                    debug_print(
                        "run_subject: 'think' phase complete, starting 'answer' phase"
                    )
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
                    debug_print(
                        f"run_subject: question processed in {elapsed:.2f}s. Correct: {letter == chr(65 + samp['answer'])}"
                    )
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
    input_handler = InputHandler()
    input_handler.start()

    try:
        # Mode selection
        CONSOLE.clear()
        mode_options = [
            "📊 Benchmark mode (evaluate model on all subjects)",
            "🎮 Game mode (race against the AI!)",
        ]
        selected_mode_idx = 0
        last_selected_mode_idx = -1

        mode_panel = Panel(
            "", title="[bold cyan]MMLU-Redux 2.0 - Select Mode[/]", border_style="cyan"
        )

        with Live(mode_panel, console=CONSOLE, refresh_per_second=20, screen=True):
            while True:
                if selected_mode_idx != last_selected_mode_idx:
                    lines = []
                    for i, opt in enumerate(mode_options):
                        if i == selected_mode_idx:
                            lines.append(f"  [bold yellow]→ {opt}[/]")
                        else:
                            lines.append(f"    {opt}")

                    icon_prompt = (
                        "(X)"
                        if input_handler.controller_type == "xbox"
                        else f"({PS_ICONS['CROSS']})"
                    )
                    lines.append(
                        f"\n[grey50]Use D-Pad/Arrows to navigate, {icon_prompt}/C/Enter to select.[/]"
                    )
                    mode_panel.renderable = "\n".join(lines)
                    last_selected_mode_idx = selected_mode_idx

                inp = input_handler.get_input(0.05)
                if inp == "UP":
                    selected_mode_idx = (
                        selected_mode_idx - 1 + len(mode_options)
                    ) % len(mode_options)
                elif inp == "DOWN":
                    selected_mode_idx = (selected_mode_idx + 1) % len(mode_options)
                elif inp in ["C", "ENTER"]:
                    break
                time.sleep(0.05)

        mode = str(selected_mode_idx + 1)  # 1 for benchmark, 2 for game
        debug_print(f"Mode selected: {mode}")

        if mode == "2":
            # Game mode - race against AI
            debug_print("Starting game mode")
            play_again = True
            while play_again:
                play_again = run_game_mode(input_handler)
        else:
            # Benchmark mode
            debug_print("Starting benchmark mode")
            grand_c = 0
            grand_t = 0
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
                    CONSOLE.print(
                        f"[red]{subj}: failed after retries, skipping ({e})[/]"
                    )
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
    finally:
        input_handler.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        CONSOLE.print("[bold red]An unhandled exception occurred.[/]")
        traceback.print_exc()
    finally:
        debug_print("Script finished.")
