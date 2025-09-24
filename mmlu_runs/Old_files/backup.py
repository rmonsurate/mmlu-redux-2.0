#!/usr/bin/env python3
"""
Static-panel MMLU-Redux 2.0 evaluator

  • --prefetch     : download every subject to HF cache then exit
  • --resume       : skip subjects whose JSONL already exists
  • -t / --think-max N : cap thinking tokens (default 512)

Example:
    python run_mmlu_fixed.py --prefetch
    python run_mmlu_fixed.py --resume -t 2048
"""

from __future__ import annotations
import argparse, json, os, signal, sys, shutil, textwrap, time, traceback
from pathlib import Path
from typing import Iterator, List, Dict

import httpx, tiktoken
from datasets import load_dataset, get_dataset_config_names, DownloadMode
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    Progress, BarColumn, TimeRemainingColumn,
    TimeElapsedColumn, TextColumn
)
from rich.text import Text

# ───────── CLI ──────────
parser = argparse.ArgumentParser()
parser.add_argument("--prefetch", action="store_true",
                    help="download all subjects then exit")
parser.add_argument("--resume", action="store_true",
                    help="skip subjects already processed (jsonl exists)")
parser.add_argument("-t", "--think-max", type=int, default=512,
                    help="max thinking tokens (default 512)")
args = parser.parse_args()

# ───────── CONSTANTS ─────
ENDPOINT        = os.getenv("LLM_ENDPOINT", "http://127.0.0.1:1234/v1/chat/completions")
MODEL           = "qwen-30b-a3b"
TEMPERATURE     = 0.7
THINK_MAX       = args.think_max
THINK_STOP      = "STOP"
THINK_HEIGHT    = 48
QUESTION_HEIGHT = 11
ANSWER_HEIGHT   = 3
RETRIES         = 3
WRAP_WIDTH      = shutil.get_terminal_size((80, 24)).columns - 4

ENC     = tiktoken.get_encoding("cl100k_base")
CONSOLE = Console()
OUT_DIR = Path("mmlu_runs"); OUT_DIR.mkdir(exist_ok=True)
signal.signal(signal.SIGINT, lambda *_: (CONSOLE.print("\n[red]Abort"), sys.exit(1)))

# ───────── helpers ───────
def chat_req(msgs: List[Dict], *, stream=False):
    payload = {"model": MODEL, "messages": msgs, "temperature": TEMPERATURE, "stream": stream}
    for k in range(RETRIES):
        try:
            return httpx.stream("POST", ENDPOINT, json=payload, timeout=None) if stream \
                   else httpx.post(ENDPOINT, json=payload, timeout=None)
        except (httpx.ConnectError, httpx.RequestError, httpx.HTTPStatusError) as e:
            if isinstance(e, httpx.ConnectError):
                CONSOLE.print(f"[bold red]Server reachable, but no models found. Please load a model.[/]")
                CONSOLE.print("[yellow]Please ensure your LLM server is running and accessible.[/]")
                sys.exit(1)
            if k == RETRIES - 1:
                raise
            time.sleep(2 ** k)

def iter_sse(cm) -> Iterator[str]:
    try:
        with cm as resp:
            resp.raise_for_status()
            for raw in resp.iter_lines():
                if not raw: continue
                s = raw.decode() if isinstance(raw, bytes) else raw
                if not s.startswith("data:"): continue
                s = s[5:].strip()
                if s == "[DONE]": break
                try:
                    data = json.loads(s)["choices"][0]
                    yield data.get("delta", {}).get("content", "") if "delta" in data else data.get("message", {}).get("content", "")
                except json.JSONDecodeError:
                    continue
    except httpx.ConnectError:
        CONSOLE.print(f"[bold red]Server reachable, but no models found. Please load a model.[/]")
        CONSOLE.print("[yellow]Please ensure your LLM server is running and accessible.[/]")
        sys.exit(1)

def safe_load(subject):
    #if subject != "default":
        for attempt in range(3):
            try:
                return load_dataset("edinburgh-dawg/mmlu-redux-2.0",
                                    subject,
                                    split="test",
                                    download_mode=DownloadMode.REUSE_CACHE_IF_EXISTS)
            except Exception as e:
                if attempt == 2:
                    raise
                CONSOLE.print(f"[yellow]{subject}: download failed ({e}), retrying…[/]")
                time.sleep(2 ** attempt)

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
    CONSOLE.clear()
    CONSOLE.print("[bold cyan]Game Mode - MMLU Redux[/]\n")
    
    # Get list of subjects
    subjects = [s for s in get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0") if s != "default"]
    
    # Select subject
    CONSOLE.print("Available subjects:")
    for i, subj in enumerate(subjects):
        CONSOLE.print(f"  [{i+1:2d}] {subj}")
    
    while True:
        try:
            choice = int(CONSOLE.input("\n[bold]Select subject (number): [/]").strip()) - 1
            if 0 <= choice < len(subjects):
                break
        except ValueError:
            pass
        CONSOLE.print("[red]Invalid choice.[/]")
    
    subject = subjects[choice]
    CONSOLE.print(f"\n[green]Loading {subject}...[/]")
    
    try:
        ds = safe_load(subject)
    except Exception as e:
        CONSOLE.print(f"[red]Failed to load subject: {e}[/]")
        return
    
    # Play questions
    score = 0
    total = 0
    
    for i, samp in enumerate(ds):
        CONSOLE.clear()
        CONSOLE.print(f"[bold cyan]{subject} - Question {i+1}/{len(ds)}[/]")
        CONSOLE.print(f"[bold]Score: {score}/{total} ({score/total:.1%} correct)[/]\n" if total > 0 else "")
        
        qtxt = samp["question"]
        choices = [f"{chr(65+j)}. {c}" for j, c in enumerate(samp["choices"])]
        
        CONSOLE.print(f"[bold white]{qtxt}[/]\n")
        for choice in choices:
            CONSOLE.print(f"  {choice}")
        
        # Get user answer
        while True:
            user_ans = CONSOLE.input("\n[bold]Your answer (A-D): [/]").strip().upper()
            if user_ans in "ABCD":
                break
            CONSOLE.print("[red]Please enter A, B, C, or D.[/]")
        
        # Check answer
        correct_idx = samp["answer"]
        correct_letter = chr(65 + correct_idx)
        total += 1
        
        if user_ans == correct_letter:
            score += 1
            CONSOLE.print(f"\n[green]✓ Correct![/]")
        else:
            CONSOLE.print(f"\n[red]✗ Incorrect. The answer is {correct_letter}.[/]")
        
        # Continue?
        if i < len(ds) - 1:
            cont = CONSOLE.input("\n[bold]Continue? (y/n): [/]").strip().lower()
            if cont != 'y':
                break
    
    # Final score
    CONSOLE.clear()
    CONSOLE.print(f"[bold cyan]Game Over![/]\n")
    CONSOLE.print(f"[bold]Final Score: {score}/{total} ({score/total:.1%} correct)[/]")
    CONSOLE.input("\n[bold]Press Enter to exit...[/]")

# ───────── evaluator ───────
def run_subject(name: str, ds, grand_c, grand_t) -> tuple[int,int]:
    correct = total = 0
    results = (OUT_DIR / f"{name}.jsonl").open("w")
    
    # Test connection BEFORE any UI setup
    test_msg = [{"role": "system", "content": "ping"}]
    try:
        # Do a non-streaming test first to check connectivity
        resp = chat_req(test_msg, stream=False)
        resp.raise_for_status()
    except Exception:
        results.close()
        raise  # Let the caller handle this

    progress = Progress(
        "{task.description}", BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        "•", TimeElapsedColumn(),
        "•", TimeRemainingColumn(),
        "•", TextColumn("{task.fields[spd]} it/s {task.fields[lat]} s/it"),
        "•", TextColumn("{task.fields[acc]}"),
        "•", TextColumn("{task.fields[g_acc]}"),
        console=CONSOLE, transient=True,
    )
    task = progress.add_task(f"[bold cyan]{name}",
                             total=len(ds),
                             spd="0.00",
                             lat="—",
                             acc="0/0 (0.0%)",
                             g_acc="0/0 (0.0%)")

    q_panel = Panel("", title="QUESTION", border_style="white", height=QUESTION_HEIGHT)
    t_panel = Panel("", title="THINKING", border_style="cyan",  height=THINK_HEIGHT)
    a_panel = Panel("", title="ANSWER",   border_style="green", height=ANSWER_HEIGHT)

    CONSOLE.clear()
    # Handle system-exit inside live context early to avoid partial renders
    try:
        # Defer entering live context until after we know the LLM is up
        for samp in ds:
            tic = time.perf_counter()

            # Prepare the question/choices for prompts (but don't render yet)
            qtxt = samp["question"]
            choices = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(samp["choices"]))

            # THINKING (connection/probe before Live or UI render)
            reasoning = ""
            tok = 0
            think_prompt = (
                "You are a domain expert. Think step-by-step but stop after "
                f"{THINK_MAX} tokens or when you output `{THINK_STOP}`.\n\n"
                f"{qtxt}\n\n### Choices\n{choices}\n\n<think>"
            )
            t_msg=[{"role":"system","content":"Mode: think"},
                   {"role":"user","content":think_prompt}]
            # Try the connection test BEFORE doing *any* panel/UI rendering
            try:
                check_connect = chat_req(t_msg, stream=True)
            except SystemExit as e:
                results.close()
                sys.exit(e.code)
            except Exception as e:
                results.close()
                raise

            # Only upon success do we render panels and enter Live!
            q_panel.renderable = Text(qtxt + "\n\n" + choices, style="bold white")
            with Live(Group(q_panel, t_panel, a_panel, progress), console=CONSOLE, refresh_per_second=12, screen=True):
                try:
                    for chunk in iter_sse(check_connect):
                        tag = chunk.strip()
                        if tag in ("<think>", "</think>"): continue
                        reasoning += chunk
                        tok += len(ENC.encode(chunk))
                        wrapped = textwrap.wrap(reasoning, width=WRAP_WIDTH) or [""]
                        t_panel.renderable = Text("\n".join(wrapped[-THINK_HEIGHT:]), style="cyan")
                        if tok >= THINK_MAX or THINK_STOP in reasoning:
                            break
                    # ANSWER
                    a_panel.renderable = Text("Thinking...", style="green")
                    ans_prompt = (
                        f"{qtxt}\n\n### Your reasoning\n{reasoning}\n\n### Choices\n{choices}\n\n"
                        "/no_think\nRespond with only ONE letter (A–D)."
                    )
                    ans_msg=[{"role":"system","content":"Mode: answer"},
                             {"role":"user","content":ans_prompt}]
                    letter="?"
                    try:
                        for chunk in iter_sse(chat_req(ans_msg, stream=True)):
                            for ch in chunk:
                                if ch.upper() in "ABCD":
                                    letter = ch.upper(); break
                            if letter in "ABCD":
                                break
                    except SystemExit:
                        results.close()
                        sys.exit(1)
                    a_panel.renderable = Text(f"Model answered: {letter}. Actual answer: {chr(65 + samp['answer'])}", style="bold green")

                    # update metrics
                    total += 1
                    if letter == chr(65 + samp["answer"]):
                        correct += 1
                    elapsed = time.perf_counter() - tic
                    progress.update(task,
                                    advance=1,
                                    spd=f"{1/elapsed:.2f}",
                                    lat=f"{elapsed:.2f}",
                                    acc=f"{correct}/{total} ({correct/total:.1%})",
                                    g_acc=f"{grand_c}/{grand_t} ({(grand_c/grand_t):.1%})" if grand_t > 0 else f"{grand_c}/{grand_t} (n/a)")

                    results.write(json.dumps({
                        "q": qtxt, "pred": letter,
                        "gold": chr(65+samp['answer']),
                        "reason": reasoning}) + "\n")
                except SystemExit:
                    results.close()
                    sys.exit(1)
        results.close()
        return correct, total
    except SystemExit:
        results.close()
        sys.exit(1)
    results.close()
    return correct, total

# ───────── MAIN ───────────
def main():
    # Mode selection
    CONSOLE.clear()
    CONSOLE.print("[bold cyan]MMLU-Redux 2.0 Evaluator[/]\n")
    CONSOLE.print("Select mode:")
    CONSOLE.print("  [bold]1[/] - Benchmark mode (run all subjects)")
    CONSOLE.print("  [bold]2[/] - Game mode (interactive play)")
    
    while True:
        mode = CONSOLE.input("\n[bold]Enter choice (1 or 2): [/]").strip()
        if mode in ["1", "2"]:
            break
        CONSOLE.print("[red]Invalid choice. Please enter 1 or 2.[/]")
    
    if mode == "2":
        # Game mode - interactive single questions
        run_game_mode()
        return
    
    # Benchmark mode
    grand_c = 0
    grand_t = 0
    try:
        for subj in get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0"):
            if subj == "default":  # Explicitly skip "default"
                CONSOLE.print(f"[grey70]Skipping {subj} (default)[/]")
                continue
            if args.resume and (OUT_DIR / f"{subj}.jsonl").exists():
                CONSOLE.print(f"[grey70]Skipping {subj} (exists)[/]")
                continue
            try:
                ds = safe_load(subj)
            except Exception as e:
                CONSOLE.print(f"[red]{subj}: failed after retries, skipping ({e})[/]")
                traceback.print_exc()
                continue
            c, t = run_subject(subj, ds, grand_c, grand_t)
            CONSOLE.print(f"{subj}: {c}/{t} = {c/t:.2%}")
            grand_c += c
            grand_t += t
        if grand_t > 0:
            CONSOLE.rule(f"[bold yellow]OVERALL ACCURACY: {grand_c / grand_t:.2%}")
        else:
            CONSOLE.print("[red]No questions were processed. Accuracy not available.[/]")
    except SystemExit as e:
        # Exit requested, do not attempt to print current/first question panel, just silently exit.
        sys.exit(e.code)
    except Exception as e:
        CONSOLE.print(f"[red]Fatal error: {e}[/]")
        sys.exit(1)


if __name__ == "__main__":
    main()
