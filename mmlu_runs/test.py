#!/usr/bin/env python3
"""
Run MMLU-Redux against a locally-hosted Qwen3-30B-A3B (LM Studio).

Usage examples
--------------
# default 512-token CoT window
python3 test_cot.py

# give the model up to 1 024 thinking tokens
python3 test_cot.py --max_tok 1024
"""

import re
import argparse
import requests
import pandas as pd
from tqdm import tqdm

# ---------- CLI --------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Evaluate Qwen3-30B-A3B on MMLU-Redux with chain-of-thought."
)
parser.add_argument(
    "--max_tok",
    type=int,
    default=512,
    help="maximum tokens the model may generate for its reasoning "
         "(default: 512)",
)
args = parser.parse_args()

# ---------- static config ----------------------------------------------------
HOST  = "http://127.0.0.1:1234"
URL   = f"{HOST}/v1/completions"          # standard OpenAI-style route
MODEL = "qwen"                            # adjust if LM Studio uses another id
DATA  = "mmlu_redux.jsonl"

TEMP  = 0.6
TOP_K = 20
TOP_P = 1.0
MIN_P = 0.0

LETTER_RE = re.compile(r"\b([A-E])\b")   # capture standalone A-E

# ---------- helpers ----------------------------------------------------------
def build_prompt(row: pd.Series) -> str:
    """Zero-shot multiple-choice with CoT instruction."""
    choices = "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(row["choices"]))
    return (
        f"Q: {row['question']}\n{choices}\n"
        "Answer:\n/think\n\n"
        "Please think step by step and finish with only the letter (A-E)."
    )

def query_model(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": args.max_tok,
        "temperature": TEMP,
        "top_k": TOP_K,
        "top_p": TOP_P,
        "min_p": MIN_P,
        "stream": False,
    }
    r = requests.post(URL, json=payload, timeout=600)
    r.raise_for_status()

    # handle diverse response schemas
    try:
        data = r.json()
    except ValueError:
        return r.text  # raw string

    if "choices" in data:
        return data["choices"][0].get("text") or \
               data["choices"][0].get("message", {}).get("content", "")
    for alt in ("output", "text", "response"):
        if alt in data:
            return data[alt]
    return str(data)

def extract_letter(text: str) -> str:
    """Return last standalone capital A-E; empty string if none found."""
    matches = LETTER_RE.findall(text.upper())
    return matches[-1] if matches else ""

# ---------- main loop --------------------------------------------------------
df = pd.read_json(DATA, lines=True)

total = correct = 0
with tqdm(total=len(df),
          desc=f"MMLU-Redux (CoT, max_tok={args.max_tok})") as bar:
    for _, row in df.iterrows():
        total += 1
        reply = query_model(build_prompt(row))
        pred  = extract_letter(reply)
        gold  = chr(65 + int(row["answer"]))
        if pred == gold:
            correct += 1
        bar.set_postfix(acc=f"{correct/total:.2%}", last=pred or "–")
        bar.update()

print(f"\nFinal accuracy: {correct/total:.2%}")
