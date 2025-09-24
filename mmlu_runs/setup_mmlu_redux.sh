#!/usr/bin/env zsh

# 1. Create & activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Upgrade pip and install dependencies
pip install --upgrade pip
pip install datasets pandas tqdm requests

# 3. Download & concatenate all MMLU-Redux configs
python3 - <<'EOF'
from datasets import get_dataset_config_names, load_dataset
from datasets import concatenate_datasets
import os

# Choose the dataset repo: change to "edinburgh-dawg/mmlu-redux-2.0" for the 57-subject version
REPO = "edinburgh-dawg/mmlu-redux"
OUTPUT = "mmlu_redux.jsonl"

# Retrieve all available configs
configs = get_dataset_config_names(REPO)
print(f"Found configs: {configs}")  # shows subjects like 'anatomy', 'astronomy', ... :contentReference[oaicite:6]{index=6}

# Load each config's test split and collect datasets
datasets = []
for cfg in configs:
    print(f"Loading config '{cfg}'...")
    ds = load_dataset(REPO, cfg, split="test")
    datasets.append(ds)

# Concatenate into one Dataset
full = concatenate_datasets(datasets)
print(f"Total examples across all configs: {len(full)}")  # ~3000 for original, ~5700 for Redux-2.0

# Export as JSON-Lines
full.to_json(OUTPUT, orient="records", lines=True)  # default JSON-Lines format :contentReference[oaicite:7]{index=7}
print(f"Wrote {OUTPUT}")
EOF

# 4. Confirm download
if [[ -s mmlu_redux.jsonl ]]; then
  echo "✅ mmlu_redux.jsonl is ready ($(wc -l < mmlu_redux.jsonl) lines)."
else
  echo "❌ Download failed or file is empty."
  exit 1
fi
