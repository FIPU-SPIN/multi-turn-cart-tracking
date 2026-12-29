#!/bin/bash
# Builds envs/train (Transformers + PEFT) with the versions in train.freeze.txt. Run once on the login node.
set -euo pipefail
cd "$(dirname "$0")/.."
module load utils/python/3.12.2
unset PYTHONPATH; export PYTHONNOUSERSITE=1
python3 -m venv envs/train
envs/train/bin/python -m pip install -q -U pip
envs/train/bin/python -m pip install -q torch transformers peft accelerate safetensors sentencepiece protobuf pytest \
  -c jobs/train.freeze.txt --extra-index-url https://download.pytorch.org/whl/cu126
envs/train/bin/python -m pip check
