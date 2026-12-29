#!/bin/bash
# Builds envs/serve (vLLM) with the versions in serve.freeze.txt. Run once on the login node.
set -euo pipefail
cd "$(dirname "$0")/.."
module load utils/python/3.12.2
unset PYTHONPATH; export PYTHONNOUSERSITE=1
python3 -m venv envs/serve
envs/serve/bin/python -m pip install -q -U pip
envs/serve/bin/python -m pip install -q -r jobs/serve.freeze.txt --extra-index-url https://download.pytorch.org/whl/cu129
# Supek Python has no sqlite3, which vLLM imports
cp jobs/serve_sitecustomize.py envs/serve/lib/python3.12/site-packages/sitecustomize.py
envs/serve/bin/python -m pip check
