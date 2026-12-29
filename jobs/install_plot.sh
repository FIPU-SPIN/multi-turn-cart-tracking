#!/bin/bash
# Builds envs/plot (only for the figures). Run once on the login node.
set -euo pipefail
cd "$(dirname "$0")/.."
module load utils/python/3.12.2
unset PYTHONPATH; export PYTHONNOUSERSITE=1
python3 -m venv envs/plot
if [ -f jobs/plot.freeze.txt ]; then
  envs/plot/bin/python -m pip install -q -r jobs/plot.freeze.txt
else
  envs/plot/bin/python -m pip install -q matplotlib pytest
  envs/plot/bin/python -m pip freeze > jobs/plot.freeze.txt
fi
envs/plot/bin/python -m pip check
