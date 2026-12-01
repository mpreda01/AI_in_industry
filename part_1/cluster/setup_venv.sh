#!/bin/bash
# Create the Part 1 virtualenv from the pinned requirements. Run on the login node:
#     bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/setup_venv.sh
# Refuses to touch an existing virtualenv.
set -euo pipefail
source /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/env.sh

PYTHON=/usr/bin/python3
REQUIREMENTS=${AII_PART1}/requirements.txt
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=${AII_LOGS}/ai_in_industry_setup_venv_${STAMP}.log

aii_require_allowed_path "$AII_VENV" "$AII_LOGS" "$PIP_CACHE_DIR" || exit 1
if [ -e "$AII_VENV" ]; then
    echo "Refused, the virtualenv already exists: $AII_VENV" >&2
    exit 1
fi
mkdir -p "$AII_LOGS" "$PIP_CACHE_DIR"
exec > >(tee -a "$LOG") 2>&1

echo "date: $(date -Is)  host: $(hostname)"
echo "repo commit: $(git -C "$AII_REPO" rev-parse HEAD)"
echo "python: $PYTHON ($("$PYTHON" --version 2>&1))"
echo "venv: $AII_VENV"
echo "requirements: $REQUIREMENTS"
echo "pip cache: $PIP_CACHE_DIR"

"$PYTHON" -m venv "$AII_VENV"
"$AII_VENV/bin/python" -m pip install -r "$REQUIREMENTS"
FREEZE=${AII_LOGS}/ai_in_industry_venv_freeze_${STAMP}.txt
"$AII_VENV/bin/python" -m pip freeze > "$FREEZE"
echo "installed: $(grep -c . "$FREEZE" || true) packages; key versions:"
grep -i -E '^(torch|torchvision|numpy|pytorch-lightning|wandb)==' "$FREEZE" || true
echo "freeze: $FREEZE"
echo "log: $LOG"
echo "done: $(date -Is)"
