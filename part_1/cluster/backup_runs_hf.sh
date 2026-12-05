#!/bin/bash
# Back up finished training runs (best checkpoint only, no test predictions) and their job logs to the private
# Hugging Face dataset repo AII_HF_REPO. Run on the login node (it needs internet):
#     bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/backup_runs_hf.sh [--dry-run]
# Uploads only runs not yet in the repo; never deletes anything, in the repo or on scratch. Procedure: doc/backup.md.
set -euo pipefail
source /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/env.sh

case "$*" in
    ''|--dry-run) ;;
    *) echo "Usage: bash backup_runs_hf.sh [--dry-run]" >&2; exit 2 ;;
esac
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=${AII_LOGS}/ai_in_industry_backup_${STAMP}.log

aii_require_allowed_path "$AII_VENV_HF" "$AII_LOGS" "$AII_RUNS" "$HF_TOKEN_PATH" "$HF_HOME" || exit 1
if [ ! -x "$AII_VENV_HF/bin/python" ]; then
    echo "Refused, no backup virtualenv (run setup_venv_hf.sh first): $AII_VENV_HF" >&2
    exit 1
fi
if [ ! -f "$HF_TOKEN_PATH" ]; then
    echo "Refused, no token file (see part_1/doc/backup.md): $HF_TOKEN_PATH" >&2
    exit 1
fi
if [ "$(stat -c %a "$HF_TOKEN_PATH")" != 600 ]; then
    echo "Refused, the token file must have mode 600 (chmod 600 $HF_TOKEN_PATH)" >&2
    exit 1
fi
mkdir -p "$AII_LOGS"
exec > >(tee -a "$LOG") 2>&1

echo "date: $(date -Is)  host: $(hostname)"
echo "repo commit: $(git -C "$AII_REPO" rev-parse HEAD)"
echo "backup repo: $AII_HF_REPO  runs: $AII_RUNS  logs: $AII_LOGS  diagnostics: $AII_DIAGNOSTICS  ${1:-}"

cd "$AII_PART1"
"$AII_VENV_HF/bin/python" -m source.scripts.backup_runs_hf --runs-dir "$AII_RUNS" --logs-dir "$AII_LOGS" \
    --diagnostics-dir "$AII_DIAGNOSTICS" --repo "$AII_HF_REPO" "$@"
echo "log: $LOG"
echo "done: $(date -Is)"
