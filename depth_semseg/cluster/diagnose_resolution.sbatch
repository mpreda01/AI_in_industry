#!/bin/bash
#SBATCH --job-name=ai_in_industry_diagnose
#SBATCH --partition=rtx2080
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch.hpc/marco.zocco2/industry/logs/ai_in_industry_diagnose_%j.log
#SBATCH --error=/scratch.hpc/marco.zocco2/industry/logs/ai_in_industry_diagnose_%j.err
#SBATCH --chdir=/scratch.hpc/marco.zocco2/industry

# Depth and segmentation metrics of one checkpoint on the validation split (default) or, with --split test, on the
# test split (once per checkpoint), in the modes full / tiled / full_areapool.
# Submit from the login node:
#     sbatch /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/diagnose_resolution.sbatch \
#         /scratch.hpc/marco.zocco2/industry/runs/<run> \
#         /scratch.hpc/marco.zocco2/industry/runs/<run>/checkpoints/<checkpoint> \
#         [--split test] [--modes ...] [--tile N] [--stride N]
# <checkpoint>: best-epochNN.ckpt, last-epochNN.ckpt or epochNN.ckpt.
# The run directory must be in industry/runs; reads it, never writes there. Result: one JSON file in
# industry/diagnostics/<run>_<checkpoint>[_test]_<time>_job<id>.json. Refuses to run with uncommitted changes in the
# repo.
set -euo pipefail
source /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/env.sh

if [ "$#" -lt 2 ]; then
    echo "Usage: sbatch diagnose_resolution.sbatch <run dir in $AII_RUNS> <checkpoint in <run dir>/checkpoints: best-epochNN.ckpt, last-epochNN.ckpt or epochNN.ckpt> [--split test] [--modes ...] [--tile N] [--stride N]" >&2
    exit 2
fi
RUN_DIR=${1%/}
CHECKPOINT=$2
shift 2

case "$RUN_DIR" in
    "$AII_RUNS"/*/*|"$AII_RUNS"/) echo "Refused, the run directory must be directly in $AII_RUNS: $RUN_DIR" >&2; exit 1 ;;
    "$AII_RUNS"/*) ;;
    *) echo "Refused, the run directory must be directly in $AII_RUNS: $RUN_DIR" >&2; exit 1 ;;
esac
if [ ! -d "$RUN_DIR" ]; then
    echo "Refused, run directory not found: $RUN_DIR" >&2
    exit 1
fi
case "$CHECKPOINT" in
    "$RUN_DIR"/checkpoints/best-epoch[0-9]*.ckpt|"$RUN_DIR"/checkpoints/last-epoch[0-9]*.ckpt|"$RUN_DIR"/checkpoints/epoch[0-9]*.ckpt) ;;
    *) echo "Refused, the checkpoint must be $RUN_DIR/checkpoints/best-epochNN.ckpt, last-epochNN.ckpt or epochNN.ckpt: $CHECKPOINT" >&2; exit 1 ;;
esac
if [ ! -f "$CHECKPOINT" ]; then
    echo "Refused, checkpoint not found: $CHECKPOINT" >&2
    exit 1
fi
for arg in "$@"; do
    case "$arg" in
        --run-dir*|--checkpoint*|--out*|--limit-batches*)
            echo "Refused, '$arg': run directory, checkpoint and output are set by the job; no batch limit" >&2
            exit 1 ;;
    esac
done
aii_require_allowed_path "$AII_DIAGNOSTICS" "$AII_LOGS" "$MPLCONFIGDIR" || exit 1
if [ -n "$(git -C "$AII_REPO" status --porcelain)" ]; then
    echo "Refused, uncommitted changes in $AII_REPO" >&2
    exit 1
fi
mkdir -p "$AII_DIAGNOSTICS" "$MPLCONFIGDIR"
CKPT_NAME=$(basename "$CHECKPOINT" .ckpt)
SPLIT_TAG=
prev=
for arg in "$@"; do
    if [ "$prev" = "--split" ] && [ "$arg" = "test" ] || [ "$arg" = "--split=test" ]; then SPLIT_TAG=_test; fi
    prev=$arg
done
OUT_NAME=$(basename "$RUN_DIR")_${CKPT_NAME}${SPLIT_TAG}_$(date +%Y%m%d-%H%M%S)_job${SLURM_JOB_ID:-none}.json
OUT=${AII_DIAGNOSTICS}/${OUT_NAME}

echo "date: $(date -Is)  host: $(hostname)  job: ${SLURM_JOB_ID:-none}  cpus: ${SLURM_CPUS_PER_TASK:-unset}"
echo "repo commit: $(git -C "$AII_REPO" rev-parse HEAD)"
echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi not available')"
echo "python: $("$AII_VENV/bin/python" --version 2>&1)  venv: $AII_VENV"
echo "run dir: $RUN_DIR  checkpoint: $CHECKPOINT  extra: ${*:-none}"
echo "output: $OUT"

cd "$AII_PART1"
"$AII_VENV/bin/python" -u -m source.scripts.diagnose_resolution --run-dir "$RUN_DIR" --checkpoint "$CHECKPOINT" \
    --out "$OUT" "$@"
echo "done: $(date -Is)"
