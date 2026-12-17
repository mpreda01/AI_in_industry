#!/bin/bash
#SBATCH --job-name=ai_in_industry_train
#SBATCH --partition=rtx2080
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch.hpc/marco.zocco2/industry/logs/ai_in_industry_train_%j.log
#SBATCH --error=/scratch.hpc/marco.zocco2/industry/logs/ai_in_industry_train_%j.err
#SBATCH --chdir=/scratch.hpc/marco.zocco2/industry

# Train one experiment config with one seed. Submit from the login node:
#     sbatch /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/train.sbatch \
#         /scratch.hpc/marco.zocco2/AI_in_industry/part_1/configs/<experiment>.yaml <seed> [section.key=value ...]
# The config must be a file in part_1/configs/; the seed is passed as experiment.seed; the dataset and output paths
# come from the config and cannot be overridden. Refuses to run with uncommitted changes in the repo.
# Resources as in the first-round job (4 CPUs = data.workers, 31G, 12 h).
set -euo pipefail
source /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/env.sh

if [ "$#" -lt 2 ]; then
    echo "Usage: sbatch train.sbatch <absolute path of part_1/configs/<experiment>.yaml> <seed> [section.key=value ...]" >&2
    exit 2
fi
CONFIG=$1
SEED=$2
shift 2

case "$CONFIG" in
    "$AII_PART1"/configs/*.yaml) ;;
    *) echo "Refused, the config must be a file in $AII_PART1/configs/: $CONFIG" >&2; exit 1 ;;
esac
if [ ! -f "$CONFIG" ]; then
    echo "Refused, config not found: $CONFIG" >&2
    exit 1
fi
if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
    echo "Refused, the seed must be a non-negative integer: $SEED" >&2
    exit 1
fi
for override in "$@"; do
    case "${override%%=*}" in
        paths.*|dataset_root|output_dir|experiment.seed|seed)
            echo "Refused, '$override': paths come from the config and the seed from the second argument" >&2
            exit 1 ;;
    esac
done
aii_require_allowed_path "$AII_RUNS" "$AII_LOGS" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR" \
    "$MPLCONFIGDIR" || exit 1
if [ -n "$(git -C "$AII_REPO" status --porcelain)" ]; then
    echo "Refused, uncommitted changes in $AII_REPO" >&2
    exit 1
fi
mkdir -p "$AII_RUNS" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR" "$MPLCONFIGDIR"

echo "date: $(date -Is)  host: $(hostname)  job: ${SLURM_JOB_ID:-none}  cpus: ${SLURM_CPUS_PER_TASK:-unset}"
echo "repo commit: $(git -C "$AII_REPO" rev-parse HEAD)"
echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi not available')"
echo "python: $("$AII_VENV/bin/python" --version 2>&1)  venv: $AII_VENV"
echo "config: $CONFIG  seed: $SEED  overrides: ${*:-none}"

cd "$AII_PART1"
"$AII_VENV/bin/python" -u -m source.scripts.train --config "$CONFIG" "experiment.seed=$SEED" "$@"
echo "done: $(date -Is)"
