#!/bin/bash
#SBATCH --job-name=ai_in_industry_preprocess
#SBATCH --partition=rtx2080
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch.hpc/marco.zocco2/industry/logs/ai_in_industry_preprocess_%j.log
#SBATCH --error=/scratch.hpc/marco.zocco2/industry/logs/ai_in_industry_preprocess_%j.err
#SBATCH --chdir=/scratch.hpc/marco.zocco2/industry
# The job is CPU/IO-bound; --gres=gpu:1 because every job on this cluster must request one GPU.
#SBATCH --gres=gpu:1

# Preprocess the extracted Synscapes into the layout the loader reads (AII_PROCESSED), with the parameters of the
# first-round job (rgb source, split seed 42, 4 workers) and the JPEG quality written out (95, the script default).
# Submit from the login node:
#     sbatch /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/preprocess_synscapes.sbatch
# Refuses to run with uncommitted changes in the repo or with a non-empty AII_PROCESSED.
set -euo pipefail
source /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/env.sh

RGB_SOURCE=rgb
SPLIT_SEED=42
JPG_QUALITY=95
EXPECTED_COUNT=25000

aii_require_allowed_path "$AII_PROCESSED" "$AII_LOGS" || exit 1
aii_require_empty_or_missing "$AII_PROCESSED" || exit 1
if [ -n "$(git -C "$AII_REPO" status --porcelain)" ]; then
    echo "Refused, uncommitted changes in $AII_REPO" >&2
    exit 1
fi

echo "date: $(date -Is)  host: $(hostname)  job: ${SLURM_JOB_ID:-none}  cpus: $SLURM_CPUS_PER_TASK"
echo "repo commit: $(git -C "$AII_REPO" rev-parse HEAD)"
echo "python: $("$AII_VENV/bin/python" --version 2>&1)  venv: $AII_VENV"
echo "input: ${AII_RAW}/Synscapes  output: $AII_PROCESSED"
echo "rgb_source=$RGB_SOURCE split_seed=$SPLIT_SEED jpg_quality=$JPG_QUALITY workers=$SLURM_CPUS_PER_TASK"

cd "$AII_PART1"
"$AII_VENV/bin/python" -m source.scripts.check_dataset_files raw --root "${AII_RAW}/Synscapes" \
    --expected-count "$EXPECTED_COUNT"

"$AII_VENV/bin/python" "${AII_PART1}/source/datasets/preprocess_synscapes.py" \
    --synscapes-root "${AII_RAW}/Synscapes" \
    --output-root "$AII_PROCESSED" \
    --labels-py "${AII_PART1}/labels.py" \
    --rgb-source "$RGB_SOURCE" \
    --split-seed "$SPLIT_SEED" \
    --jpg-quality "$JPG_QUALITY" \
    --workers "$SLURM_CPUS_PER_TASK"

"$AII_VENV/bin/python" -m source.scripts.check_dataset_files processed --root "$AII_PROCESSED"
du -sh "$AII_PROCESSED"
echo "done: $(date -Is)"
