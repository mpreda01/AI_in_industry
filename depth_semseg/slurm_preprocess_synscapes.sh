#!/bin/bash
#SBATCH --job-name=preprocess_synscapes
#SBATCH --mail-type=ALL
#SBATCH --mail-user=matteo.preda2@studio.unibo.it
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --partition=rtx2080
#SBATCH --output=preprocess_synscapes_%j.log
#SBATCH --error=preprocess_synscapes_%j.err
#SBATCH --chdir=/scratch.hpc/matteo.preda
# GPU note: the job is CPU/IO-bound (EXR decode + LUT lookup + jpeg encode) and never uses the GPU;
# --gres=gpu:1 is kept because every job on this cluster must request one GPU.
#SBATCH --gres=gpu:1

# Record of the job that produced the processed dataset in OUTPUT_ROOT (split seed 42).
# The dataset already exists: re-running writes into OUTPUT_ROOT (existing files are skipped
# unless --overwrite is added).

# --- Paths and parameters -------------------------------------------------------------
# Python virtual environment, populated with `pip3 install -r requirements.txt --no-cache-dir`
# (pip's default cache lives in the 400 MB home quota and fills it fast).
VENV_DIR=/scratch.hpc/matteo.preda/industry/indus/venv

# Absolute path to the ORIGINAL raw Synscapes root (contains img/ and meta/). Never written to.
SYNSCAPES_ROOT=/scratch.hpc/matteo.preda/industry/synscapes/Synscapes

# Where the Miniscapes-formatted output is written. Must be on a quota-exempt path such as
# /scratch.hpc/: 25000 images across rgb/semseg/depth take tens of GB.
OUTPUT_ROOT=/scratch.hpc/matteo.preda/industry/synscapes/synscapes_processed

# Split seed: fixed and logged (see preprocess_manifest.json in OUTPUT_ROOT after
# the run). Change only if you deliberately want a different train/val/test split.
SPLIT_SEED=42
# --------------------------------------------------------------------------------------

# Absolute path of part_1/, from the path of this job script (independent of --chdir).
SCRIPT_PATH=$(realpath "$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}')")
PART1_DIR=$(dirname "$SCRIPT_PATH")

echo "Preprocessing Synscapes -> Miniscapes"
echo "  part1_dir=${PART1_DIR}"
echo "  synscapes_root=${SYNSCAPES_ROOT}"
echo "  output_root=${OUTPUT_ROOT}"
echo "  split_seed=${SPLIT_SEED}"
echo "  cpus=${SLURM_CPUS_PER_TASK}"

"${VENV_DIR}/bin/python3" "${PART1_DIR}/source/datasets/preprocess_synscapes.py" \
  --synscapes-root "${SYNSCAPES_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --labels-py "${PART1_DIR}/labels.py" \
  --rgb-source rgb \
  --split-seed "${SPLIT_SEED}" \
  --workers "${SLURM_CPUS_PER_TASK}"
