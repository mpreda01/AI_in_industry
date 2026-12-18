# Environment of every Part 1 cluster script and job. Source it; it does not create anything.
# All paths are absolute. Caches and tool folders never fall back to the home directory.

# Project folders (the only places where the project writes, with the shared cache below).
export AII_REPO=/scratch.hpc/marco.zocco2/AI_in_industry
export AII_PART1=${AII_REPO}/part_1
export AII_WORK=/scratch.hpc/marco.zocco2/industry
export AII_VENV=${AII_WORK}/venv
export AII_VENV_HF=${AII_WORK}/venv_hf
export AII_LOGS=${AII_WORK}/logs
export AII_RUNS=${AII_WORK}/runs
export AII_DIAGNOSTICS=${AII_WORK}/diagnostics
export AII_SYNSCAPES=${AII_WORK}/synscapes
export AII_CHUNKS=${AII_SYNSCAPES}/chunks
export AII_RAW=${AII_SYNSCAPES}/raw
export AII_PROCESSED=${AII_SYNSCAPES}/processed

# Shared cache (layout agreed for both projects on this scratch space).
export AII_CACHE=/scratch.hpc/marco.zocco2/.cache
export XDG_CACHE_HOME=${AII_CACHE}
export HF_HOME=${AII_CACHE}/huggingface
export TORCH_HOME=${AII_CACHE}/torch
export PIP_CACHE_DIR=${AII_CACHE}/pip

# Tool folders of this project only.
export WANDB_CACHE_DIR=${AII_WORK}/tool_dirs/wandb_cache
export WANDB_CONFIG_DIR=${AII_WORK}/tool_dirs/wandb_config
export WANDB_DATA_DIR=${AII_WORK}/tool_dirs/wandb_data
export MPLCONFIGDIR=${AII_WORK}/tool_dirs/matplotlib
export IMAGEIO_USERDIR=${AII_WORK}/tool_dirs/imageio
# Hugging Face token in a file of this project (mode 600), not in the shared cache under HF_HOME.
export HF_TOKEN_PATH=${AII_WORK}/tool_dirs/hf_token
export HF_HUB_DISABLE_TELEMETRY=1

# Private Hugging Face dataset repo of the run backup (cluster/backup_runs_hf.sh).
export AII_HF_REPO=MZR1/ai_in_industry_runs
# Ignore packages installed in ~/.local.
export PYTHONNOUSERSITE=1

# Return 1 unless every argument is an absolute path inside AII_REPO, AII_WORK or AII_CACHE
# (after resolving '..' and symlinks). Scripts call it before creating or writing anything.
aii_require_allowed_path() {
    local p norm
    for p in "$@"; do
        case "$p" in
            /*) ;;
            *) echo "Refused, not an absolute path: $p" >&2; return 1 ;;
        esac
        norm=$(realpath -m -- "$p")
        case "$norm/" in
            "$AII_REPO"/*|"$AII_WORK"/*|"$AII_CACHE"/*) ;;
            *) echo "Refused, outside $AII_REPO, $AII_WORK and $AII_CACHE: $p" >&2; return 1 ;;
        esac
    done
}

# Return 1 if the folder exists and is not empty.
aii_require_empty_or_missing() {
    if [ -d "$1" ] && [ -n "$(ls -A "$1")" ]; then
        echo "Refused, not empty: $1" >&2
        return 1
    fi
}
