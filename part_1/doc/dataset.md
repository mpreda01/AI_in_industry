# Synscapes: download, extraction and preprocessing on Giano

The training reads the processed dataset at `/scratch.hpc/marco.zocco2/industry/synscapes/processed`
(`paths.dataset_root` in every config). It is built from the official Synscapes archive in four steps, all with the
scripts in `part_1/cluster/`. Every script sources `part_1/cluster/env.sh` (absolute paths, cache and tool folders) and
refuses to write outside `/scratch.hpc/marco.zocco2/AI_in_industry`, `/scratch.hpc/marco.zocco2/industry` and
`/scratch.hpc/marco.zocco2/.cache`.

## Source and license

- Official download page: https://synscapes.on.liu.se/download.html. One `.tar.gz` split into 41 chunks
  (`synscapes.tar.gz.00` to `.40`, 5,000,000,000 bytes each except the last; about 188 GB), about 337 GB extracted.
  No checksums are published: each chunk is checked against the size announced by the server.
- License: non-commercial research use; redistribution and derivative works are not allowed; cite
  Wrenninge and Unger, "Synscapes: A Photorealistic Synthetic Dataset for Street Scene Parsing", arXiv:1810.08705.
  The raw and processed data never go into git.

## Folders

| Path | Content |
| --- | --- |
| `/scratch.hpc/marco.zocco2/industry/venv` | Python virtualenv (`part_1/requirements.txt`, system Python 3.13) |
| `/scratch.hpc/marco.zocco2/industry/synscapes/chunks` | the 41 downloaded chunks and `chunk_sizes.txt` |
| `/scratch.hpc/marco.zocco2/industry/synscapes/raw/Synscapes/img/{rgb,class,depth}` | the only folders the preprocessing reads (25000 files each) |
| `/scratch.hpc/marco.zocco2/industry/synscapes/processed` | `{train,val,test}/{rgb,semseg,depth}` (20000 / 2500 / 2500), `preprocess_manifest.json`, `split_assignment.json` |
| `/scratch.hpc/marco.zocco2/industry/logs` | one log per script run, `ai_in_industry_*` |

## Procedure

All commands run on the Giano login node, from any directory. Start from a clean, pulled checkout:

```bash
cd /scratch.hpc/marco.zocco2/AI_in_industry && git status --short && git pull && git log -1 --format='%h %s'
```

1. **Virtualenv** (minutes; refuses to touch an existing one):

    ```bash
    bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/setup_venv.sh
    ```

2. **Download** (hours) inside `tmux`, so that a lost SSH connection does not stop it. Re-running the script skips
   complete chunks and resumes a partial one.

    ```bash
    tmux new -s ai_in_industry_download
    bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/download_synscapes.sh
    # detach: Ctrl-b then d; reattach: tmux attach -t ai_in_industry_download
    ```

3. **Extraction** inside `tmux`: only `img/rgb`, `img/class`, `img/depth`, with the extraction time as file time
   (`tar --touch`; by default tar would restore the archive's old file times, which a purge based on file age could
   remove). The archive also holds macOS metadata entries `._<number>.png` (18 in `img/rgb`, 1 in `img/class`, found on
   2026-12-02); they are not images and are excluded (`--exclude='._*'`). The script ends with a check of file names
   and counts (25000 per folder, no other entries). It refuses to run on a non-empty `raw/`.

    ```bash
    tmux new -s ai_in_industry_extract
    bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/extract_synscapes.sh
    ```

4. **Preprocessing** as a SLURM job (rtx2080, 4 CPUs, 8 h), with the parameters of the first-round job
   (`--rgb-source rgb --split-seed 42`, 4 workers) and `--jpg-quality 95` written out (the script default).
   It refuses to run with uncommitted changes in the repo or with a non-empty `processed/`, logs the commit, checks the
   raw input before and the processed output after.

    ```bash
    sbatch /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/preprocess_synscapes.sbatch
    squeue -u "$USER"
    # log: /scratch.hpc/marco.zocco2/industry/logs/ai_in_industry_preprocess_<jobid>.log (and .err)
    ```

5. **Verification**: the job log ends with the counts of every split and modality and `OK`. The same check can be run
   again at any time:

    ```bash
    cd /scratch.hpc/marco.zocco2/AI_in_industry/part_1 && \
      /scratch.hpc/marco.zocco2/industry/venv/bin/python -m source.scripts.check_dataset_files processed \
      --root /scratch.hpc/marco.zocco2/industry/synscapes/processed
    ```

6. **Chunks**: kept until the processed dataset is verified; deleted only by hand, after approval
   (`/scratch.hpc/marco.zocco2/industry/synscapes/chunks`).

## Differences from the first-round dataset

- The first-round processed dataset and its `preprocess_manifest.json` were deleted by the cluster for inactivity
  (found on 2026-12-01). The script version that built it was never committed; the rebuild uses the committed
  preprocessing (logic unchanged since `30f8414`).
- The cluster Python changed from 3.11.2 to 3.13.5; packages are the pinned versions of `part_1/requirements.txt`.
- The download method of the first round was not recorded; it was run on the Giano login node, like this procedure.
