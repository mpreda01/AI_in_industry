# Backup of the training runs

The cluster scratch space deletes files that are not used for some time (it removed the first-round run folders and the
first processed dataset). Finished runs are therefore copied to a private Hugging Face dataset repo,
`AII_HF_REPO` in `cluster/env.sh`.

## What is uploaded

One commit per finished run, under `runs/<run name>/`:

- everything in the run directory (`config.yaml`, `run_info.json`, `final_metrics.json`, `csv/`, `wandb/`), except
  `predictions/` (test prediction PNGs);
- of `checkpoints/`, the best checkpoint `best-epochNN.ckpt` (needed for the test evaluation) and, when it is another
  epoch, the latest one `last-epochNN.ckpt` (final weights); `last.ckpt` (written by runs before the checkpoint
  change: a copy of the best checkpoint) and the periodic `epochNN.ckpt` are left out;
- the job logs `ai_in_industry_train_<job>.log` and `.err`, under `runs/<run name>/job/`.

A run is finished when its job log (`train.sbatch`) names the run directory and ends with `done:`, printed only after
training exited without error. Running, failed and cancelled runs are listed as skipped. A run already in the repo
is not uploaded again; nothing is deleted, in the repo or on scratch.

Diagnosis results (`industry/diagnostics/`, written by `cluster/diagnose_resolution.sbatch`): every JSON file under
`diagnostics/`, and the `.log` / `.err` of every finished diagnosis job (log ends with `done:`) under
`diagnostics/job/`; one commit per backup run with the files not yet in the repo.

The repo must stay private: the W&B images contain Synscapes frames and labels, and the Synscapes license does not
allow redistribution. The script refuses to upload to a repo that is not private.

## Setup (once)

1. On huggingface.co: New dataset, name as in `AII_HF_REPO`, visibility Private.
2. Settings, Access Tokens, Create new token, Fine-grained: under Repositories permissions select only that repo, with
   read and write access to its contents.
3. On the login node, save the token in `HF_TOKEN_PATH` (mode 600, outside the shared cache; not echoed, not in the
   shell history):

   ```bash
   source /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/env.sh
   mkdir -p "$(dirname "$HF_TOKEN_PATH")"
   ( umask 077; read -rs -p 'HF token: ' t; echo; printf '%s' "$t" > "$HF_TOKEN_PATH" )
   ls -l "$HF_TOKEN_PATH"
   ```

   `hf auth login` is not used: it would also write the token list under `HF_HOME`, in the shared cache.
4. Create the backup virtualenv (separate from the training one):
   `bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/setup_venv_hf.sh`

## After each batch of runs

On the login node (it needs internet):

```bash
bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/backup_runs_hf.sh --dry-run
bash /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/backup_runs_hf.sh
```

The dry run checks the token and that the repo is private, and lists what would be uploaded. Each call writes
`industry/logs/ai_in_industry_backup_<time>.log`.

## Restoring a run and syncing W&B

On any machine with `huggingface_hub` and `wandb`:

```bash
hf download <AII_HF_REPO> --repo-type dataset --include 'runs/<run name>/*' --local-dir <folder>
wandb sync <folder>/runs/<run name>/wandb/offline-run-*
```
