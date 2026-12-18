"""Selection of finished training runs and of their files for the off-cluster backup. Standard library only, so the
backup virtualenv does not need the training dependencies.

A run is finished when the job log of train.sbatch names its run directory ("Run directory: ...", printed by
source.scripts.train) and ends with the "done: ..." line, which train.sbatch prints only after the training
process exited with status 0.
"""
import os
import re
from dataclasses import dataclass

JOB_LOG_RE = re.compile(r'^ai_in_industry_train_(\d+)\.log$')
RUN_DIR_RE = re.compile(r'^Run directory: (.+)$', re.MULTILINE)
DONE_RE = re.compile(r'^done: ', re.MULTILINE)
EXCLUDED_DIRS = ('predictions',)  # top-level folders of a run directory left out of the backup
CHECKPOINT_DIR = 'checkpoints'    # top-level folder: the best checkpoint and, if it is another epoch, the latest one
BEST_CHECKPOINT_RE = re.compile(r'^best-epoch(\d+)\.ckpt$')
LATEST_CHECKPOINT_RE = re.compile(r'^last-epoch(\d+)\.ckpt$')
CHECKPOINT_SUFFIX = '.ckpt'
REPO_RUNS = 'runs'  # folder of the backup repo that holds one folder per run
REPO_DIAGNOSTICS = 'diagnostics'  # folder of the backup repo with the diagnosis results and their job logs
DIAGNOSE_LOG_RE = re.compile(r'^ai_in_industry_diagnose_(\d+)\.log$')


@dataclass
class FinishedRun:
    name: str        # run directory name, e.g. joint_seed42_20261202-201424
    run_dir: str     # absolute path of the run directory
    job_id: str
    job_files: list  # absolute paths of the job .log and, if present, .err


def require_absolute(where, path):
    """Return the normalized path; ValueError if it is relative (same rule as source.utils.config, which cannot be
    imported here: it needs the training dependencies)."""
    if not os.path.isabs(path):
        raise ValueError(f'{where} must be an absolute path, got {path!r}')
    return os.path.normpath(path)


def find_runs(runs_dir, logs_dir):
    """Return (finished, skipped).

    finished: one FinishedRun per run directory whose job log ends with "done:", sorted by name.
    skipped: (name, reason) for every other run directory in runs_dir and for job logs that do not name a run
    directory inside runs_dir.
    """
    runs_dir = require_absolute('runs_dir', runs_dir)
    logs_dir = require_absolute('logs_dir', logs_dir)
    finished, pending, skipped = {}, {}, []
    for log_name in sorted(os.listdir(logs_dir)):
        match = JOB_LOG_RE.match(log_name)
        if not match:
            continue
        job_id = match.group(1)
        log_path = os.path.join(logs_dir, log_name)
        with open(log_path, errors='replace') as f:
            text = f.read()
        run_match = RUN_DIR_RE.search(text)
        if run_match is None:
            skipped.append((log_name, 'no run directory in the job log'))
            continue
        run_dir = os.path.normpath(run_match.group(1).strip())
        if not os.path.isabs(run_dir) or os.path.dirname(run_dir) != runs_dir:
            skipped.append((log_name, f'run directory outside {runs_dir}: {run_dir}'))
            continue
        name = os.path.basename(run_dir)
        if not os.path.isdir(run_dir):
            skipped.append((log_name, f'run directory missing: {run_dir}'))
            continue
        if DONE_RE.search(text) is None:
            pending[name] = f'job {job_id} not finished (running, failed or cancelled)'
            continue
        if name in finished:
            raise ValueError(f'run {name} is named by two finished job logs: {finished[name].job_id} and {job_id}')
        err_path = os.path.join(logs_dir, f'ai_in_industry_train_{job_id}.err')
        job_files = [log_path] + ([err_path] if os.path.isfile(err_path) else [])
        finished[name] = FinishedRun(name=name, run_dir=run_dir, job_id=job_id, job_files=job_files)
    for name in sorted(os.listdir(runs_dir)):
        if name not in finished and os.path.isdir(os.path.join(runs_dir, name)):
            skipped.append((name, pending.get(name, 'no job log names this run directory')))
    return [finished[n] for n in sorted(finished)], skipped


def _kept_checkpoints(checkpoint_dir):
    """Names in checkpoints/ to back up: best-epochNN.ckpt, and last-epochNN.ckpt when its epoch differs from every
    best epoch (otherwise it holds the same weights). last.ckpt and the periodic epochNN.ckpt are left out."""
    names = os.listdir(checkpoint_dir) if os.path.isdir(checkpoint_dir) else []
    best_epochs = {int(m.group(1)) for m in map(BEST_CHECKPOINT_RE.match, names) if m}
    kept = {n for n in names if BEST_CHECKPOINT_RE.match(n)}
    kept |= {n for n in names if LATEST_CHECKPOINT_RE.match(n)
             and int(LATEST_CHECKPOINT_RE.match(n).group(1)) not in best_epochs}
    return kept


def backup_files(run):
    """Return [(local path, path in the repo)] for one finished run: every regular file of the run directory except
    the top-level EXCLUDED_DIRS, with only the best checkpoint (checkpoints/best-epochNN.ckpt) and, if it is another
    epoch, the latest one (checkpoints/last-epochNN.ckpt), and no other checkpoint file, plus the job logs under
    <run>/job/. Symbolic links are skipped (W&B links latest-run and debug logs to files that are inside the run
    directory anyway)."""
    kept = _kept_checkpoints(os.path.join(run.run_dir, CHECKPOINT_DIR))
    files = []
    for root, dirs, names in os.walk(run.run_dir):
        rel_root = os.path.relpath(root, run.run_dir)
        dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(root, d))
                         and not (rel_root == '.' and d in EXCLUDED_DIRS))
        for name in sorted(names):
            path = os.path.join(root, name)
            if os.path.islink(path):
                continue
            if rel_root == CHECKPOINT_DIR:
                if name not in kept:
                    continue
            elif name.endswith(CHECKPOINT_SUFFIX):
                continue
            rel = name if rel_root == '.' else f'{rel_root.replace(os.sep, "/")}/{name}'
            files.append((path, f'{REPO_RUNS}/{run.name}/{rel}'))
    for path in run.job_files:
        files.append((path, f'{REPO_RUNS}/{run.name}/job/{os.path.basename(path)}'))
    return files


def best_checkpoints(files):
    """Repo paths of the best checkpoints in a backup_files list (one per run with save_top_k=1)."""
    return [r for _, r in files if f'/{CHECKPOINT_DIR}/' in r and BEST_CHECKPOINT_RE.match(r.rsplit('/', 1)[1])]


def latest_checkpoints(files):
    """Repo paths of the latest-epoch checkpoints in a backup_files list (present only when not the best epoch)."""
    return [r for _, r in files if f'/{CHECKPOINT_DIR}/' in r and LATEST_CHECKPOINT_RE.match(r.rsplit('/', 1)[1])]


def marker_path(run):
    """Path in the repo whose presence means the run is already backed up (its job log, uploaded in the same commit
    as the rest of the run)."""
    return f'{REPO_RUNS}/{run.name}/job/ai_in_industry_train_{run.job_id}.log'


def diagnostics_files(diagnostics_dir, logs_dir):
    """Return [(local path, path in the repo)] of the diagnosis results: every JSON file directly in diagnostics_dir
    (diagnostics/<name>) and, for every finished diagnosis job (its log has the done: line), the job .log and .err
    (diagnostics/job/<name>). Logs of unfinished jobs are left for a later backup run."""
    files = []
    if os.path.isdir(diagnostics_dir):
        for name in sorted(os.listdir(diagnostics_dir)):
            path = os.path.join(diagnostics_dir, name)
            if name.endswith('.json') and os.path.isfile(path) and not os.path.islink(path):
                files.append((path, f'{REPO_DIAGNOSTICS}/{name}'))
    for name in sorted(os.listdir(logs_dir)):
        if not DIAGNOSE_LOG_RE.match(name):
            continue
        log = os.path.join(logs_dir, name)
        with open(log, errors='replace') as f:
            if not DONE_RE.search(f.read()):
                continue
        files.append((log, f'{REPO_DIAGNOSTICS}/job/{name}'))
        err = log[:-len('.log')] + '.err'
        if os.path.isfile(err):
            files.append((err, f'{REPO_DIAGNOSTICS}/job/{os.path.basename(err)}'))
    return files
