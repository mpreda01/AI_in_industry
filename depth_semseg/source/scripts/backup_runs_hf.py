"""Back up finished training runs to a private Hugging Face dataset repo: one commit per run, with the run directory
(best and, if another epoch, latest checkpoint; no test predictions) and its job logs. With --diagnostics-dir, also the
diagnosis results (JSON files and the logs of finished diagnosis jobs), in one commit for the files not yet in the
repo. Files already in the repo are skipped; nothing is deleted, in the repo or locally. Refuses to upload unless the
repo exists and is private. The token is read by huggingface_hub (HF_TOKEN or the file HF_TOKEN_PATH).

Run from part_1/ (on the cluster through cluster/backup_runs_hf.sh):
    python -m source.scripts.backup_runs_hf --runs-dir /abs/runs --logs-dir /abs/logs --repo user/name
        [--diagnostics-dir /abs/diagnostics] [--dry-run]
"""
import argparse
import os
import sys

from source.utils.run_backup import (backup_files, best_checkpoints, diagnostics_files, find_runs, latest_checkpoints,
                                     marker_path, require_absolute)

REPO_TYPE = 'dataset'


def _size(files):
    return sum(os.path.getsize(path) for path, _ in files)


def main(argv=None, api=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs-dir', required=True, help='absolute path of the folder with the run directories')
    parser.add_argument('--logs-dir', required=True, help='absolute path of the folder with the job logs')
    parser.add_argument('--repo', required=True, help='Hugging Face dataset repo id, user/name')
    parser.add_argument('--diagnostics-dir', help='absolute path of the folder with the diagnosis JSON files')
    parser.add_argument('--dry-run', action='store_true', help='check token and repo, list what would be uploaded')
    args = parser.parse_args(argv)
    runs_dir = require_absolute('--runs-dir', args.runs_dir)
    logs_dir = require_absolute('--logs-dir', args.logs_dir)
    diagnostics_dir = require_absolute('--diagnostics-dir', args.diagnostics_dir) if args.diagnostics_dir else None

    finished, skipped = find_runs(runs_dir, logs_dir)
    for name, reason in skipped:
        print(f'skipped: {name}: {reason}')

    from huggingface_hub import CommitOperationAdd, HfApi, get_token
    if get_token() is None:
        print('Refused: no Hugging Face token (HF_TOKEN or the file HF_TOKEN_PATH)', file=sys.stderr)
        return 1
    api = api if api is not None else HfApi()
    info = api.repo_info(args.repo, repo_type=REPO_TYPE)
    if info.private is not True:
        print(f'Refused: the repo {args.repo} is not private', file=sys.stderr)
        return 1
    remote = set(api.list_repo_files(args.repo, repo_type=REPO_TYPE))

    uploaded = 0
    for run in finished:
        if marker_path(run) in remote:
            print(f'already backed up: {run.name}')
            continue
        files = backup_files(run)
        checkpoints = best_checkpoints(files)
        latest = latest_checkpoints(files)
        print(f'{"would upload" if args.dry_run else "uploading"}: {run.name} (job {run.job_id}): '
              f'{len(files)} files, {_size(files) / 1e6:.1f} MB, best checkpoint: '
              f'{", ".join(p.rsplit("/", 1)[1] for p in checkpoints) or "none (warning)"}'
              + (f', latest: {", ".join(p.rsplit("/", 1)[1] for p in latest)}' if latest else ''))
        if args.dry_run:
            continue
        operations = [CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=path) for path, repo_path in files]
        commit = api.create_commit(args.repo, operations, repo_type=REPO_TYPE,
                                   commit_message=f'Backup {run.name} (job {run.job_id})')
        print(f'  commit: {getattr(commit, "oid", commit)}')
        uploaded += 1
    print(f'finished runs: {len(finished)}, uploaded now: {uploaded}, skipped: {len(skipped)}'
          + (' (dry run, nothing uploaded)' if args.dry_run else ''))

    if diagnostics_dir is not None:
        files = diagnostics_files(diagnostics_dir, logs_dir)
        new = [(path, repo_path) for path, repo_path in files if repo_path not in remote]
        print(f'diagnostics: {len(files)} files, {len(files) - len(new)} already backed up, '
              f'{"would upload" if args.dry_run else "uploading"} {len(new)} ({_size(new) / 1e6:.2f} MB)')
        if new and not args.dry_run:
            operations = [CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=path) for path, repo_path in new]
            commit = api.create_commit(args.repo, operations, repo_type=REPO_TYPE,
                                       commit_message=f'Backup diagnostics ({len(new)} files)')
            print(f'  commit: {getattr(commit, "oid", commit)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
