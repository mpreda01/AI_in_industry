"""Run selection for the backup (source.utils.run_backup) and the upload script with a fake Hugging Face API."""
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from source.scripts import backup_runs_hf
from source.utils.run_backup import (backup_files, best_checkpoints, diagnostics_files, find_runs,
                                     latest_checkpoints, marker_path)


def write(path, text='x'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def make_run(runs, name):
    run = runs / name
    for rel in ('config.yaml', 'run_info.json', 'final_metrics.json', 'csv/version_0/metrics.csv',
                'csv/version_0/hparams.yaml', 'wandb/offline-run-1/run-abc.wandb',
                'wandb/offline-run-1/files/media/images/val_0.png', 'checkpoints/best-epoch49.ckpt',
                'checkpoints/last.ckpt', 'predictions/semseg/1.png', 'predictions/depth/1.png'):
        write(run / rel)
    (run / 'wandb' / 'latest-run').symlink_to(run / 'wandb' / 'offline-run-1', target_is_directory=True)
    (run / 'wandb' / 'debug.log').symlink_to(run / 'wandb' / 'offline-run-1' / 'run-abc.wandb')
    return run


def job_log(logs, job_id, run_dir, done=True, err=True):
    text = f'date: x\nrepo commit: abc\nRun directory: {run_dir}\nEpoch 49: 100%\r\n'
    write(logs / f'ai_in_industry_train_{job_id}.log', text + ('done: 2026-12-03T05:17:07+01:00\n' if done else ''))
    if err:
        write(logs / f'ai_in_industry_train_{job_id}.err', '')


@pytest.fixture()
def tree(tmp_path):
    runs, logs = tmp_path / 'runs', tmp_path / 'logs'
    runs.mkdir()
    logs.mkdir()
    return runs, logs


def test_find_runs(tree, tmp_path):
    runs, logs = tree
    job_log(logs, 1, make_run(runs, 'joint_seed42_a'))
    job_log(logs, 2, make_run(runs, 'branched_seed43_b'), done=False)       # running or failed
    make_run(runs, 'smoke_old')                                              # no job log
    job_log(logs, 3, runs / 'gone_seed42')                                   # run directory deleted
    job_log(logs, 4, tmp_path / 'elsewhere' / 'x')                           # outside runs/
    write(logs / 'ai_in_industry_train_5.log', 'Refused, uncommitted changes\n')  # job refused before training
    write(logs / 'ai_in_industry_preprocess_6.log', 'done: x\n')            # another job type: ignored
    finished, skipped = find_runs(str(runs), str(logs))
    assert [(r.name, r.job_id) for r in finished] == [('joint_seed42_a', '1')]
    assert finished[0].job_files == [str(logs / 'ai_in_industry_train_1.log'), str(logs / 'ai_in_industry_train_1.err')]
    reasons = dict(skipped)
    assert set(reasons) == {'branched_seed43_b', 'smoke_old', 'ai_in_industry_train_3.log',
                            'ai_in_industry_train_4.log', 'ai_in_industry_train_5.log'}
    assert 'job 2 not finished' in reasons['branched_seed43_b']
    assert 'no job log' in reasons['smoke_old']
    assert 'missing' in reasons['ai_in_industry_train_3.log']
    assert 'outside' in reasons['ai_in_industry_train_4.log']
    assert 'no run directory' in reasons['ai_in_industry_train_5.log']


def test_find_runs_without_err_file(tree):
    runs, logs = tree
    job_log(logs, 1, make_run(runs, 'a'), err=False)
    finished, _ = find_runs(str(runs), str(logs))
    assert finished[0].job_files == [str(logs / 'ai_in_industry_train_1.log')]


def test_find_runs_refuses_two_finished_logs_for_one_run(tree):
    runs, logs = tree
    run = make_run(runs, 'a')
    job_log(logs, 1, run)
    job_log(logs, 2, run)
    with pytest.raises(ValueError, match='two finished job logs'):
        find_runs(str(runs), str(logs))


def test_backup_files(tree):
    runs, logs = tree
    job_log(logs, 7, make_run(runs, 'joint_seed42_a'))
    (finished,), _ = find_runs(str(runs), str(logs))
    files = backup_files(finished)
    repo_paths = [r for _, r in files]
    p = 'runs/joint_seed42_a/'
    assert sorted(repo_paths) == sorted(p + rel for rel in (
        'config.yaml', 'run_info.json', 'final_metrics.json', 'csv/version_0/metrics.csv', 'csv/version_0/hparams.yaml',
        'wandb/offline-run-1/run-abc.wandb', 'wandb/offline-run-1/files/media/images/val_0.png',
        'checkpoints/best-epoch49.ckpt',
        'job/ai_in_industry_train_7.log', 'job/ai_in_industry_train_7.err'))
    for local, repo_path in files:
        assert os.path.isfile(local) and not os.path.islink(local)
    assert marker_path(finished) == p + 'job/ai_in_industry_train_7.log'


def test_backup_files_keeps_only_the_best_checkpoint(tree):
    runs, logs = tree
    run = make_run(runs, 'a')
    write(run / 'checkpoints' / 'notes.txt')           # checkpoints/: only best-*.ckpt
    write(run / 'wandb' / 'offline-run-1' / 'x.ckpt')  # .ckpt elsewhere: never
    write(run / 'best-epoch01.ckpt')                   # best-*.ckpt outside checkpoints/: never
    job_log(logs, 1, run)
    (finished,), _ = find_runs(str(runs), str(logs))
    files = backup_files(finished)
    ckpt_or_folder = [r for _, r in files if 'checkpoints' in r or r.endswith('.ckpt')]
    assert ckpt_or_folder == ['runs/a/checkpoints/best-epoch49.ckpt']
    assert best_checkpoints(files) == ['runs/a/checkpoints/best-epoch49.ckpt']


def test_backup_files_adds_the_latest_checkpoint_when_it_is_another_epoch(tree):
    runs, logs = tree
    run = make_run(runs, 'a')                           # best-epoch49.ckpt, last.ckpt
    write(run / 'checkpoints' / 'last-epoch49.ckpt')    # same epoch as the best: same weights, left out
    write(run / 'checkpoints' / 'epoch04.ckpt')         # periodic: left out
    job_log(logs, 1, run)
    (finished,), _ = find_runs(str(runs), str(logs))
    files = backup_files(finished)
    assert [r for _, r in files if r.endswith('.ckpt')] == ['runs/a/checkpoints/best-epoch49.ckpt']
    assert latest_checkpoints(files) == []

    (run / 'checkpoints' / 'best-epoch49.ckpt').rename(run / 'checkpoints' / 'best-epoch07.ckpt')
    files = backup_files(finished)
    assert sorted(r for _, r in files if r.endswith('.ckpt')) == ['runs/a/checkpoints/best-epoch07.ckpt',
                                                                 'runs/a/checkpoints/last-epoch49.ckpt']
    assert best_checkpoints(files) == ['runs/a/checkpoints/best-epoch07.ckpt']
    assert latest_checkpoints(files) == ['runs/a/checkpoints/last-epoch49.ckpt']


def test_backup_files_keeps_nested_folders_named_like_excluded_ones(tree):
    runs, logs = tree
    run = make_run(runs, 'a')
    write(run / 'wandb' / 'offline-run-1' / 'files' / 'predictions' / 'table.json')
    job_log(logs, 1, run)
    (finished,), _ = find_runs(str(runs), str(logs))
    assert 'runs/a/wandb/offline-run-1/files/predictions/table.json' in [r for _, r in backup_files(finished)]


# --- upload script with a fake API ----------------------------------------------------------------------------------

class FakeApi:
    def __init__(self, private=True, remote=()):
        self.private, self.remote, self.commits = private, list(remote), []

    def repo_info(self, repo_id, repo_type=None):
        assert repo_type == 'dataset'
        return SimpleNamespace(private=self.private)

    def list_repo_files(self, repo_id, repo_type=None):
        assert repo_type == 'dataset'
        return self.remote

    def create_commit(self, repo_id, operations, repo_type=None, commit_message=None):
        assert repo_type == 'dataset'
        self.commits.append((repo_id, [op.path_in_repo for op in operations], commit_message))
        return SimpleNamespace(oid='c0ffee')


def run_script(tree, api, *extra):
    runs, logs = tree
    return backup_runs_hf.main(['--runs-dir', str(runs), '--logs-dir', str(logs), '--repo', 'u/r', *extra], api=api)


@pytest.fixture()
def two_runs(tree, monkeypatch):
    pytest.importorskip('huggingface_hub')  # cluster/requirements_hf.txt; not in the training requirements
    runs, logs = tree
    job_log(logs, 1, make_run(runs, 'joint_seed42_a'))
    job_log(logs, 2, make_run(runs, 'branched_seed42_b'))
    job_log(logs, 3, make_run(runs, 'joint_seed43_c'), done=False)
    monkeypatch.setenv('HF_TOKEN', 'hf_test')
    return tree


def test_upload_one_commit_per_finished_run(two_runs, capsys):
    api = FakeApi()
    assert run_script(two_runs, api) == 0
    assert [(c[0], c[2]) for c in api.commits] == [('u/r', 'Backup branched_seed42_b (job 2)'),
                                                    ('u/r', 'Backup joint_seed42_a (job 1)')]
    paths = api.commits[1][1]
    assert 'runs/joint_seed42_a/job/ai_in_industry_train_1.log' in paths
    assert 'runs/joint_seed42_a/checkpoints/best-epoch49.ckpt' in paths
    assert not any('last.ckpt' in p or 'predictions' in p for p in paths)
    out = capsys.readouterr().out
    assert 'skipped: joint_seed43_c' in out and 'best checkpoint: best-epoch49.ckpt' in out


def test_upload_skips_runs_already_in_the_repo(two_runs, capsys):
    api = FakeApi(remote=['runs/joint_seed42_a/job/ai_in_industry_train_1.log'])
    assert run_script(two_runs, api) == 0
    assert [c[2] for c in api.commits] == ['Backup branched_seed42_b (job 2)']
    assert 'already backed up: joint_seed42_a' in capsys.readouterr().out


def test_dry_run_uploads_nothing(two_runs, capsys):
    api = FakeApi()
    assert run_script(two_runs, api, '--dry-run') == 0
    assert api.commits == []
    assert capsys.readouterr().out.count('would upload') == 2


def test_dry_run_warns_when_a_run_has_no_best_checkpoint(two_runs, capsys):
    (two_runs[0] / 'branched_seed42_b' / 'checkpoints' / 'best-epoch49.ckpt').unlink()
    assert run_script(two_runs, FakeApi(), '--dry-run') == 0
    assert 'best checkpoint: none (warning)' in capsys.readouterr().out


def test_upload_names_the_latest_checkpoint(two_runs, capsys):
    ckpt = two_runs[0] / 'joint_seed42_a' / 'checkpoints'
    (ckpt / 'best-epoch49.ckpt').rename(ckpt / 'best-epoch07.ckpt')
    write(ckpt / 'last-epoch49.ckpt')
    api = FakeApi()
    assert run_script(two_runs, api) == 0
    paths = [c for c in api.commits if c[2] == 'Backup joint_seed42_a (job 1)'][0][1]
    assert {'runs/joint_seed42_a/checkpoints/best-epoch07.ckpt', 'runs/joint_seed42_a/checkpoints/last-epoch49.ckpt'} \
        <= set(paths)
    assert 'best checkpoint: best-epoch07.ckpt, latest: last-epoch49.ckpt' in capsys.readouterr().out


def diagnostics_tree(tmp_path):
    diag, logs = tmp_path / 'diagnostics', tmp_path / 'logs'
    diag.mkdir()
    logs.mkdir(exist_ok=True)
    write(diag / 'run_a_epoch49_20261205-1200_job7.json', '{}')
    write(diag / 'notes.txt', 'x')
    write(logs / 'ai_in_industry_diagnose_7.log', 'date: x\ndone: y\n')
    write(logs / 'ai_in_industry_diagnose_7.err', 'warning\n')
    write(logs / 'ai_in_industry_diagnose_8.log', 'date: x\n')  # still running
    write(logs / 'ai_in_industry_train_9.log', 'done: y\n')      # training log: not a diagnosis
    return diag, logs


def test_diagnostics_files(tmp_path):
    diag, logs = diagnostics_tree(tmp_path)
    assert [r for _, r in diagnostics_files(str(diag), str(logs))] == [
        'diagnostics/run_a_epoch49_20261205-1200_job7.json',
        'diagnostics/job/ai_in_industry_diagnose_7.log', 'diagnostics/job/ai_in_industry_diagnose_7.err']
    assert diagnostics_files(str(tmp_path / 'missing'), str(logs))[0][1] == 'diagnostics/job/ai_in_industry_diagnose_7.log'


def test_upload_diagnostics_once(two_runs, tmp_path, capsys):
    runs, logs = two_runs
    diag, _ = diagnostics_tree(tmp_path)
    write(logs / 'ai_in_industry_diagnose_7.log', 'date: x\ndone: y\n')
    write(logs / 'ai_in_industry_diagnose_7.err', 'warning\n')
    api = FakeApi(remote=['diagnostics/job/ai_in_industry_diagnose_7.err'])
    assert run_script(two_runs, api, '--diagnostics-dir', str(diag)) == 0
    commit = [c for c in api.commits if c[2].startswith('Backup diagnostics')]
    assert len(commit) == 1 and commit[0][2] == 'Backup diagnostics (2 files)'
    assert sorted(commit[0][1]) == ['diagnostics/job/ai_in_industry_diagnose_7.log',
                                    'diagnostics/run_a_epoch49_20261205-1200_job7.json']
    assert 'diagnostics: 3 files, 1 already backed up, uploading 2' in capsys.readouterr().out


def test_diagnostics_dry_run_and_default(two_runs, tmp_path, capsys):
    diag, _ = diagnostics_tree(tmp_path)
    api = FakeApi()
    assert run_script(two_runs, api, '--dry-run', '--diagnostics-dir', str(diag)) == 0
    assert api.commits == [] and 'would upload' in capsys.readouterr().out
    api = FakeApi()
    assert run_script(two_runs, api) == 0  # without --diagnostics-dir: runs only
    assert not any(c[2].startswith('Backup diagnostics') for c in api.commits)


def test_refuses_relative_diagnostics_dir(two_runs):
    with pytest.raises(ValueError):
        run_script(two_runs, FakeApi(), '--diagnostics-dir', 'diagnostics')


def test_refuses_public_repo(two_runs, capsys):
    api = FakeApi(private=False)
    assert run_script(two_runs, api) == 1
    assert api.commits == [] and 'not private' in capsys.readouterr().err


def test_refuses_without_token(two_runs, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('HF_TOKEN')
    import huggingface_hub.constants
    monkeypatch.setattr(huggingface_hub.constants, 'HF_TOKEN_PATH', str(tmp_path / 'no_token'))
    api = FakeApi()
    assert run_script(two_runs, api) == 1
    assert api.commits == [] and 'no Hugging Face token' in capsys.readouterr().err


def test_refuses_relative_paths(tree):
    with pytest.raises(ValueError):
        backup_runs_hf.main(['--runs-dir', 'runs', '--logs-dir', str(tree[1]), '--repo', 'u/r'], api=FakeApi())


def test_script_imports_without_training_dependencies():
    # the backup virtualenv has only cluster/requirements_hf.txt
    blocked = "import sys; [sys.modules.__setitem__(m, None) for m in ('numpy', 'torch', 'cv2', 'pytorch_lightning')]; "
    part1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run([sys.executable, '-c', blocked + 'import source.scripts.backup_runs_hf'], cwd=part1,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
