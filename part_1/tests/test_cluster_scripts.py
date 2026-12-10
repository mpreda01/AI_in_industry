"""Cluster scripts in part_1/cluster/, run on a copy of the repo where the literal scratch prefix points to a
temporary folder. HOME is an empty folder: nothing may be written there."""
import functools
import http.server
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time

import pytest
import yaml

PART1_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLUSTER_DIR = os.path.join(PART1_DIR, 'cluster')
SCRATCH = '/scratch.hpc/marco.zocco2'
PROTECTED = ('data', 'logs', 'runs', 'torch', 'venv')  # folders of another project directly under SCRATCH
N_FILES = 5
ARCHIVE_MTIME = 1514764800  # 2018-01-01: the archive's file times are old


SYSTEM_PATH = '/usr/bin:/bin'  # as on the cluster; tools installed elsewhere do not leak into the tests


def bash_env(home):
    return {'PATH': SYSTEM_PATH, 'HOME': str(home), 'LANG': 'C.UTF-8'}


def source_env(env_sh, home, command):
    return subprocess.run(['bash', '-c', f'source "{env_sh}" && {command}'], env=bash_env(home),
                          capture_output=True, text=True)


@pytest.fixture()
def fake(tmp_path):
    """Fake scratch: repo copy (git, clean) under <tmp>/scratch/AI_in_industry, scripts pointing to <tmp>/scratch."""
    scratch = tmp_path / 'scratch'
    repo = scratch / 'AI_in_industry'
    shutil.copytree(PART1_DIR, repo / 'part_1', ignore=shutil.ignore_patterns(
        '__pycache__', '.pytest_cache', 'doc', 'results'))
    for name in os.listdir(repo / 'part_1' / 'cluster'):
        path = repo / 'part_1' / 'cluster' / name
        path.write_text(path.read_text().replace(SCRATCH, str(scratch)))
    (scratch / 'industry' / 'logs').mkdir(parents=True)
    home = tmp_path / 'home'
    home.mkdir()
    git = ['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    subprocess.run(git + ['add', '-A'], check=True)
    subprocess.run(git + ['commit', '-q', '-m', 'test'], check=True)

    class Fake:
        pass
    f = Fake()
    f.scratch, f.repo, f.home, f.git = scratch, repo, home, git
    f.cluster = repo / 'part_1' / 'cluster'
    f.work = scratch / 'industry'
    f.chunks = f.work / 'synscapes' / 'chunks'
    f.raw = f.work / 'synscapes' / 'raw'
    f.processed = f.work / 'synscapes' / 'processed'

    def edit(name, old, new):
        path = f.cluster / name
        text = path.read_text()
        assert old in text, (name, old)
        path.write_text(text.replace(old, new))
        subprocess.run(git + ['commit', '-q', '-am', f'test edit {name}'], check=True)
    f.edit = edit

    def run(name, extra_env=None, args=()):
        env = bash_env(home)
        env.update(extra_env or {})
        return subprocess.run(['bash', str(f.cluster / name), *args], env=env, capture_output=True, text=True,
                              cwd=str(tmp_path), timeout=600)
    f.run = run
    yield f
    assert os.listdir(home) == [], f'files written in HOME: {os.listdir(home)}'


def venv_wrapper(fake):
    """AII_VENV/bin/python running the interpreter of the tests (it has the package dependencies)."""
    bin_dir = fake.work / 'venv' / 'bin'
    bin_dir.mkdir(parents=True)
    wrapper = bin_dir / 'python'
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)


def make_chunks(folder, n_chunks=41):
    """A small .tar.gz with the Synscapes layout (all img/ folders and meta/), split into n_chunks parts."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for sub, ext in (('img/depth', 'exr'), ('img/rgb', 'png'), ('img/rgb-2k', 'png'), ('img/class', 'png'),
                         ('img/instance', 'png'), ('meta', 'json')):
            for i in range(1, N_FILES + 1):
                data = os.urandom(3000)
                info = tarfile.TarInfo(f'Synscapes/{sub}/{i}.{ext}')
                info.size, info.mtime = len(data), ARCHIVE_MTIME
                tar.addfile(info, io.BytesIO(data))
        for name in ('img/rgb/._1.png', 'img/class/._2.png'):  # macOS metadata entries, as in the real archive
            info = tarfile.TarInfo(f'Synscapes/{name}')
            info.size, info.mtime = 4, ARCHIVE_MTIME
            tar.addfile(info, io.BytesIO(b'meta'))
    blob = buf.getvalue()
    size = -(-len(blob) // n_chunks)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n_chunks):
        (folder / f'synscapes.tar.gz.{i:02d}').write_bytes(blob[i * size:(i + 1) * size])
    return blob


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Static files with 'Range: bytes=N-' support (needed by curl -C -); records the ranges asked."""
    ranges = []

    def log_message(self, *args):
        pass

    def send_head(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return None
        size, start = os.path.getsize(path), 0
        match = re.match(r'bytes=(\d+)-$', self.headers.get('Range', ''))
        if match:
            RangeHandler.ranges.append((os.path.basename(path), match.group(0)))
            start = int(match.group(1))
            if start >= size:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.end_headers()
                return None
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{size - 1}/{size}')
        else:
            self.send_response(200)
        self.send_header('Content-Length', str(size - start))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        f = open(path, 'rb')
        f.seek(start)
        return f


@pytest.fixture()
def server(tmp_path):
    root = tmp_path / 'www'
    RangeHandler.ranges = []
    make_chunks(root / 'synscapes')
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(RangeHandler, directory=str(root)))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield root / 'synscapes', f'http://127.0.0.1:{httpd.server_address[1]}/synscapes'
    httpd.shutdown()


# --- env.sh -------------------------------------------------------------------------------------------------------

def test_env_paths_avoid_home_and_the_other_project(tmp_path):
    names = ('AII_REPO AII_PART1 AII_WORK AII_VENV AII_LOGS AII_RUNS AII_DIAGNOSTICS AII_SYNSCAPES AII_CHUNKS AII_RAW AII_PROCESSED '
             'AII_CACHE XDG_CACHE_HOME HF_HOME TORCH_HOME PIP_CACHE_DIR WANDB_CACHE_DIR WANDB_CONFIG_DIR '
             'WANDB_DATA_DIR MPLCONFIGDIR IMAGEIO_USERDIR AII_VENV_HF HF_TOKEN_PATH').split()
    out = source_env(os.path.join(CLUSTER_DIR, 'env.sh'), tmp_path, ' && '.join(f'echo "${n}"' for n in names))
    values = dict(zip(names, out.stdout.split()))
    assert len(values) == len(names) and all(os.path.isabs(v) for v in values.values())
    for name, value in values.items():
        assert value.startswith(SCRATCH + '/'), (name, value)
        assert not any(value == f'{SCRATCH}/{p}' or value.startswith(f'{SCRATCH}/{p}/') for p in PROTECTED), name
    for name in ('XDG_CACHE_HOME', 'HF_HOME', 'TORCH_HOME', 'PIP_CACHE_DIR'):
        assert values[name].startswith(f'{SCRATCH}/.cache'), name
    for name in ('WANDB_CACHE_DIR', 'WANDB_CONFIG_DIR', 'WANDB_DATA_DIR', 'MPLCONFIGDIR', 'IMAGEIO_USERDIR',
                 'HF_TOKEN_PATH'):
        assert values[name].startswith(f'{SCRATCH}/industry/tool_dirs/'), name


def test_configs_point_to_the_env_folders(tmp_path):
    out = source_env(os.path.join(CLUSTER_DIR, 'env.sh'), tmp_path, 'echo "$AII_PROCESSED $AII_RUNS"')
    processed, runs = out.stdout.split()
    for name in ['config.yaml'] + [f'configs/{n}' for n in os.listdir(os.path.join(PART1_DIR, 'configs'))]:
        with open(os.path.join(PART1_DIR, name)) as f:
            paths = yaml.safe_load(f)['paths']
        assert paths == {'dataset_root': processed, 'output_dir': runs}, name


def test_path_guard(fake):
    s = fake.scratch
    (fake.work / 'link_out').symlink_to(s / 'data', target_is_directory=True)
    env_sh = fake.cluster / 'env.sh'
    for allowed in (f'{s}/industry/venv', f'{s}/industry', f'{s}/AI_in_industry/x', f'{s}/.cache/pip'):
        assert source_env(env_sh, fake.home, f'aii_require_allowed_path "{allowed}"').returncode == 0, allowed
    for refused in (f'{s}/runs', f'{s}/venv', f'{s}/data/x', f'{s}/torch', f'{s}/logs', f'{s}/industry/../runs',
                    f'{s}/industry_other', f'{s}/industry/link_out/x', 'industry/venv', f'{fake.home}/.cache'):
        result = source_env(env_sh, fake.home, f'aii_require_allowed_path "{refused}"')
        assert result.returncode == 1 and 'Refused' in result.stderr, refused


def test_empty_or_missing_guard(fake):
    env_sh = fake.cluster / 'env.sh'
    target = fake.work / 'x'
    assert source_env(env_sh, fake.home, f'aii_require_empty_or_missing "{target}"').returncode == 0
    target.mkdir()
    assert source_env(env_sh, fake.home, f'aii_require_empty_or_missing "{target}"').returncode == 0
    (target / 'f').write_text('x')
    assert source_env(env_sh, fake.home, f'aii_require_empty_or_missing "{target}"').returncode == 1


def test_scripts_parse():
    for name in os.listdir(CLUSTER_DIR):
        assert subprocess.run(['bash', '-n', os.path.join(CLUSTER_DIR, name)]).returncode == 0, name


# --- setup_venv.sh ------------------------------------------------------------------------------------------------

def test_setup_venv(fake):
    (fake.repo / 'part_1' / 'requirements.txt').write_text('')  # no download in the test
    subprocess.run(fake.git + ['commit', '-q', '-am', 'empty requirements'], check=True)
    result = fake.run('setup_venv.sh')
    assert result.returncode == 0, result.stdout + result.stderr
    assert (fake.work / 'venv' / 'bin' / 'python').exists()
    logs = os.listdir(fake.work / 'logs')
    assert any(n.startswith('ai_in_industry_setup_venv_') for n in logs)
    assert any(n.startswith('ai_in_industry_venv_freeze_') for n in logs)
    assert 'repo commit:' in result.stdout
    again = fake.run('setup_venv.sh')
    assert again.returncode == 1 and 'already exists' in again.stderr


# --- download_synscapes.sh ----------------------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which('curl', path=SYSTEM_PATH) is None, reason='curl not installed')
def test_download_resume_and_size_checks(fake, server):
    source, url = server
    fake.edit('download_synscapes.sh', 'BASE_URL=https://synscapes.on.liu.se/synscapes', f'BASE_URL={url}')
    result = fake.run('download_synscapes.sh')
    assert result.returncode == 0, result.stdout + result.stderr
    for i in range(41):
        name = f'synscapes.tar.gz.{i:02d}'
        assert (fake.chunks / name).read_bytes() == (source / name).read_bytes()
    sizes = dict(line.split() for line in (fake.chunks / 'chunk_sizes.txt').read_text().splitlines())
    assert len(sizes) == 41 and all(int(v) == (source / k).stat().st_size for k, v in sizes.items())

    again = fake.run('download_synscapes.sh')
    assert again.returncode == 0 and 'downloading' not in again.stdout

    partial = fake.chunks / 'synscapes.tar.gz.05'
    partial.write_bytes(partial.read_bytes()[:400])
    resumed = fake.run('download_synscapes.sh')
    assert resumed.returncode == 0 and 'downloading synscapes.tar.gz.05 (have 400 of' in resumed.stdout
    assert partial.read_bytes() == (source / 'synscapes.tar.gz.05').read_bytes()
    assert ('synscapes.tar.gz.05', 'bytes=400-') in RangeHandler.ranges  # resumed, not downloaded again

    too_big = fake.chunks / 'synscapes.tar.gz.07'
    too_big.write_bytes(too_big.read_bytes() + b'extra')
    refused = fake.run('download_synscapes.sh')
    assert refused.returncode == 1 and 'larger than on the server' in refused.stdout + refused.stderr
    assert too_big.exists()  # never deleted by the script


# --- extract_synscapes.sh -----------------------------------------------------------------------------------------

def put_chunks(fake):
    make_chunks(fake.chunks)
    lines = [f'{p.name} {p.stat().st_size}' for p in sorted(fake.chunks.glob('synscapes.tar.gz.*'))]
    (fake.chunks / 'chunk_sizes.txt').write_text('\n'.join(lines) + '\n')


def test_extract_selected_folders_with_fresh_times(fake):
    venv_wrapper(fake)
    put_chunks(fake)
    fake.edit('extract_synscapes.sh', 'EXPECTED_COUNT=25000', f'EXPECTED_COUNT={N_FILES}')
    start = time.time()
    result = fake.run('extract_synscapes.sh')
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'OK' in result.stdout
    root = fake.raw / 'Synscapes'
    assert sorted(os.listdir(root)) == ['img'] and sorted(os.listdir(root / 'img')) == ['class', 'depth', 'rgb']
    times = [os.stat(root / 'img' / d / f).st_mtime for d in ('rgb', 'class', 'depth')
             for f in os.listdir(root / 'img' / d)]
    assert len(times) == 3 * N_FILES and min(times) >= start - 5  # not the 2018 archive times
    assert not list(root.rglob('._*'))  # macOS metadata entries excluded

    again = fake.run('extract_synscapes.sh')
    assert again.returncode == 1 and 'not empty' in again.stderr


def test_extract_refuses_incomplete_chunks(fake):
    venv_wrapper(fake)
    put_chunks(fake)
    chunk = fake.chunks / 'synscapes.tar.gz.40'
    chunk.write_bytes(chunk.read_bytes()[:-1])
    result = fake.run('extract_synscapes.sh')
    assert result.returncode == 1 and 'synscapes.tar.gz.40: size' in result.stderr
    assert not fake.raw.exists()


def test_extract_reports_a_missing_folder(fake):
    venv_wrapper(fake)
    put_chunks(fake)
    fake.edit('extract_synscapes.sh', 'EXPECTED_COUNT=25000', f'EXPECTED_COUNT={N_FILES + 1}')
    result = fake.run('extract_synscapes.sh')
    assert result.returncode == 1 and 'missing' in result.stdout + result.stderr


# --- preprocess_synscapes.sbatch ----------------------------------------------------------------------------------

def stub_venv(fake):
    """AII_VENV/bin/python that records its arguments; it creates --output-root like the real script."""
    bin_dir = fake.work / 'venv' / 'bin'
    bin_dir.mkdir(parents=True)
    calls = fake.work / 'calls.jsonl'
    stub = bin_dir / 'python'
    stub.write_text(
        f'#!{sys.executable}\n'
        'import json, os, sys\n'
        'args = sys.argv[1:]\n'
        f'open({str(calls)!r}, "a").write(json.dumps(args) + "\\n")\n'
        'if "--output-root" in args:\n'
        '    os.makedirs(args[args.index("--output-root") + 1], exist_ok=True)\n')
    stub.chmod(0o755)
    return calls


def test_preprocess_job_command(fake):
    calls = stub_venv(fake)
    result = fake.run('preprocess_synscapes.sbatch', {'SLURM_CPUS_PER_TASK': '4', 'SLURM_JOB_ID': '1'})
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = [json.loads(line) for line in calls.read_text().splitlines() if line.strip() != '["--version"]']
    raw, processed, part1 = str(fake.raw / 'Synscapes'), str(fake.processed), str(fake.repo / 'part_1')
    assert recorded[0] == ['-m', 'source.scripts.check_dataset_files', 'raw', '--root', raw, '--expected-count', '25000']
    assert recorded[1] == [f'{part1}/source/datasets/preprocess_synscapes.py', '--synscapes-root', raw,
                           '--output-root', processed, '--labels-py', f'{part1}/labels.py', '--rgb-source', 'rgb',
                           '--split-seed', '42', '--jpg-quality', '95', '--workers', '4']
    assert recorded[2] == ['-m', 'source.scripts.check_dataset_files', 'processed', '--root', processed]
    assert 'repo commit:' in result.stdout


def test_preprocess_job_refuses_uncommitted_changes(fake):
    stub_venv(fake)
    (fake.repo / 'part_1' / 'labels.py').write_text('# changed\n')
    result = fake.run('preprocess_synscapes.sbatch', {'SLURM_CPUS_PER_TASK': '4'})
    assert result.returncode == 1 and 'uncommitted changes' in result.stderr


def test_preprocess_job_refuses_existing_output(fake):
    stub_venv(fake)
    fake.processed.mkdir(parents=True)
    (fake.processed / 'old.txt').write_text('x')
    result = fake.run('preprocess_synscapes.sbatch', {'SLURM_CPUS_PER_TASK': '4'})
    assert result.returncode == 1 and 'not empty' in result.stderr


# --- train.sbatch -------------------------------------------------------------------------------------------------

def test_train_job_command(fake):
    calls = stub_venv(fake)
    config = str(fake.repo / 'part_1' / 'configs' / 'joint.yaml')
    result = fake.run('train.sbatch', {'SLURM_CPUS_PER_TASK': '4', 'SLURM_JOB_ID': '7'},
                      [config, '42', 'optimization.num_epochs=1', 'experiment.name=smoke_joint'])
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = [json.loads(line) for line in calls.read_text().splitlines() if line.strip() != '["--version"]']
    assert recorded == [['-u', '-m', 'source.scripts.train', '--config', config, 'experiment.seed=42',
                         'optimization.num_epochs=1', 'experiment.name=smoke_joint']]
    assert 'repo commit:' in result.stdout and 'seed: 42' in result.stdout
    for folder in ('runs', 'tool_dirs/wandb_cache', 'tool_dirs/wandb_config', 'tool_dirs/wandb_data',
                   'tool_dirs/matplotlib'):
        assert (fake.work / folder).is_dir(), folder


@pytest.mark.parametrize('args, message', [
    ([], 'Usage'),
    (['{part1}/configs/joint.yaml'], 'Usage'),
    (['{part1}/config.yaml', '42'], 'must be a file in'),
    (['{tmp}/joint.yaml', '42'], 'must be a file in'),
    (['part_1/configs/joint.yaml', '42'], 'must be a file in'),
    (['{part1}/configs/missing.yaml', '42'], 'not found'),
    (['{part1}/configs/joint.yaml', 'x1'], 'non-negative integer'),
    (['{part1}/configs/joint.yaml', '-1'], 'non-negative integer'),
    (['{part1}/configs/joint.yaml', '42', 'paths.output_dir=/tmp/x'], 'paths come from the config'),
    (['{part1}/configs/joint.yaml', '42', 'output_dir=/tmp/x'], 'paths come from the config'),
    (['{part1}/configs/joint.yaml', '42', 'dataset_root=/tmp/x'], 'paths come from the config'),
    (['{part1}/configs/joint.yaml', '42', 'experiment.seed=1'], 'paths come from the config'),
    (['{part1}/configs/joint.yaml', '42', 'seed=1'], 'paths come from the config'),
])
def test_train_job_refusals(fake, tmp_path, args, message):
    calls = stub_venv(fake)
    (tmp_path / 'joint.yaml').write_text('x')
    args = [a.format(part1=fake.repo / 'part_1', tmp=tmp_path) for a in args]
    result = fake.run('train.sbatch', {'SLURM_CPUS_PER_TASK': '4'}, args)
    assert result.returncode in (1, 2) and message in result.stderr, result.stdout + result.stderr
    assert not calls.exists() or 'source.scripts.train' not in calls.read_text()


def test_train_job_refuses_uncommitted_changes(fake):
    calls = stub_venv(fake)
    (fake.repo / 'part_1' / 'configs' / 'joint.yaml').write_text('# changed\n')
    result = fake.run('train.sbatch', {'SLURM_CPUS_PER_TASK': '4'},
                      [str(fake.repo / 'part_1' / 'configs' / 'joint.yaml'), '42'])
    assert result.returncode == 1 and 'uncommitted changes' in result.stderr
    assert not calls.exists() or 'source.scripts.train' not in calls.read_text()


# --- diagnose_resolution.sbatch -----------------------------------------------------------------------------------

def put_run(fake, name='adaptive_depth_seed42_20261203-231834', checkpoint='best-epoch10.ckpt'):
    run_dir = fake.work / 'runs' / name
    (run_dir / 'checkpoints').mkdir(parents=True)
    for file in (checkpoint, 'last.ckpt', 'last-epoch49.ckpt', 'epoch04.ckpt'):
        (run_dir / 'checkpoints' / file).write_bytes(b'x')
    return run_dir


def test_diagnose_job_command(fake):
    calls = stub_venv(fake)
    run_dir = put_run(fake)
    checkpoint = str(run_dir / 'checkpoints' / 'best-epoch10.ckpt')
    result = fake.run('diagnose_resolution.sbatch', {'SLURM_CPUS_PER_TASK': '4', 'SLURM_JOB_ID': '9'},
                      [str(run_dir) + '/', checkpoint, '--modes', 'full', 'tiled'])
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = [json.loads(line) for line in calls.read_text().splitlines() if line.strip() != '["--version"]']
    assert len(recorded) == 1
    args = recorded[0]
    out = args[args.index('--out') + 1]
    assert args[:6] == ['-u', '-m', 'source.scripts.diagnose_resolution', '--run-dir', str(run_dir), '--checkpoint']
    assert args[6] == checkpoint and args[-3:] == ['--modes', 'full', 'tiled']
    assert re.fullmatch(re.escape(str(fake.work / 'diagnostics' / run_dir.name)) + r'_best-epoch10_\d{8}-\d{6}_job9\.json',
                        out), out
    assert (fake.work / 'diagnostics').is_dir()
    assert 'repo commit:' in result.stdout and 'output: ' + out in result.stdout
    assert sorted(os.listdir(run_dir)) == ['checkpoints']  # the run directory is only read


@pytest.mark.parametrize('args, message', [
    ([], 'Usage'),
    (['{run}'], 'Usage'),
    (['{work}/other/{name}', '{run}/checkpoints/best-epoch10.ckpt'], 'directly in'),
    (['{work}/runs', '{run}/checkpoints/best-epoch10.ckpt'], 'directly in'),
    (['{run}/checkpoints', '{run}/checkpoints/best-epoch10.ckpt'], 'directly in'),
    (['runs/{name}', '{run}/checkpoints/best-epoch10.ckpt'], 'directly in'),
    (['{work}/runs/missing', '{work}/runs/missing/checkpoints/best-epoch10.ckpt'], 'run directory not found'),
    (['{run}', '{run}/checkpoints/last.ckpt'], 'best-epochNN.ckpt, last-epochNN.ckpt or epochNN.ckpt'),
    (['{run}', '{run}/checkpoints/other.ckpt'], 'best-epochNN.ckpt, last-epochNN.ckpt or epochNN.ckpt'),
    (['{run}', '{run}/checkpoints/epoch.ckpt'], 'best-epochNN.ckpt, last-epochNN.ckpt or epochNN.ckpt'),
    (['{run}', '{work}/best-epoch10.ckpt'], 'best-epochNN.ckpt'),
    (['{run}', '{run}/checkpoints/best-epoch11.ckpt'], 'checkpoint not found'),
    (['{run}', '{run}/checkpoints/best-epoch10.ckpt', '--out', '/tmp/x.json'], 'set by the job'),
    (['{run}', '{run}/checkpoints/best-epoch10.ckpt', '--out=/tmp/x.json'], 'set by the job'),
    (['{run}', '{run}/checkpoints/best-epoch10.ckpt', '--run-dir', '/tmp'], 'set by the job'),
    (['{run}', '{run}/checkpoints/best-epoch10.ckpt', '--limit-batches', '2'], 'set by the job'),
])
def test_diagnose_job_refusals(fake, args, message):
    calls = stub_venv(fake)
    run_dir = put_run(fake)
    (fake.work / 'best-epoch10.ckpt').write_bytes(b'x')
    args = [a.format(run=run_dir, work=fake.work, name=run_dir.name) for a in args]
    result = fake.run('diagnose_resolution.sbatch', {'SLURM_CPUS_PER_TASK': '4'}, args)
    assert result.returncode in (1, 2) and message in result.stderr, result.stdout + result.stderr
    assert not calls.exists() or 'diagnose_resolution' not in calls.read_text()
    assert not (fake.work / 'diagnostics').exists()


@pytest.mark.parametrize('split_args, tag', [(['--split', 'test'], '_test'), (['--split=test'], '_test'),
                                             (['--split', 'val'], ''), (['--modes', 'full'], '')])
def test_diagnose_job_tags_test_outputs(fake, split_args, tag):
    calls = stub_venv(fake)
    run_dir = put_run(fake)
    checkpoint = str(run_dir / 'checkpoints' / 'last-epoch49.ckpt')
    result = fake.run('diagnose_resolution.sbatch', {'SLURM_CPUS_PER_TASK': '4', 'SLURM_JOB_ID': '7'},
                      [str(run_dir), checkpoint, *split_args])
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = [json.loads(line) for line in calls.read_text().splitlines() if line.strip() != '["--version"]']
    args = recorded[0]
    out = args[args.index('--out') + 1]
    assert args[-len(split_args):] == split_args
    assert re.fullmatch(re.escape(str(fake.work / 'diagnostics' / run_dir.name)) + '_last-epoch49' + tag
                        + r'_\d{8}-\d{6}_job7\.json', out), out


@pytest.mark.parametrize('name', ['last-epoch49.ckpt', 'epoch04.ckpt'])
def test_diagnose_job_accepts_latest_and_periodic_checkpoints(fake, name):
    calls = stub_venv(fake)
    run_dir = put_run(fake)
    checkpoint = str(run_dir / 'checkpoints' / name)
    result = fake.run('diagnose_resolution.sbatch', {'SLURM_CPUS_PER_TASK': '4'}, [str(run_dir), checkpoint])
    assert result.returncode == 0, result.stdout + result.stderr
    args = [json.loads(line) for line in calls.read_text().splitlines() if line.strip() != '["--version"]'][0]
    assert args[args.index('--checkpoint') + 1] == checkpoint
    stem = name[:-len('.ckpt')]
    assert re.fullmatch(rf'.*_{stem}_\d{{8}}-\d{{6}}_jobnone\.json', args[args.index('--out') + 1])


def test_diagnose_job_refuses_uncommitted_changes(fake):
    calls = stub_venv(fake)
    run_dir = put_run(fake)
    (fake.repo / 'part_1' / 'configs' / 'joint.yaml').write_text('# changed\n')
    result = fake.run('diagnose_resolution.sbatch', {'SLURM_CPUS_PER_TASK': '4'},
                      [str(run_dir), str(run_dir / 'checkpoints' / 'best-epoch10.ckpt')])
    assert result.returncode == 1 and 'uncommitted changes' in result.stderr
    assert not calls.exists() or 'diagnose_resolution' not in calls.read_text()


# --- setup_venv_hf.sh and backup_runs_hf.sh -----------------------------------------------------------------------

def test_env_backup_settings(tmp_path):
    out = source_env(os.path.join(CLUSTER_DIR, 'env.sh'), tmp_path,
                     'echo "$AII_VENV_HF $HF_TOKEN_PATH $AII_HF_REPO $HF_HUB_DISABLE_TELEMETRY $AII_VENV"')
    venv_hf, token, repo, telemetry, venv = out.stdout.split()
    assert venv_hf == f'{SCRATCH}/industry/venv_hf' and venv_hf != venv
    assert token == f'{SCRATCH}/industry/tool_dirs/hf_token'  # not in the shared cache under HF_HOME
    assert re.fullmatch(r'[\w.-]+/[\w.-]+', repo) and telemetry == '1'


def test_setup_venv_hf(fake):
    (fake.cluster / 'requirements_hf.txt').write_text('')  # no download in the test
    subprocess.run(fake.git + ['commit', '-q', '-am', 'empty requirements'], check=True)
    result = fake.run('setup_venv_hf.sh')
    assert result.returncode == 0, result.stdout + result.stderr
    assert (fake.work / 'venv_hf' / 'bin' / 'python').exists() and not (fake.work / 'venv').exists()
    logs = os.listdir(fake.work / 'logs')
    assert any(n.startswith('ai_in_industry_setup_venv_hf_') for n in logs)
    assert any(n.startswith('ai_in_industry_venv_hf_freeze_') for n in logs)
    again = fake.run('setup_venv_hf.sh')
    assert again.returncode == 1 and 'already exists' in again.stderr
    assert not any(fake.home.iterdir())


def stub_venv_hf(fake):
    """AII_VENV_HF/bin/python that records its arguments."""
    bin_dir = fake.work / 'venv_hf' / 'bin'
    bin_dir.mkdir(parents=True)
    calls = fake.work / 'calls_hf.jsonl'
    stub = bin_dir / 'python'
    stub.write_text(f'#!{sys.executable}\nimport json, sys\n'
                    f'open({str(calls)!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")\n')
    stub.chmod(0o755)
    return calls


def put_token(fake, mode=0o600):
    token = fake.work / 'tool_dirs' / 'hf_token'
    token.parent.mkdir(parents=True, exist_ok=True)
    token.write_text('hf_test')
    token.chmod(mode)


@pytest.mark.parametrize('args', [[], ['--dry-run']])
def test_backup_command(fake, args):
    calls = stub_venv_hf(fake)
    put_token(fake)
    result = fake.run('backup_runs_hf.sh', args=args)
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    w = str(fake.work)
    repo = source_env(fake.cluster / 'env.sh', fake.home, 'echo "$AII_HF_REPO"').stdout.strip()
    assert recorded == [['-m', 'source.scripts.backup_runs_hf', '--runs-dir', f'{w}/runs', '--logs-dir', f'{w}/logs',
                         '--diagnostics-dir', f'{w}/diagnostics', '--repo', repo, *args]]
    assert any(n.startswith('ai_in_industry_backup_') for n in os.listdir(fake.work / 'logs'))
    assert 'repo commit:' in result.stdout and 'hf_test' not in result.stdout + result.stderr


@pytest.mark.parametrize('setup, args, message', [
    ('ok', ['--force'], 'Usage'),
    ('ok', ['--dry-run', 'x'], 'Usage'),
    ('no_venv', [], 'no backup virtualenv'),
    ('no_token', [], 'no token file'),
    ('open_token', [], 'mode 600'),
])
def test_backup_refusals(fake, setup, args, message):
    calls = stub_venv_hf(fake) if setup != 'no_venv' else fake.work / 'calls_hf.jsonl'
    if setup != 'no_token':
        put_token(fake, 0o644 if setup == 'open_token' else 0o600)
    result = fake.run('backup_runs_hf.sh', args=args)
    assert result.returncode in (1, 2) and message in result.stderr, result.stdout + result.stderr
    assert not calls.exists()
