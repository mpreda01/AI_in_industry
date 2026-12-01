"""The Synscapes preprocessing script runs from any directory and takes labels.py as an explicit path."""
import os
import subprocess
import sys

from source.datasets.preprocess_synscapes import build_lut, load_labels_module

PART1_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(PART1_DIR, 'source', 'datasets', 'preprocess_synscapes.py')
LABELS_PY = os.path.join(PART1_DIR, 'labels.py')


def run_script(args, cwd):
    # -I: ignore PYTHONPATH and do not add the current directory, so only the script's own sys.path setup counts
    return subprocess.run([sys.executable, '-I', SCRIPT, *args], cwd=cwd, capture_output=True, text=True, timeout=120)


def test_script_runs_from_any_directory(tmp_path):
    result = run_script(['--help'], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert '--labels-py' in result.stdout


def test_labels_path_is_required(tmp_path):
    result = run_script(['--synscapes-root', str(tmp_path), '--output-root', str(tmp_path / 'out'),
                         '--rgb-source', 'rgb', '--split-seed', '42'], cwd=tmp_path)
    assert result.returncode == 2 and '--labels-py' in result.stderr
    assert not (tmp_path / 'out').exists()


def test_label_lut_from_part1_labels():
    lut = build_lut(load_labels_module(LABELS_PY))
    assert lut[7] == 0      # road
    assert lut[23] == 10    # sky
    assert lut[0] == 255    # unlabeled -> ignore
    assert lut[200] == 255  # id not in labels.py -> ignore
