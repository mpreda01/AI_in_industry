"""File-level checks of the raw Synscapes subset and of the processed dataset."""
import os

import pytest

from source.datasets.dataset_files import check_processed, check_raw_synscapes
from source.datasets.dataset_miniscapes import DatasetMiniscapes
from source.scripts.check_dataset_files import main

N_RAW = 5
PROCESSED_SIZES = {'train': 4, 'val': 2, 'test': 2}


def make_raw(root, n=N_RAW):
    for folder, ext in (('rgb', 'png'), ('class', 'png'), ('depth', 'exr')):
        os.makedirs(os.path.join(root, 'img', folder))
        for i in range(1, n + 1):
            with open(os.path.join(root, 'img', folder, f'{i}.{ext}'), 'wb') as f:
                f.write(b'x')
    return root


@pytest.fixture()
def small_splits(monkeypatch):
    monkeypatch.setattr(DatasetMiniscapes, '__len__', lambda self: PROCESSED_SIZES[self.split])


def make_processed(root):
    for split, n in PROCESSED_SIZES.items():
        for modality, ext in (('rgb', 'jpg'), ('semseg', 'png'), ('depth', 'png')):
            os.makedirs(os.path.join(root, split, modality))
            for i in range(n):
                with open(os.path.join(root, split, modality, f'{i}.{ext}'), 'wb') as f:
                    f.write(b'x')
    for name in ('preprocess_manifest.json', 'split_assignment.json'):
        with open(os.path.join(root, name), 'w') as f:
            f.write('{}')
    return root


def test_raw_complete(tmp_path):
    counts = check_raw_synscapes(make_raw(str(tmp_path)), N_RAW)
    assert counts == {'rgb': N_RAW, 'class': N_RAW, 'depth': N_RAW}


@pytest.mark.parametrize('damage, message', [
    (lambda r: os.remove(os.path.join(r, 'img', 'depth', '3.exr')), 'missing'),
    (lambda r: open(os.path.join(r, 'img', 'rgb', '6.png'), 'wb').write(b'x'), 'unexpected'),
    (lambda r: open(os.path.join(r, 'img', 'class', '2.png'), 'wb').close(), 'empty'),
    (lambda r: os.rename(os.path.join(r, 'img', 'rgb', '1.png'), os.path.join(r, 'img', 'rgb', '1.jpg')), 'missing'),
    (lambda r: __import__('shutil').rmtree(os.path.join(r, 'img', 'class')), 'folder missing'),
])
def test_raw_problems_are_reported(tmp_path, damage, message):
    root = make_raw(str(tmp_path))
    damage(root)
    with pytest.raises(ValueError, match=message):
        check_raw_synscapes(root, N_RAW)


def test_raw_wrong_expected_count(tmp_path):
    with pytest.raises(ValueError, match='missing'):
        check_raw_synscapes(make_raw(str(tmp_path)), N_RAW + 1)


def test_processed_complete(tmp_path, small_splits):
    counts = check_processed(make_processed(str(tmp_path)))
    assert counts['train/rgb'] == 4 and counts['test/depth'] == 2 and len(counts) == 9


@pytest.mark.parametrize('damage, message', [
    (lambda r: os.remove(os.path.join(r, 'val', 'semseg', '1.png')), 'missing'),
    (lambda r: os.rename(os.path.join(r, 'train', 'rgb', '0.jpg'), os.path.join(r, 'train', 'rgb', '0.png')),
     'unexpected'),
    (lambda r: open(os.path.join(r, 'test', 'depth', '1.png'), 'wb').close(), 'empty'),
    (lambda r: os.remove(os.path.join(r, 'preprocess_manifest.json')), 'preprocess_manifest.json missing'),
    (lambda r: os.remove(os.path.join(r, 'split_assignment.json')), 'split_assignment.json missing'),
])
def test_processed_problems_are_reported(tmp_path, small_splits, damage, message):
    root = make_processed(str(tmp_path))
    damage(root)
    with pytest.raises(ValueError, match=message):
        check_processed(root)


def test_processed_counts_follow_the_loader(tmp_path, monkeypatch):
    root = make_processed(str(tmp_path))
    monkeypatch.setattr(DatasetMiniscapes, '__len__', lambda self: PROCESSED_SIZES[self.split] + 1)
    with pytest.raises(ValueError, match='missing'):
        check_processed(root)


def test_cli_exit_codes(tmp_path, capsys):
    root = make_raw(str(tmp_path))
    assert main(['raw', '--root', root, '--expected-count', str(N_RAW)]) == 0
    assert 'OK' in capsys.readouterr().out
    os.remove(os.path.join(root, 'img', 'rgb', '1.png'))
    assert main(['raw', '--root', root, '--expected-count', str(N_RAW)]) == 1
    assert 'missing' in capsys.readouterr().err


def test_cli_rejects_relative_root(tmp_path, monkeypatch):
    make_raw(str(tmp_path / 'Synscapes'))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='absolute'):
        main(['raw', '--root', 'Synscapes', '--expected-count', str(N_RAW)])
