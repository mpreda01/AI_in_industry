"""File-level checks of the raw Synscapes subset and of the processed dataset: file names, counts, empty files.

Content (image sizes, label values, depth decoding) is checked by ``source/scripts/verify_dataset.py``.
"""
import os

from source.datasets.dataset_miniscapes import DatasetMiniscapes
from source.datasets.definitions import MOD_RGB, MOD_SEMSEG, MOD_DEPTH, SPLIT_TRAIN, SPLIT_VALID, SPLIT_TEST

# Raw Synscapes folders read by the preprocessing (under <synscapes_root>/img/), files named 1..N.
RAW_FOLDERS = {'rgb': '.png', 'class': '.png', 'depth': '.exr'}
PROCESSED_SPLITS = (SPLIT_TRAIN, SPLIT_VALID, SPLIT_TEST)
PROCESSED_MODALITIES = (MOD_RGB, MOD_SEMSEG, MOD_DEPTH)


def folder_problems(folder, expected_names):
    """List of problems of one folder against the exact set of expected file names (empty list = OK)."""
    if not os.path.isdir(folder):
        return [f'{folder}: folder missing']
    present, empty = set(), []
    with os.scandir(folder) as entries:
        for entry in entries:
            present.add(entry.name)
            if entry.is_file() and entry.stat().st_size == 0:
                empty.append(entry.name)
    problems = []
    missing, extra = expected_names - present, present - expected_names
    if missing:
        problems.append(f'{folder}: {len(missing)} missing files, e.g. {sorted(missing)[:3]}')
    if extra:
        problems.append(f'{folder}: {len(extra)} unexpected entries, e.g. {sorted(extra)[:3]}')
    if empty:
        problems.append(f'{folder}: {len(empty)} empty files, e.g. {sorted(empty)[:3]}')
    return problems


def check_raw_synscapes(synscapes_root, expected_count):
    """Check <synscapes_root>/img/{rgb,class,depth} hold exactly files 1..expected_count. Returns {folder: count}."""
    problems, counts = [], {}
    for name, ext in RAW_FOLDERS.items():
        folder = os.path.join(synscapes_root, 'img', name)
        expected = {f'{i}{ext}' for i in range(1, expected_count + 1)}
        problems += folder_problems(folder, expected)
        counts[name] = len(os.listdir(folder)) if os.path.isdir(folder) else 0
    if problems:
        raise ValueError('Raw Synscapes check failed:\n' + '\n'.join(problems))
    return counts


def check_processed(processed_root):
    """Check <processed_root>/<split>/<modality> holds exactly the files the loader reads (names 0..len-1).

    Expected counts and file names come from DatasetMiniscapes itself. Returns {"split/modality": count}.
    """
    problems, counts = [], {}
    for split in PROCESSED_SPLITS:
        dataset = DatasetMiniscapes(processed_root, split)
        for modality in PROCESSED_MODALITIES:
            folder = os.path.join(processed_root, split, modality)
            expected = {os.path.basename(dataset.get_item_path(i, modality)) for i in range(len(dataset))}
            problems += folder_problems(folder, expected)
            counts[f'{split}/{modality}'] = len(os.listdir(folder)) if os.path.isdir(folder) else 0
    for name in ('preprocess_manifest.json', 'split_assignment.json'):
        if not os.path.isfile(os.path.join(processed_root, name)):
            problems.append(f'{processed_root}: {name} missing')
    if problems:
        raise ValueError('Processed dataset check failed:\n' + '\n'.join(problems))
    return counts
