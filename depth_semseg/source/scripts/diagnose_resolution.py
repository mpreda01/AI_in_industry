"""
Depth and segmentation metrics of one checkpoint on the validation (default) or test split in the modes full / tiled /
full_areapool (see source/utils/resolution_diagnosis.py). Reads the run's config.yaml; writes one JSON file, nothing
else.

    python -m source.scripts.diagnose_resolution --run-dir <abs run dir> --checkpoint <abs .ckpt> --out <abs .json>
        [--split val|test] [--modes full tiled full_areapool] [--tasks depth semseg] [--tile N] [--stride N]
        [--limit-batches N]

Test split: no comparison with logged metrics (training logs validation only), and evaluated once per checkpoint: a
second test evaluation of the same checkpoint is refused if the output folder already holds one.

Defaults: every task of the run; every mode the model supports (full_areapool only for depth); tile = the run's
training crop size; stride = tile / 2. JSON per mode: depth in "metrics" / "minus_logged", segmentation in
"semseg_metrics" / "semseg_minus_logged".
"""
import argparse
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime

import torch
import yaml

from source.experiments import ExperimentMultiTask
from source.utils.config import build_run_config, check_absolute_path
from source.utils import resolution_diagnosis as rd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--split', choices=rd.SPLITS, default='val')
    parser.add_argument('--modes', nargs='+', choices=rd.MODES, default=None)
    parser.add_argument('--tasks', nargs='+', choices=rd.TASKS, default=None)
    parser.add_argument('--tile', type=int, default=None)
    parser.add_argument('--stride', type=int, default=None)
    parser.add_argument('--limit-batches', type=int, default=None, help='only for quick checks')
    return parser.parse_args(argv)


def git_state():
    def git(*args):
        try:
            out = subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout if out.returncode == 0 else None
    commit, status = git('rev-parse', 'HEAD'), git('status', '--porcelain')
    return (commit.strip() if commit else None), (bool(status.strip()) if status is not None else None)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    run_dir = check_absolute_path('--run-dir', args.run_dir)
    checkpoint = check_absolute_path('--checkpoint', args.checkpoint)
    out = check_absolute_path('--out', args.out)
    if os.path.dirname(checkpoint) != os.path.join(run_dir, 'checkpoints') or not os.path.isfile(checkpoint):
        raise ValueError(f'checkpoint must be a file in {run_dir}/checkpoints: {checkpoint}')
    epoch = rd.checkpoint_epoch(checkpoint)
    if os.path.exists(out):
        raise FileExistsError(f'refusing to overwrite {out}')
    if not os.path.isdir(os.path.dirname(out)):
        raise FileNotFoundError(f'output folder missing: {os.path.dirname(out)}')
    if args.split == 'test':
        if args.limit_batches is not None:
            raise ValueError('--limit-batches is for quick validation checks only; '
                             'the test split is evaluated once, whole')
        previous = rd.existing_test_results(os.path.dirname(out), run_dir, checkpoint)
        if previous:
            raise FileExistsError(f'test split already evaluated for {checkpoint}: {previous}')

    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = build_run_config(yaml.safe_load(f))  # runs made before later schema keys load too
    tasks = args.tasks or [t for t in rd.TASKS if t in cfg.tasks]
    missing = [t for t in tasks if t not in cfg.tasks]
    if missing or not tasks:
        raise ValueError(f'tasks {missing or tasks} not in the run (tasks of the run: {cfg.tasks})')
    cfg.run_dir = run_dir
    test = args.split == 'test'
    logged = {} if test else {task: rd.logged_metrics(run_dir, epoch, task) for task in tasks}
    tile = args.tile or cfg.aug_input_crop_size
    stride = args.stride or tile // 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    experiment = ExperimentMultiTask.load_from_checkpoint(checkpoint, cfg=cfg, map_location=device,
                                                          weights_only=False)
    experiment.to(device).eval()
    net = experiment.net
    supported = [m for m in rd.supported_modes(net) if m != 'full_areapool' or 'depth' in tasks]
    modes = args.modes or supported
    unsupported = [m for m in modes if m not in supported]
    if unsupported:
        raise ValueError(f'modes {unsupported} not supported by {type(net).__name__} with tasks {tasks}')

    loader = experiment.test_dataloader() if test else experiment.val_dataloader()
    commit, dirty = git_state()
    result = {
        'run_dir': run_dir,
        'checkpoint': checkpoint,
        'checkpoint_epoch': epoch,
        'model': cfg.model_name,
        'tasks': tasks,
        'split': args.split,
        'num_images': len(loader.dataset),
        'tile': tile,
        'stride': stride,
        'limit_batches': args.limit_batches,
        'modes': {},
        'diagnosis': {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'git_commit': commit,
            'git_dirty': dirty,
            'host': socket.gethostname(),
            'python': platform.python_version(),
            'torch': torch.__version__,
            'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
        },
    }
    if not test:
        result['num_val_images'] = len(loader.dataset)
        if 'depth' in tasks:
            result['logged_at_checkpoint_epoch'] = logged['depth']
        if 'semseg' in tasks:
            result['semseg_logged_at_checkpoint_epoch'] = logged['semseg']
    for mode in modes:
        mode_tasks = ['depth'] if mode == 'full_areapool' else tasks
        res = rd.evaluate(net, loader, experiment.metrics, mode_tasks, mode, tile, stride, device,
                          args.limit_batches)
        entry = {'num_images': res['num_images'], 'seconds': res['seconds']}
        parts = []
        if 'depth' in res:
            m = res['depth']
            entry.update(metrics=m, images_with_valid_depth=res['images_with_valid_depth'])
            part = f'si_log_rmse {m["si_log_rmse"]:.4f}  delta1 {m["delta1"]:.2f}  mae {m["mae"]:.3f}'
            if not test:
                entry['minus_logged'] = rd.compare_to_logged(m, logged['depth'])
                part += f' (logged full frame: {logged["depth"].get("si_log_rmse", float("nan")):.4f})'
            parts.append(part)
        if 'semseg' in res:
            m = res['semseg']
            entry['semseg_metrics'] = m
            part = f'mean_iou {m["mean_iou"]:.2f}'
            if not test:
                entry['semseg_minus_logged'] = rd.compare_to_logged(m, logged['semseg'])
                part += f' (logged full frame: {logged["semseg"].get("mean_iou", float("nan")):.2f})'
            parts.append(part)
        result['modes'][mode] = entry
        print(f'{mode}: ' + '  |  '.join(parts) + f'  ({res["num_images"]} images, {res["seconds"]} s)', flush=True)

    with open(out, 'x') as f:
        json.dump(result, f, indent=4)
    print(f'written: {out}')
    return out


if __name__ == '__main__':
    main()
