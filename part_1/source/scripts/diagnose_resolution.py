"""
Depth metrics of one checkpoint on the validation split in the modes full / tiled / full_areapool
(see source/utils/resolution_diagnosis.py). Reads the run's config.yaml; writes one JSON file, nothing else.

    python -m source.scripts.diagnose_resolution --run-dir <abs run dir> --checkpoint <abs .ckpt> --out <abs .json>
        [--modes full tiled full_areapool] [--tile N] [--stride N] [--limit-batches N]

Defaults: every mode the model supports; tile = the run's training crop size; stride = tile / 2.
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
    parser.add_argument('--modes', nargs='+', choices=rd.MODES, default=None)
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

    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = build_run_config(yaml.safe_load(f))  # runs made before later schema keys load too
    if 'depth' not in cfg.tasks:
        raise ValueError(f'the run has no depth task: {cfg.tasks}')
    cfg.run_dir = run_dir
    logged = rd.logged_depth_metrics(run_dir, epoch)
    tile = args.tile or cfg.aug_input_crop_size
    stride = args.stride or tile // 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    experiment = ExperimentMultiTask.load_from_checkpoint(checkpoint, cfg=cfg, map_location=device,
                                                          weights_only=False)
    experiment.to(device).eval()
    net = experiment.net
    supported = rd.supported_modes(net)
    modes = args.modes or supported
    unsupported = [m for m in modes if m not in supported]
    if unsupported:
        raise ValueError(f'modes {unsupported} not supported by {type(net).__name__}')

    loader = experiment.val_dataloader()
    commit, dirty = git_state()
    result = {
        'run_dir': run_dir,
        'checkpoint': checkpoint,
        'checkpoint_epoch': epoch,
        'model': cfg.model_name,
        'split': 'val',
        'num_val_images': len(loader.dataset),
        'tile': tile,
        'stride': stride,
        'limit_batches': args.limit_batches,
        'logged_at_checkpoint_epoch': logged,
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
    for mode in modes:
        res = rd.evaluate_depth(net, loader, experiment.metrics['depth'], mode, tile, stride, device,
                                args.limit_batches)
        res['minus_logged'] = rd.compare_to_logged(res['metrics'], logged)
        result['modes'][mode] = res
        m = res['metrics']
        print(f'{mode}: si_log_rmse {m["si_log_rmse"]:.4f}  delta1 {m["delta1"]:.2f}  mae {m["mae"]:.3f}  '
              f'({res["num_images"]} images, {res["seconds"]} s; full-frame value logged in training: '
              f'si_log_rmse {logged.get("si_log_rmse", float("nan")):.4f})', flush=True)

    with open(out, 'x') as f:
        json.dump(result, f, indent=4)
    print(f'written: {out}')
    return out


if __name__ == '__main__':
    main()
