"""
Plan step 5: project2_minival.h5/.txt = fixed-seed random subset of the val frames (for the laptop / CPU debugging).

usage: python -I make_minival.py --root $WORK/kitti/project2_stage1 [--n 250] [--seed 0]
"""
import argparse
from pathlib import Path

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root)

    val = open(root / 'project2_val.txt').read().splitlines()
    pick = sorted(np.random.RandomState(args.seed).choice(val, size=min(args.n, len(val)), replace=False))
    with h5py.File(root / 'project2_val.h5', 'r') as src, h5py.File(root / 'project2_minival.h5', 'w') as dst:
        for f in pick:
            src.copy(src[f], dst, name=f)
    with open(root / 'project2_minival.txt', 'w') as fh:
        fh.write('\n'.join(pick) + '\n')
    size = (root / 'project2_minival.h5').stat().st_size / 1e9
    print(f'minival: {len(pick)} frames, {size:.2f} GB')


if __name__ == '__main__':
    main()
