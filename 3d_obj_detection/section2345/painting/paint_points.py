'''
PointPainting (Vora et al., CVPR 2020) with part 1: run the branched DeepLabV3+ (trained on Synscapes) on each frame's
KITTI left image, project the frame's stage-1 LiDAR points into it, and store the 19 class probabilities of the pixel
each point falls on. The result goes to a separate file next to the split's h5 (the original files are not touched):

    <data root>/project2_<split>_paint.h5    one dataset per frame: (16384, 19) float16, rows in the order of 'xyz'

Points that project outside the image get all-zero probabilities. Stage 2 reads them through data.point_features
('paint': 19 channels, 'paint_car': P(car) only; see dataset.py).

    source ablations/env_euler.sh
    python painting/paint_points.py --ckpt <part-1 run>/checkpoints/best-epoch49.ckpt --splits train val minival
'''
import argparse
import os
import sys

import h5py
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_part1_on_kitti import CLASSES, load_model, predict, project, read_p2      # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--part1_root', default=os.path.join(HERE, '../../../AI_in_industry/part_1'))
    p.add_argument('--kitti', default=os.path.expandvars('$SCRATCH/stage2/kitti/training'))
    p.add_argument('--data', default=os.path.expandvars('$SCRATCH/stage2/data'))
    p.add_argument('--splits', nargs='+', default=['train', 'val', 'minival'])
    p.add_argument('--scale', type=float, default=1.0, help='image scale given to part 1 (1 = native KITTI size)')
    p.add_argument('--name', default='paint', help="output project2_<split>_<name>.h5 (data.paint_file in the config)")
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _ = load_model(args.ckpt, os.path.abspath(args.part1_root), device)
    for split in args.splits:
        src = h5py.File(os.path.join(args.data, f'project2_{split}.h5'), 'r')
        frames = open(os.path.join(args.data, f'project2_{split}.txt')).read().splitlines()
        out_path = os.path.join(args.data, f'project2_{split}_{args.name}.h5')
        tmp_path = out_path + '.tmp'
        n_out = 0
        with h5py.File(tmp_path, 'w') as dst:
            dst.attrs['checkpoint'] = os.path.abspath(args.ckpt)
            dst.attrs['classes'] = CLASSES
            dst.attrs['scale'] = args.scale
            for i, frame in enumerate(frames):
                img = np.array(Image.open(os.path.join(args.kitti, 'image_2', f'{frame}.png')).convert('RGB'))
                p2 = read_p2(os.path.join(args.kitti, 'calib', f'{frame}.txt'))
                xyz = src[frame]['xyz'][()].astype(np.float64)
                u, v, _, inside = project(xyz, p2, img.shape[1], img.shape[0])
                prob, _ = predict(model, img, args.scale, device)
                paint = np.zeros((len(xyz), len(CLASSES)), dtype=np.float16)
                col = np.clip(np.round(u[inside] * args.scale).astype(int), 0, prob.shape[2] - 1)
                row = np.clip(np.round(v[inside] * args.scale).astype(int), 0, prob.shape[1] - 1)
                paint[inside] = prob[:, row, col].numpy().T.astype(np.float16)
                n_out += int((~inside).sum())
                dst.create_dataset(frame, data=paint)
                if (i + 1) % 500 == 0:
                    print(f'{split}: {i + 1}/{len(frames)} frames', flush=True)
        os.replace(tmp_path, out_path)
        print(f'{split}: {len(frames)} frames painted -> {out_path} '
              f'({n_out} points outside the image, {n_out / max(len(frames), 1):.1f} per frame)', flush=True)


if __name__ == '__main__':
    main()
