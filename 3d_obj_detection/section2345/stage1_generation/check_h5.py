"""
Verification of the generated project2_{split}.h5 files (plan step 6). Needs a GPU (3D IoU via OpenPCDet).

  1. shapes / dtypes / NaNs per key, proposal counts
  2. read back through the course template's DatasetLoader.get_data
  3. proposal recall at 3D IoU >= 0.5 (and 0.7) on Car GT
  4. fraction of GT boxes containing at least one xyz point (camera frame, independent of OpenPCDet)
  5. PNG plots (BEV + image projection) of a few frames

usage: python -I check_h5.py --root $WORK/kitti/project2_stage1 --split val [--plots 3]
"""
import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from kitti_convert import rows_to_lidar_boxes  # noqa: E402

KITTI = Path(os.environ['WORK']) / 'kitti/training'
EXPECTED = {'xyz': ((16384, 3), np.float32), 'intensity': ((16384,), np.float32),
            'features': ((16384, 128), np.float16), 'seg': ((16384,), np.float32)}
NUM_PROPOSALS = {'train': 300, 'val': 100, 'minival': 100}


def box_corners_cam(row):
    """8 corners (8, 3) of a course row in the rect camera frame; bottom face first."""
    h, w, l, x, y, z, ry = row[7], row[8], row[9], row[10], row[11], row[12], row[13]
    xs = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    ys = np.array([0, 0, 0, 0, -h, -h, -h, -h])
    zs = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return (R @ np.stack([xs, ys, zs])).T + np.array([x, y, z])


def points_in_box(xyz, row):
    h, w, l, x, y, z, ry = row[7], row[8], row[9], row[10], row[11], row[12], row[13]
    d = xyz - np.array([x, y, z])
    c, s = np.cos(ry), np.sin(ry)
    lx = c * d[:, 0] - s * d[:, 2]
    lz = s * d[:, 0] + c * d[:, 2]
    return (np.abs(lx) <= l / 2) & (np.abs(lz) <= w / 2) & (d[:, 1] <= 0) & (d[:, 1] >= -h)


def check_format(hf, frames, k):
    n_props, bad = [], []
    for f in frames:
        g = hf[f]
        for key, (shape, dtype) in EXPECTED.items():
            if g[key].shape != shape or g[key].dtype != dtype:
                bad.append(f'{f}/{key}: {g[key].shape} {g[key].dtype}')
        if not np.isfinite(g['xyz'][()]).all() or not np.isfinite(g['features'][()]).all():
            bad.append(f'{f}: non-finite xyz/features')
        det, tgt = g['detections'][()], g['target'][()]
        if det.shape != (k, 15) or tgt.ndim != 2 or tgt.shape[1] != 15:
            bad.append(f'{f}: detections {det.shape} target {tgt.shape}')
        n_props.append(int((np.abs(det).sum(1) > 0).sum()))
    n_props = np.array(n_props)
    print(f'[format] {len(frames)} frames, {len(bad)} problems' + (f': {bad[:5]}' if bad else ''))
    print(f'[format] proposals per frame after zero-row removal: min {n_props.min()} '
          f'mean {n_props.mean():.1f} max {n_props.max()} (K={k}); frames with < K: {(n_props < k).sum()}')
    return not bad


def check_template(root, split, n=5):
    sys.path.insert(0, str(HERE.parent / 'problem2_and_3'))
    from dataset import DatasetLoader
    ds = DatasetLoader({'root_dir': str(root)}, split)
    for i in range(min(n, len(ds))):
        shapes = {k: ds.get_data(i, k).shape for k in ['xyz', 'intensity', 'features', 'detections', 'target']}
        print(f'[template] {ds.frames[i]}: {shapes}')


def check_recall_and_points(hf, frames):
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils import calibration_kitti
    n_gt, hit5, hit7, per_frame, gt_with_pts = 0, 0, 0, [], 0
    for f in frames:
        g = hf[f]
        tgt = g['target'][()]
        if len(tgt) == 0:
            continue
        det = g['detections'][()]
        det = det[np.abs(det).sum(1) > 0]
        xyz = g['xyz'][()]
        gt_with_pts += sum(points_in_box(xyz, r).any() for r in tgt)
        n_gt += len(tgt)
        if len(det) == 0:
            per_frame.append(0.0)
            continue
        calib = calibration_kitti.Calibration(KITTI / 'calib' / f'{f}.txt')
        a = torch.from_numpy(rows_to_lidar_boxes(tgt, calib)).float().cuda()
        b = torch.from_numpy(rows_to_lidar_boxes(det, calib)).float().cuda()
        best = iou3d_nms_utils.boxes_iou3d_gpu(a, b).max(dim=1)[0].cpu().numpy()
        hit5 += (best >= 0.5).sum()
        hit7 += (best >= 0.7).sum()
        per_frame.append((best >= 0.5).mean())
    print(f'[recall] {n_gt} Car GT boxes: recall@0.5 = {hit5 / n_gt:.4f} (mean per frame {np.mean(per_frame):.4f}), '
          f'recall@0.7 = {hit7 / n_gt:.4f}')
    print(f'[points] GT boxes containing >=1 xyz point: {gt_with_pts / n_gt:.4f}')


def plot_frames(hf, frames, out_dir, n):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pcdet.utils import calibration_kitti
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    rng = np.random.RandomState(0)
    for f in rng.choice(frames, size=min(n, len(frames)), replace=False):
        g = hf[f]
        xyz, seg, tgt = g['xyz'][()], g['seg'][()], g['target'][()]
        det = g['detections'][()]
        det = det[np.abs(det).sum(1) > 0][:30]  # top-30 by score (NMS output is sorted)
        calib = calibration_kitti.Calibration(KITTI / 'calib' / f'{f}.txt')
        img = plt.imread(KITTI / 'image_2' / f'{f}.png')
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(22, 7), gridspec_kw={'width_ratios': [1, 2.2]})
        ax0.scatter(xyz[:, 0], xyz[:, 2], s=0.3, c=seg, cmap='viridis', vmin=0, vmax=1)
        for rows, col, lw in [(det, 'red', 0.6), (tgt, 'lime', 1.5)]:
            for r in rows:
                c = box_corners_cam(r)[[0, 1, 2, 3, 0]]
                ax0.plot(c[:, 0], c[:, 2], color=col, lw=lw)
        ax0.set_aspect('equal'); ax0.set_xlabel('x (right) [m]'); ax0.set_ylabel('z (forward) [m]')
        ax0.set_title(f'{f} BEV: points (color = seg), GT green, top-30 proposals red')
        ax1.imshow(img)
        uv, _ = calib.rect_to_img(xyz)
        ax1.scatter(uv[:, 0], uv[:, 1], s=0.3, c=seg, cmap='viridis', vmin=0, vmax=1)
        for rows, col, lw in [(det, 'red', 0.6), (tgt, 'lime', 1.5)]:
            for r in rows:
                cuv, _ = calib.rect_to_img(box_corners_cam(r))
                for i, j in edges:
                    ax1.plot(cuv[[i, j], 0], cuv[[i, j], 1], color=col, lw=lw)
        ax1.set_xlim(0, img.shape[1]); ax1.set_ylim(img.shape[0], 0); ax1.axis('off')
        path = out_dir / f'check_{f}.png'
        fig.savefig(path, dpi=110, bbox_inches='tight'); plt.close(fig)
        print(f'[plot] {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--plots', type=int, default=3)
    args = ap.parse_args()
    root = Path(args.root)
    frames = open(root / f'project2_{args.split}.txt').read().splitlines()
    with h5py.File(root / f'project2_{args.split}.h5', 'r') as hf:
        check_format(hf, frames, NUM_PROPOSALS[args.split])
        check_recall_and_points(hf, frames)
        if args.plots > 0:
            out = root / 'check_plots'
            out.mkdir(exist_ok=True)
            plot_frames(hf, frames, out, args.plots)
    check_template(root, args.split)


if __name__ == '__main__':
    main()
