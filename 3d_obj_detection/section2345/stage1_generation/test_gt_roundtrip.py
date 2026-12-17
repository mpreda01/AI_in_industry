"""
Required unit test (plan section 3): convert OpenPCDet's gt_boxes_lidar back to the course's camera-frame rows
and compare with the raw label_2 values. Must pass (max abs error < 1e-2) before extraction.

usage: python -I test_gt_roundtrip.py [--split val] [--max_frames N]
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_convert import read_label_2, lidar_boxes_to_rows, limit_period  # noqa: E402
from pcdet.utils import calibration_kitti  # noqa: E402

PCDET_KITTI = os.path.join(os.environ['WORK'], 'pcdet/OpenPCDet/data/kitti')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val')
    ap.add_argument('--max_frames', type=int, default=-1)
    args = ap.parse_args()

    infos = pickle.load(open(os.path.join(PCDET_KITTI, f'kitti_infos_{args.split}.pkl'), 'rb'))
    if args.max_frames > 0:
        infos = infos[:args.max_frames]

    max_err = np.zeros(4)  # location, dims, ry, alpha(info)
    n_boxes = 0
    for info in infos:
        idx = info['point_cloud']['lidar_idx']
        annos = info['annos']
        n_obj = annos['gt_boxes_lidar'].shape[0]  # DontCare excluded, listed last
        car = annos['name'][:n_obj] == 'Car'
        calib = calibration_kitti.Calibration(os.path.join(PCDET_KITTI, 'training/calib', f'{idx}.txt'))
        pred = lidar_boxes_to_rows(annos['gt_boxes_lidar'][car], np.ones(car.sum()), calib,
                                   info['image']['image_shape'])
        gt = read_label_2(os.path.join(PCDET_KITTI, 'training/label_2', f'{idx}.txt'))
        assert len(gt) == len(pred), (idx, len(gt), len(pred))
        if len(gt) == 0:
            continue
        n_boxes += len(gt)
        max_err[0] = max(max_err[0], np.abs(pred[:, 10:13] - gt[:, 10:13]).max())
        max_err[1] = max(max_err[1], np.abs(pred[:, 7:10] - gt[:, 7:10]).max())
        max_err[2] = max(max_err[2], np.abs(limit_period(pred[:, 13] - gt[:, 13])).max())
        max_err[3] = max(max_err[3], np.abs(limit_period(pred[:, 2] - gt[:, 2])).max())

    print(f'{args.split}: {len(infos)} frames, {n_boxes} Car boxes')
    print(f'max |err|  location {max_err[0]:.2e}  hwl {max_err[1]:.2e}  ry {max_err[2]:.2e}  '
          f'(alpha, informative only: {max_err[3]:.2e})')
    ok = max_err[:3].max() < 1e-2
    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
