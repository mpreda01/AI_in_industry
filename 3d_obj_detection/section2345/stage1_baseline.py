'''
Baseline for Task 2.6: AP of the stage-1 proposals with their own scores, through the same path as train.py
(score >= eval.t_score -> BEV NMS eval.t_nms -> save_detections -> compute_map at IoU 0.5 and 0.7).
Same computation as evaluate() in tasks_walkthrough.ipynb (section 2.5.2). CPU only.

usage (from problem2_and_3/): python stage1_baseline.py [--split val] [--config_path config.yaml] [--cls Pedestrian]
--cls Pedestrian / Cyclist reads project2_<split>_<cls>.h5; overlaps (0.5, 0.7) then mean IoU 0.25 / 0.5.
'''
import argparse
import os
import shutil
import tempfile

import numpy as np
import yaml

from dataset import DatasetLoader
from utils.eval import generate_final_predictions, save_detections, compute_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val')
    ap.add_argument('--config_path', default='config.yaml')
    ap.add_argument('--cls', default=None, help='Car (default), Pedestrian or Cyclist')
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config_path))
    if args.cls:
        config['data']['cls'] = args.cls
    config['data']['root_dir'] = os.path.expandvars(config['data']['root_dir'])
    cls = config['data'].get('cls', 'Car')
    ds = DatasetLoader(config['data'], args.split)

    out_dir = tempfile.mkdtemp(prefix='stage1_baseline_')
    n_boxes = []
    for i, frame in enumerate(ds.frames):
        raw = ds.target_hf[frame]['detections'][()]
        score = raw[np.abs(raw).sum(1) > 0][:, 14]
        pred, s = generate_final_predictions(ds.get_data(i, 'detections'), score, config['eval'])
        n_boxes.append(len(pred))
        save_detections(out_dir, frame, pred, s, cls)
    maps = compute_map(ds.target_hf, out_dir, ds.frames, overlaps=(0.5, 0.7), cls=cls)
    shutil.rmtree(out_dir)

    print(f'{cls} {args.split}: {len(ds)} frames, {np.mean(n_boxes):.2f} boxes/frame after score >= '
          f'{config["eval"]["t_score"]} and NMS {config["eval"]["t_nms"]}')
    print(f'{"3D AP":<12}{"easy":>8}{"moderate":>10}{"hard":>8}')
    for thr, (e, m, h) in maps.items():
        print(f'IoU {thr:<8}{e:8.2f}{m:10.2f}{h:8.2f}')


if __name__ == '__main__':
    main()
