'''
Does part 1 recognise pedestrians and cyclists on real KITTI images? Same procedure as check_part1_on_kitti.py, but the
ground truth comes from KITTI's label_2 files (the stage-1 h5 targets only hold cars): for the LiDAR points inside each
labelled Pedestrian / Cyclist box, which classes does part 1 paint on them? And how often does it paint a person-like
class on points outside every labelled person/cyclist (and outside DontCare / Person_sitting regions)?

    python painting/check_part1_people.py --ckpt <part-1 run>/checkpoints/best-epoch49.ckpt --split val --max_frames 1000
'''
import argparse
import json
import os
import sys

import h5py
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from check_part1_on_kitti import CLASSES, SYNSCAPES_FX, load_model, predict, project, read_p2   # noqa: E402
from utils.task2 import points_in_boxes                                                        # noqa: E402

GROUPS = {   # what counts as a correct paint for each KITTI class
    'Pedestrian': ['person'],
    'Cyclist': ['rider', 'bicycle', 'motorcycle', 'person'],
}
PEOPLE = [CLASSES.index(c) for c in ('person', 'rider', 'bicycle', 'motorcycle')]


def read_boxes(label_path, kinds):
    '''label_2 rows of the given types -> (K,7) (x,y,z,h,w,l,ry) in the rectified camera frame'''
    rows = [l.split() for l in open(label_path)]
    rows = [r for r in rows if r[0] in kinds]
    if not rows:
        return np.zeros((0, 7))
    v = np.array([r[8:15] for r in rows], dtype=np.float64)                 # h w l x y z ry
    return np.concatenate((v[:, 3:6], v[:, 0:3], v[:, 6:7]), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--part1_root', default=os.path.join(HERE, '../../../AI_in_industry/part_1'))
    p.add_argument('--kitti', default=os.path.expandvars('$SCRATCH/stage2/kitti/training'))
    p.add_argument('--data', default=os.path.expandvars('$SCRATCH/stage2/data'))
    p.add_argument('--split', default='val')
    p.add_argument('--max_frames', type=int, default=0)
    p.add_argument('--out', default=os.path.expandvars('$SCRATCH/stage2/part1_on_kitti'))
    args = p.parse_args()

    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    model, _ = load_model(args.ckpt, os.path.abspath(args.part1_root), device)
    hf = h5py.File(os.path.join(args.data, f'project2_{args.split}.h5'), 'r')
    frames = open(os.path.join(args.data, f'project2_{args.split}.txt')).read().splitlines()[:args.max_frames or None]
    variants = ('native', 'focal_matched')
    stats = {v: {k: {'objects': 0, 'points': 0, 'hist': np.zeros(len(CLASSES)), 'mean_p_group': 0.0}
                 for k in GROUPS} for v in variants}
    for v in variants:
        stats[v]['other'] = {'points': 0, 'called_person_like': 0}

    for i, frame in enumerate(frames):
        label = os.path.join(args.kitti, 'label_2', f'{frame}.txt')
        boxes = {k: read_boxes(label, (k,)) for k in GROUPS}
        if not any(len(b) for b in boxes.values()) and i % 4:   # keep only 1 in 4 frames without people
            continue
        img = np.array(Image.open(os.path.join(args.kitti, 'image_2', f'{frame}.png')).convert('RGB'))
        p2 = read_p2(os.path.join(args.kitti, 'calib', f'{frame}.txt'))
        xyz = hf[frame]['xyz'][()].astype(np.float64)
        u, v, _, inside = project(xyz, p2, img.shape[1], img.shape[0])
        u, v, xyz = u[inside], v[inside], xyz[inside]
        masks = {k: points_in_boxes(xyz, b) if len(b) else np.zeros((0, len(xyz)), bool) for k, b in boxes.items()}
        ignore = read_boxes(label, ('DontCare', 'Person_sitting', 'Pedestrian', 'Cyclist'))
        near_people = points_in_boxes(xyz, ignore).any(0) if len(ignore) else np.zeros(len(xyz), bool)
        for variant, scale in (('native', 1.0), ('focal_matched', SYNSCAPES_FX / p2[0, 0])):
            prob, _ = predict(model, img, scale, device)
            col = np.clip(np.round(u * scale).astype(int), 0, prob.shape[2] - 1)
            row = np.clip(np.round(v * scale).astype(int), 0, prob.shape[1] - 1)
            pt = prob[:, row, col].numpy()
            cls = pt.argmax(0)
            for k, m in masks.items():
                group = [CLASSES.index(c) for c in GROUPS[k]]
                s = stats[variant][k]
                for obj in m:
                    if obj.sum() < 5:                                   # objects with almost no LiDAR points
                        continue
                    s['objects'] += 1
                    s['points'] += int(obj.sum())
                    s['hist'] += np.bincount(cls[obj], minlength=len(CLASSES))
                    s['mean_p_group'] += float(pt[group][:, obj].sum())
            o = stats[variant]['other']
            o['points'] += int((~near_people).sum())
            o['called_person_like'] += int(np.isin(cls[~near_people], PEOPLE).sum())
        if (i + 1) % 100 == 0:
            print(f'{i + 1}/{len(frames)} frames', flush=True)

    results = {}
    print(f'\n{args.split}, {len(frames)} frames considered')
    for variant in variants:
        results[variant] = {}
        for k in GROUPS:
            s = stats[variant][k]
            n = max(s['points'], 1)
            group = [CLASSES.index(c) for c in GROUPS[k]]
            pct = {c: 100 * h / n for c, h in zip(CLASSES, s['hist']) if h > 0}
            results[variant][k] = {'objects': s['objects'], 'points': s['points'],
                                   'correct_%': 100 * s['hist'][group].sum() / n,
                                   'mean_p_correct': s['mean_p_group'] / n, 'class_%': pct}
            top = sorted(pct.items(), key=lambda t: -t[1])[:5]
            print(f'  {variant:14s} {k:10s} {s["objects"]:4d} objects {s["points"]:6d} pts | painted as '
                  f'{"/".join(GROUPS[k])}: {results[variant][k]["correct_%"]:5.1f}% | top: '
                  + ', '.join(f'{c} {x:.0f}%' for c, x in top))
        o = stats[variant]['other']
        results[variant]['other_points_called_person_like_%'] = 100 * o['called_person_like'] / max(o['points'], 1)
        print(f'  {variant:14s} other points painted person/rider/bicycle/motorcycle: '
              f'{results[variant]["other_points_called_person_like_%"]:.2f}%')
    run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.ckpt))))
    os.makedirs(os.path.join(args.out, run), exist_ok=True)
    json.dump(results, open(os.path.join(args.out, run, f'people_{args.split}.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
