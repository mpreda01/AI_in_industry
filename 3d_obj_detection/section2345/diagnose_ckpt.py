'''
Diagnostic of a stage-2 checkpoint on a split (default minival), using every proposal (validation mode).
Compares the network's boxes with the stage-1 proposals they refine, per box parameter, and checks the scores.
Then computes AP for 4 combinations of {proposal, refined} boxes x {stage-1, network} scores, to tell whether
a low AP comes from the regression or from the classification head.

usage (from problem2_and_3/, GPU node): python diagnose_ckpt.py <ckpt> [--split minival]
'''
import argparse
import os
import shutil
import tempfile

import numpy as np
import torch
import yaml

from dataset import DatasetLoader
from model import Model
from residual import canonicalize, decode_boxes
from utils.task1 import get_iou
from utils.task2 import roi_pool
from utils.task3 import sample_proposals
from utils.eval import generate_final_predictions, save_detections, compute_map

NAMES = ['x', 'y', 'z', 'h', 'w', 'l', 'ry']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--split', default='minival')
    ap.add_argument('--config_path', default='config.yaml')
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config_path))
    ds = DatasetLoader(config['data'], args.split)
    residual = config['data'].get('residual', False)

    model = Model(config['model']).cuda().eval()
    state = torch.load(args.ckpt, map_location='cpu')['state_dict']
    model.load_state_dict({k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')})

    rows = {k: [] for k in ['prop', 'pred', 'tgt', 'iou', 'score', 'score1']}
    frames = []
    for i, frame in enumerate(ds.frames):
        raw = ds.hf[frame]['detections'][()]
        raw = raw[np.abs(raw).sum(1) > 0]
        props, xyz, feat = roi_pool(ds.get_data(i, 'detections'), ds.get_data(i, 'xyz'),
                                    ds.get_data(i, 'features'), config['data'])
        tgt, xyz, feat, iou = sample_proposals(props, ds.get_data(i, 'target'), xyz, feat, config['data'], train=False)
        # stage-1 score of each kept proposal (roi_pool drops proposals without points: match by box)
        keep = [np.flatnonzero(np.all(np.isclose(ds.get_data(i, 'detections'), p), 1))[0] for p in props]
        if residual:   # proposal-frame input, network outputs corrections of the proposals
            xyz = canonicalize(xyz, props)
        with torch.no_grad():
            box, cls = model(torch.from_numpy(np.concatenate([xyz, feat], -1)).float().cuda())
        box = torch.from_numpy(decode_boxes(props, box)) if residual else box
        rows['prop'].append(props); rows['pred'].append(box.cpu().numpy()); rows['tgt'].append(tgt)
        rows['iou'].append(iou); rows['score'].append(cls.cpu().numpy().reshape(-1)); rows['score1'].append(raw[keep, 14])
        frames.append(frame)

    cat = {k: np.concatenate(v) for k, v in rows.items()}
    pos = cat['iou'] >= 0.55
    print(f'{args.split}: {len(frames)} frames, {len(pos)} proposals, {pos.sum()} positives (IoU >= 0.55)')
    print(f'{"mean |err| on positives":<26}' + ''.join(f'{n:>8}' for n in NAMES))
    for name in ['prop', 'pred']:
        err = np.abs(cat[name][pos] - cat['tgt'][pos])
        print(f'{name + " - target":<26}' + ''.join(f'{e:8.3f}' for e in err.mean(0)))
    print(f'{"mean (pred - prop)":<26}' + ''.join(f'{e:8.3f}' for e in (cat['pred'] - cat['prop'])[pos].mean(0)))
    print(f'{"std target":<26}' + ''.join(f'{e:8.3f}' for e in cat['tgt'][pos].std(0)))
    print(f'{"std pred":<26}' + ''.join(f'{e:8.3f}' for e in cat['pred'][pos].std(0)))

    iou_pred = np.array([get_iou(p[None], t[None])[0, 0] for p, t in zip(cat['pred'][pos], cat['tgt'][pos])])
    print(f'IoU with target on positives: proposals {cat["iou"][pos].mean():.3f}, refined {iou_pred.mean():.3f}; '
          f'refined IoU >= 0.5: {(iou_pred >= 0.5).mean():.3f}, >= 0.7: {(iou_pred >= 0.7).mean():.3f}')
    for lbl, m in [('pos (IoU>=0.6)', cat['iou'] >= 0.6), ('neg (IoU<=0.45)', cat['iou'] <= 0.45)]:
        print(f'network score {lbl}: mean {cat["score"][m].mean():.3f}, >= t_score {config["eval"]["t_score"]}: '
              f'{(cat["score"][m] >= config["eval"]["t_score"]).mean():.3f}')

    # AP for boxes x scores combinations
    splits = np.cumsum([len(r) for r in rows['prop']])[:-1]
    for box_key in ['prop', 'pred']:
        for score_key in ['score1', 'score']:
            out = tempfile.mkdtemp()
            for f, b, s in zip(frames, np.split(cat[box_key], splits), np.split(cat[score_key], splits)):
                p, sc = generate_final_predictions(b, s, config['eval'])
                save_detections(out, f, p, sc)
            maps = compute_map(ds.hf, out, frames, overlaps=(0.5, 0.7))
            shutil.rmtree(out)
            print(f'AP boxes={box_key:<5} scores={"stage-1" if score_key == "score1" else "network":<8} '
                  f'@0.5 {" / ".join(f"{v:.1f}" for v in maps[0.5])}   @0.7 {" / ".join(f"{v:.1f}" for v in maps[0.7])}')


if __name__ == '__main__':
    main()
