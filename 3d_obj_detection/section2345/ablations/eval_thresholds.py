'''
Evaluate a trained stage-2 checkpoint on the val split at several score thresholds (eval.t_score), without retraining.
The network runs once; boxes and scores are kept and only the threshold + NMS + AP are repeated per threshold.

    python ablations/eval_thresholds.py <run folder> [<run folder> ...] [--t_score 0.3 0.2 0.1 0.05] [--ckpt best|last]

A run folder is <eval.output_dir>/<run_name> (it holds config.yaml); "best" is the checkpoint saved by m_map70.
'''
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from model import Model                                                            # noqa: E402
from residual import ResidualDatasetLoader, decode_boxes, refinement_options       # noqa: E402
from dataset import DatasetLoader                                                  # noqa: E402
from utils.eval import generate_final_predictions, save_detections, compute_map    # noqa: E402


def find_ckpt(run_dir, which):
    name = os.path.basename(run_dir.rstrip('/'))
    ckpts = glob.glob(os.path.join(run_dir, 'trainer', name, 'checkpoints', '*.ckpt'))
    if which == 'last':
        return [c for c in ckpts if c.endswith('last.ckpt')][0]
    return [c for c in ckpts if not c.endswith('last.ckpt')][0]


@torch.no_grad()
def predict(config, ckpt, device):
    residual = config['data'].get('residual', False)
    refinement = refinement_options(config['data']) if residual else None
    model = Model(config['model'])
    state = torch.load(ckpt, map_location='cpu')['state_dict']
    model.load_state_dict({k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')})
    model.eval().to(device)
    ds = (ResidualDatasetLoader if residual else DatasetLoader)(config=config['data'], split='val')
    out = []
    for i in range(len(ds)):
        batch = ds.collate_batch([ds[i]])
        pred_box, pred_class = model(torch.as_tensor(batch['input']).float().to(device))
        if residual:
            pred_box = decode_boxes(torch.as_tensor(batch['proposal']).to(device), pred_box, refinement)
        out.append((batch['frame'], torch.as_tensor(pred_box).cpu(), pred_class.cpu()))   # decode_boxes gives numpy
    return ds, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--t_score', type=float, nargs='+', default=[0.3, 0.2, 0.1, 0.05])
    ap.add_argument('--ckpt', choices=['best', 'last'], default='best')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = {}
    for run in args.runs:
        run = os.path.abspath(run.rstrip('/'))
        config = yaml.safe_load(open(os.path.join(run, 'config.yaml')))
        ckpt = find_ckpt(run, args.ckpt)
        print(f'\n{os.path.basename(run)}  ({os.path.basename(ckpt)}, t_nms {config["eval"]["t_nms"]})', flush=True)
        ds, preds = predict(config, ckpt, device)
        scores = torch.cat([p[2].reshape(-1) for p in preds]).numpy()
        print(f'  scores of all {len(scores)} boxes: median {np.median(scores):.2f}, '
              f'>=0.3: {100 * (scores >= 0.3).mean():.1f}%, >=0.1: {100 * (scores >= 0.1).mean():.1f}%')
        print('  t_score   AP@0.5 (e / m / h)     AP@0.7 (e / m / h)')
        results[run] = {'ckpt': ckpt}
        for t in args.t_score:
            eval_cfg = dict(config['eval'], t_score=t)
            tmp = tempfile.mkdtemp()
            frames = []
            for frame, box, score in preds:
                nms_pred, nms_score = generate_final_predictions(box, score, eval_cfg)
                save_detections(tmp, frame, nms_pred, nms_score, ds.cls)
                frames.append(frame)
            maps = compute_map(ds.target_hf, tmp, frames, overlaps=(0.5, 0.7), cls=ds.cls)
            shutil.rmtree(tmp)
            m5, m7 = [list(map(float, maps[o])) for o in (0.5, 0.7)]
            results[run][str(t)] = {'ap50': m5, 'ap70': m7}
            print(f'  {t:7.2f}   {m5[0]:4.1f} / {m5[1]:4.1f} / {m5[2]:4.1f}     {m7[0]:4.1f} / {m7[1]:4.1f} / '
                  f'{m7[2]:4.1f}', flush=True)
        json.dump(results[run], open(os.path.join(run, f'eval_thresholds_{args.ckpt}.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
