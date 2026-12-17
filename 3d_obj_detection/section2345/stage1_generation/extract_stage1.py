"""
Run OpenPCDet's pretrained PointRCNN stage 1 (PointNet++ backbone + point head + proposal NMS) on KITTI
and write the course's project2_{split}.h5/.txt files (format: STAGE1_PLAN_LEONARDO.md, section 2).

- One class per run (--cls, default Car): proposals are decoded with that class's mean size and ranked by its logit
  only (equivalent to masking the other logits before the proposal layer), so the whole NMS budget goes to it.
- Car writes the full files project2_{split}.h5. Pedestrian / Cyclist write only what differs from them,
  project2_{split}_{cls}.h5 with per frame 'detections', 'target' (that class's label_2 rows) and 'seg'
  (sigmoid of that class's logit): the points, intensity and 128 features are class-independent (shared backbone,
  same seeded sampling), so stage 2 reads those from project2_{split}.h5.
- No augmentation (dataset in test mode), point sampling seeded per frame (seed = int(frame_id)).
- Resumable: frames whose group has attrs['complete'] are skipped; incomplete groups are rewritten.

usage: python -I extract_stage1.py --split val --out_dir $WORK/kitti/project2_stage1 [--cls Pedestrian]
OpenPCDet and the checkpoint are looked up under $PCDET_ROOT (default $WORK/pcdet, the Leonardo layout).
"""
import argparse
import copy
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from easydict import EasyDict
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_convert import lidar_boxes_to_rows, read_label_2, N_COLS  # noqa: E402

PCDET_ROOT = Path(os.environ.get('PCDET_ROOT') or Path(os.environ.get('WORK', '.')) / 'pcdet')
OPENPCDET = PCDET_ROOT / 'OpenPCDet'
CKPT = PCDET_ROOT / 'ckpt/pointrcnn_7870.pth'
CLASSES = ['Car', 'Pedestrian', 'Cyclist']   # order of PointRCNN's point-head logits (cfg.CLASS_NAMES)
NUM_PROPOSALS = {'train': 300, 'val': 100}
NUM_POINTS = 16384


class SeededDataset(Dataset):
    """Seeds numpy with the frame id before each sample so the 16384-point sampling is reproducible."""

    def __init__(self, ds, indices):
        self.ds, self.indices = ds, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        np.random.seed(int(self.ds.kitti_infos[idx]['point_cloud']['lidar_idx']))
        return self.ds[idx]


def build(split, logger):
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network

    os.chdir(OPENPCDET / 'tools')  # _BASE_CONFIG_ paths are relative to tools/
    cfg_from_yaml_file('cfgs/kitti_models/pointrcnn.yaml', cfg)
    cfg.DATA_CONFIG.DATA_SPLIT['test'] = split
    cfg.DATA_CONFIG.INFO_PATH['test'] = [f'kitti_infos_{split}.pkl']
    ds = KittiDataset(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
                      root_path=OPENPCDET / 'data/kitti', logger=logger)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    model.load_params_from_file(filename=str(CKPT), logger=logger, to_cpu=True)
    model.cuda().eval()
    nms_cfg = EasyDict(copy.deepcopy(cfg.MODEL.ROI_HEAD.NMS_CONFIG.TEST))
    nms_cfg.NMS_POST_MAXSIZE = NUM_PROPOSALS[split]
    return ds, model, nms_cfg


@torch.no_grad()
def stage1(model, batch, nms_cfg, cls='Car'):
    """Returns per-frame dicts with points (LiDAR), intensity, features, seg, proposals (LiDAR), scores."""
    from pcdet.models import load_data_to_gpu
    from pcdet.models.model_utils.model_nms_utils import class_agnostic_nms

    load_data_to_gpu(batch)
    batch = model.backbone_3d(batch)
    ph = model.point_head
    feats, coords = batch['point_features'], batch['point_coords']
    cls_logits = ph.cls_layers(feats)                     # (B*N, 3) Car, Pedestrian, Cyclist
    c = CLASSES.index(cls)
    car_logit = cls_logits[:, c]                          # (named car_logit for history: the chosen class's logit)
    car_cls = torch.full_like(car_logit, c + 1, dtype=torch.long)  # decode every point as that class (1-based)
    boxes = ph.box_coder.decode_torch(ph.box_layers(feats), coords[:, 1:4], car_cls)

    out = []
    for b in range(batch['batch_size']):
        m = coords[:, 0] == b
        pts = batch['points'][batch['points'][:, 0] == b]
        assert torch.allclose(pts[:, 1:4], coords[m, 1:4]), 'point order changed in backbone'
        sel, _ = class_agnostic_nms(box_scores=car_logit[m], box_preds=boxes[m], nms_config=nms_cfg)
        out.append({
            'points': pts[:, 1:4].cpu().numpy(),
            'intensity': pts[:, 4].cpu().numpy(),
            'features': feats[m].cpu().numpy(),
            'seg': torch.sigmoid(car_logit[m]).cpu().numpy(),
            'proposals': boxes[m][sel].cpu().numpy(),
            'scores': torch.sigmoid(car_logit[m][sel]).cpu().numpy(),
        })
    return out


def write_frame(hf, frame, d, calib, image_shape, label_path, k, cls='Car'):
    if frame in hf:
        del hf[frame]
    assert len(d['points']) == NUM_POINTS
    det = np.zeros((k, N_COLS), dtype=np.float32)
    rows = lidar_boxes_to_rows(d['proposals'], d['scores'], calib, image_shape)
    det[:len(rows)] = rows
    g = hf.create_group(frame)
    if cls == 'Car':
        g.create_dataset('xyz', data=calib.lidar_to_rect(d['points']).astype(np.float32))
        g.create_dataset('intensity', data=d['intensity'].astype(np.float32))
        g.create_dataset('features', data=d['features'].astype(np.float16))
    g.create_dataset('seg', data=d['seg'].astype(np.float32))
    g.create_dataset('detections', data=det)
    g.create_dataset('target', data=read_label_2(label_path, keep=(cls,)))
    g.attrs['num_proposals'] = len(rows)
    g.attrs['complete'] = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['train', 'val'])
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max_frames', type=int, default=-1, help='debug: only the first N frames')
    ap.add_argument('--cls', default='Car', choices=CLASSES)
    args = ap.parse_args()

    from pcdet.utils import calibration_kitti, common_utils
    logger = common_utils.create_logger()
    torch.manual_seed(0)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'project2_{args.split}' + ('' if args.cls == 'Car' else f'_{args.cls}')
    h5_path = out_dir / f'{stem}.h5'

    ds, model, nms_cfg = build(args.split, logger)
    frames = [info['point_cloud']['lidar_idx'] for info in ds.kitti_infos]
    if args.max_frames > 0:
        frames = frames[:args.max_frames]

    with h5py.File(h5_path, 'a') as hf:
        done = {f for f in hf.keys() if hf[f].attrs.get('complete', 0) == 1}
        todo = [i for i, f in enumerate(frames) if f not in done]
        logger.info(f'{args.split}: {len(frames)} frames, {len(done)} already done, {len(todo)} to process')
        loader = DataLoader(SeededDataset(ds, todo), batch_size=args.batch_size, num_workers=args.workers,
                            collate_fn=ds.collate_batch, shuffle=False, pin_memory=True)
        kitti_dir = OPENPCDET / 'data/kitti/training'
        for it, batch in enumerate(loader):
            frame_ids, image_shapes = list(batch['frame_id']), batch['image_shape'].copy()
            for frame, shape, d in zip(frame_ids, image_shapes, stage1(model, batch, nms_cfg, args.cls)):
                calib = calibration_kitti.Calibration(kitti_dir / 'calib' / f'{frame}.txt')
                write_frame(hf, frame, d, calib, shape, kitti_dir / 'label_2' / f'{frame}.txt',
                            NUM_PROPOSALS[args.split], args.cls)
            if it % 50 == 0:
                hf.flush()
                logger.info(f'{(it + 1) * args.batch_size}/{len(todo)}')

        complete = [f for f in frames if f in hf and hf[f].attrs.get('complete', 0) == 1]
    with open(out_dir / f'{stem}.txt', 'w') as f:
        f.write('\n'.join(complete) + '\n')
    logger.info(f'wrote {len(complete)}/{len(frames)} frames to {h5_path}')


if __name__ == '__main__':
    main()
