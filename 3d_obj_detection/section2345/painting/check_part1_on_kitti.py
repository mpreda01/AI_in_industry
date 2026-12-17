'''
Check part 1 (the branched DeepLabV3+ trained on Synscapes) on real KITTI images, using the LiDAR points of the
stage-1 h5 files as ground truth. Nothing is trained.

For every frame:
  1. run part 1 on the left colour image (image_2) -> 19 class probabilities + depth (m) per pixel
  2. project the frame's 16384 LiDAR points into that image with the calibration matrix P2
  3. segmentation: of the points inside a labelled car box, which fraction does part 1 call "car"?
     and of the other points, which fraction does it wrongly call "car"?
  4. depth: compare part 1's depth at each point's pixel with the point's true depth (part 1's metrics)

Part 1's camera (Synscapes, fx ~ 1590.8 px at 1440x720) has about 2.2x the focal length of KITTI's (fx ~ 721.5 px),
so a car at the same distance looks 2.2x smaller in KITTI. Each frame is therefore also run on the image upscaled by
fx_synscapes / fx_kitti ("focal-matched"), and the native-resolution depth is also reported multiplied by
fx_kitti / fx_synscapes ("focal-corrected"). SI-log RMSE ignores a global scale, so that correction cannot change it.

    source ablations/env_euler.sh
    python painting/check_part1_on_kitti.py --ckpt <part-1 run>/checkpoints/best-epoch49.ckpt
'''
import argparse
import json
import os
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from utils.task2 import points_in_boxes                                     # noqa: E402

SYNSCAPES_FX = 1590.83          # Synscapes intrinsics at 1440x720 (Cityscapes camera, fx 2262.52 at 2048 px wide)
RGB_MEAN = [255 * 0.485, 255 * 0.456, 255 * 0.406]                          # part 1's input normalisation
RGB_STD = [255 * 0.229, 255 * 0.224, 255 * 0.225]
CLASSES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign', 'vegetation',
           'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle']
COLORS = np.array([(128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
                   (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
                   (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32)],
                  dtype=np.uint8)
CAR = CLASSES.index('car')
VEHICLES = [CLASSES.index(c) for c in ('car', 'truck', 'bus', 'train')]


def load_model(ckpt, part1_root, device):
    sys.path.insert(0, part1_root)
    from source.models.model_deeplab_v3_plus_multitask import ModelDeepLabV3PlusMultiTask
    from source.utils.metrics import depth_metrics_calc_one
    state = torch.load(ckpt, map_location='cpu', weights_only=True)['state_dict']
    state = {k[len('net.'):]: v for k, v in state.items() if k.startswith('net.')}
    cfg = argparse.Namespace(model_encoder_name='resnet18', pretrained=False)
    model = ModelDeepLabV3PlusMultiTask(cfg, {'semseg': len(CLASSES), 'depth': 1})
    model.load_state_dict(state, strict=True)
    return model.eval().to(device), depth_metrics_calc_one


def read_p2(path):
    for line in open(path):
        if line.startswith('P2:'):
            return np.array(line.split()[1:], dtype=np.float64).reshape(3, 4)
    raise ValueError(f'no P2 in {path}')


def boxes_from_h5(data):
    '''h5 'target' rows (KITTI label layout) -> (K,7) (x,y,z,h,w,l,ry), as in dataset.DatasetLoader.get_data'''
    data = data[np.abs(data).sum(1) > 0] if len(data) else data
    if len(data) == 0:
        return np.zeros((0, 7))
    return np.concatenate((data[:, 10:13], data[:, 7:10], data[:, 13:14]), axis=1)


@torch.no_grad()
def predict(model, img, scale, device):
    '''img (H,W,3) uint8 -> class probabilities (19,h,w) and depth (h,w) at the scaled resolution'''
    x = torch.from_numpy(img).permute(2, 0, 1).float()[None]
    h, w = round(img.shape[0] * scale), round(img.shape[1] * scale)
    if scale != 1:
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
    x = (x - torch.tensor(RGB_MEAN)[:, None, None]) / torch.tensor(RGB_STD)[:, None, None]
    ph, pw = (-h) % 32, (-w) % 32                                            # pad to the encoder's stride
    x = F.pad(x, (0, pw, 0, ph), mode='replicate')
    out = model(x.to(device))
    prob = out['semseg'][0, :, :h, :w].softmax(0).cpu()
    depth = out['depth'][0, 0, :h, :w].cpu()
    return prob, depth


def project(xyz, p2, width, height):
    '''points in the rectified camera frame -> pixel (u,v), depth in camera 2, and the mask of points in the image'''
    uvw = np.concatenate((xyz, np.ones((len(xyz), 1))), 1) @ p2.T
    depth = uvw[:, 2]
    u, v = uvw[:, 0] / depth, uvw[:, 1] / depth
    inside = (depth > 0.5) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    return u, v, depth, inside


def save_figure(path, img, prob, depth, u, v, gt_depth, in_car, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seg = COLORS[prob.argmax(0).numpy()]
    if seg.shape[:2] != img.shape[:2]:
        seg = np.array(Image.fromarray(seg).resize(img.shape[1::-1], Image.NEAREST))
        depth = F.interpolate(depth[None, None], size=img.shape[:2], mode='bilinear', align_corners=False)[0, 0]
    fig, ax = plt.subplots(4, 1, figsize=(12, 14))
    ax[0].imshow(img); ax[0].scatter(u[in_car], v[in_car], s=1, c='lime'); ax[0].set_title(f'{title}: image, '
                                                                                         'LiDAR points in car boxes')
    ax[1].imshow((0.5 * img + 0.5 * seg).astype(np.uint8)); ax[1].set_title('part 1 segmentation')
    kw = dict(cmap='turbo', vmin=0, vmax=60)
    ax[2].imshow(depth.numpy(), **kw); ax[2].set_title('part 1 depth (m)')
    ax[3].imshow(img); sc = ax[3].scatter(u, v, c=gt_depth, s=1, **kw); ax[3].set_title('LiDAR depth (m)')
    fig.colorbar(sc, ax=ax[2:], fraction=0.02)
    for a in ax:
        a.axis('off')
    fig.savefig(path, dpi=80, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--part1_root', default=os.path.join(HERE, '../../../AI_in_industry/part_1'))
    p.add_argument('--kitti', default=os.path.expandvars('$SCRATCH/stage2/kitti/training'))
    p.add_argument('--h5', default=os.path.expandvars('$SCRATCH/stage2/data/project2_minival.h5'))
    p.add_argument('--out', default=os.path.expandvars('$SCRATCH/stage2/part1_on_kitti'))
    p.add_argument('--max_frames', type=int, default=0)
    p.add_argument('--n_figures', type=int, default=8)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    model, depth_metrics = load_model(args.ckpt, os.path.abspath(args.part1_root), device)
    run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.ckpt))))
    out_dir = os.path.join(args.out, run)
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)

    hf = h5py.File(args.h5, 'r')
    frames = sorted(hf.keys())[:args.max_frames or None]
    variants = ['native', 'focal_matched']
    seg = {v: {'car_points': 0, 'car_as_car': 0, 'car_as_vehicle': 0, 'car_pcar_sum': 0.0,
               'car_class_hist': np.zeros(len(CLASSES)), 'bg_points': 0, 'bg_as_car': 0} for v in variants}
    dep = {k: [] for k in ('native', 'native_focal_corrected', 'focal_matched')}
    car_dep = {k: [] for k in dep}

    for i, frame in enumerate(frames):
        img = np.array(Image.open(os.path.join(args.kitti, 'image_2', f'{frame}.png')).convert('RGB'))
        p2 = read_p2(os.path.join(args.kitti, 'calib', f'{frame}.txt'))
        xyz = hf[frame]['xyz'][()].astype(np.float64)
        u, v, gt, inside = project(xyz, p2, img.shape[1], img.shape[0])
        u, v, gt, xyz = u[inside], v[inside], gt[inside], xyz[inside]
        boxes = boxes_from_h5(hf[frame]['target'][()])
        in_car = points_in_boxes(xyz, boxes).any(0) if len(boxes) else np.zeros(len(xyz), bool)
        scale_focal = SYNSCAPES_FX / p2[0, 0]

        for variant, scale in (('native', 1.0), ('focal_matched', scale_focal)):
            prob, depth = predict(model, img, scale, device)
            col = np.clip(np.round(u * scale).astype(int), 0, prob.shape[2] - 1)
            row = np.clip(np.round(v * scale).astype(int), 0, prob.shape[1] - 1)
            pt_prob = prob[:, row, col].numpy()                              # (19,N) painted values
            pt_cls = pt_prob.argmax(0)
            pt_depth = depth[row, col].double()
            s = seg[variant]
            s['car_points'] += int(in_car.sum())
            s['car_as_car'] += int((pt_cls[in_car] == CAR).sum())
            s['car_as_vehicle'] += int(np.isin(pt_cls[in_car], VEHICLES).sum())
            s['car_pcar_sum'] += float(pt_prob[CAR, in_car].sum())
            s['car_class_hist'] += np.bincount(pt_cls[in_car], minlength=len(CLASSES))
            s['bg_points'] += int((~in_car).sum())
            s['bg_as_car'] += int((pt_cls[~in_car] == CAR).sum())
            gt_t = torch.from_numpy(gt)
            preds = {variant: pt_depth}
            if variant == 'native':
                preds['native_focal_corrected'] = pt_depth / scale_focal
            for k, d in preds.items():
                m, ok = depth_metrics(d[None], gt_t[None])
                if ok:
                    dep[k].append({n: float(x) for n, x in m.items()})
                if in_car.any():
                    m, ok = depth_metrics(d[in_car][None], gt_t[in_car][None])
                    if ok:
                        car_dep[k].append({n: float(x) for n, x in m.items()})
            if i < args.n_figures:
                save_figure(os.path.join(out_dir, 'figures', f'{frame}_{variant}.png'), img, prob, depth,
                            u, v, gt, in_car, f'{frame} ({variant}, x{scale:.2f})')
        if (i + 1) % 25 == 0:
            print(f'{i + 1}/{len(frames)} frames', flush=True)

    def mean(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}

    results = {'checkpoint': os.path.abspath(args.ckpt), 'h5': args.h5, 'frames': len(frames),
               'synscapes_fx': SYNSCAPES_FX, 'segmentation': {}, 'depth_all_points': {}, 'depth_car_points': {}}
    for variant, s in seg.items():
        n = max(s['car_points'], 1)
        results['segmentation'][variant] = {
            'car_points': s['car_points'],
            'car_points_called_car_%': 100 * s['car_as_car'] / n,
            'car_points_called_vehicle_%': 100 * s['car_as_vehicle'] / n,
            'car_points_mean_p_car': s['car_pcar_sum'] / n,
            'car_points_class_%': {c: 100 * h / n for c, h in zip(CLASSES, s['car_class_hist']) if h > 0},
            'other_points': s['bg_points'],
            'other_points_called_car_%': 100 * s['bg_as_car'] / max(s['bg_points'], 1)}
    for k in dep:
        results['depth_all_points'][k] = mean(dep[k])
        results['depth_car_points'][k] = mean(car_dep[k])
    json.dump(results, open(os.path.join(out_dir, 'results.json'), 'w'), indent=2)

    print(f'\n{len(frames)} frames, checkpoint {run}')
    print('\nsegmentation (LiDAR points inside labelled car boxes)')
    for variant, r in results['segmentation'].items():
        top = sorted(r['car_points_class_%'].items(), key=lambda t: -t[1])[:4]
        print(f'  {variant:14s} called car {r["car_points_called_car_%"]:5.1f}%  vehicle '
              f'{r["car_points_called_vehicle_%"]:5.1f}%  mean P(car) {r["car_points_mean_p_car"]:.2f}  | '
              f'other points called car {r["other_points_called_car_%"]:4.1f}%  | top: '
              + ', '.join(f'{c} {x:.0f}%' for c, x in top))
    print('\ndepth vs LiDAR (mean over frames)      si_log_rmse   abs_rel   rmse(m)   delta1(%)')
    for name, block in (('all points', results['depth_all_points']), ('car points', results['depth_car_points'])):
        for k, m in block.items():
            if m:
                print(f'  {name:10s} {k:24s} {m["si_log_rmse"]:9.2f} {m["rel"]:9.3f} {m["rmse"]:9.2f} '
                      f'{m["delta1"]:9.1f}')
    print(f'\nresults and figures in {out_dir}')


if __name__ == '__main__':
    main()
