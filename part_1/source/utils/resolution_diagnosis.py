"""
Input-resolution diagnosis of a trained depth model (step 5 of the ablation plan).

The adaptive-bins model resizes its 1/4-resolution decoder features to a fixed sqrt(num_bins) x sqrt(num_bins) grid
(LatentsExtractor, bilinear, no antialiasing). On 256x256 training crops each grid cell summarizes a 4x4 area of
features; on full validation frames it samples a few points of a much larger, non-square area. The depth metrics of
one checkpoint are measured on the validation split in three modes:

* ``full``: full frames, as in validation during training (must reproduce the logged metrics);
* ``tiled``: overlapping square tiles of the training-crop size, predicted separately and averaged where they overlap;
* ``full_areapool``: full frames with the latent grid area-averaged (adaptive average pooling) instead of bilinearly
  sampled; inference only, the weights are unchanged. Only for models with a LatentsExtractor.
"""
import contextlib
import csv
import os
import re
import time

import torch
import torch.nn.functional as F

from source.models.model_parts import LatentsExtractor

MODES = ('full', 'tiled', 'full_areapool')
CHECKPOINT_RE = re.compile(r'^(?:best-epoch|last-epoch|epoch)(\d+)\.ckpt$')  # best, latest, periodic
LOGGED_PREFIX = 'metrics_task_depth/'


def tile_starts(length, tile, stride):
    """Start offsets of tiles of size ``tile`` covering [0, length): every ``stride`` pixels, the last tile flush with
    the end."""
    if tile <= 0 or stride <= 0 or stride > tile:
        raise ValueError(f'need 0 < stride <= tile, got tile={tile}, stride={stride}')
    if length < tile:
        raise ValueError(f'tile {tile} larger than the input side {length}')
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def final_depth(outputs):
    """Final depth prediction (B, 1, H, W) of a model output dict (the last one under deep supervision)."""
    depth = outputs['depth']
    return depth[-1] if isinstance(depth, list) else depth


def predict_full(net, rgb):
    return final_depth(net(rgb))


def predict_tiled(net, rgb, tile, stride, tiles_per_forward=64):
    """Predict each tile separately and average the predictions where tiles overlap."""
    b, _, h, w = rgb.shape
    coords = [(y, x) for y in tile_starts(h, tile, stride) for x in tile_starts(w, tile, stride)]
    crops = torch.cat([rgb[:, :, y:y + tile, x:x + tile] for y, x in coords])  # tile-major: (len(coords) * b, ...)
    preds = torch.cat([predict_full(net, crops[i:i + tiles_per_forward])
                       for i in range(0, crops.shape[0], tiles_per_forward)])
    out = rgb.new_zeros((b, 1, h, w))
    count = rgb.new_zeros((1, 1, h, w))
    for k, (y, x) in enumerate(coords):
        out[:, :, y:y + tile, x:x + tile] += preds[k * b:(k + 1) * b]
        count[:, :, y:y + tile, x:x + tile] += 1
    return out / count


class AreaLatentsExtractor(torch.nn.Module):
    """LatentsExtractor with adaptive average pooling instead of bilinear resizing (no parameters)."""

    def __init__(self, edge):
        super().__init__()
        self.edge = edge

    def forward(self, x):
        b, c = x.shape[:2]
        pooled = F.adaptive_avg_pool2d(x, (self.edge, self.edge))
        return pooled.permute(0, 2, 3, 1).reshape(b, self.edge * self.edge, c)


def has_latents_extractor(net):
    return isinstance(getattr(net, 'latents_extractor', None), LatentsExtractor)


@contextlib.contextmanager
def area_pooled_latents(net):
    """Temporarily replace net.latents_extractor by AreaLatentsExtractor; restored on exit."""
    if not has_latents_extractor(net):
        raise ValueError(f'{type(net).__name__} has no LatentsExtractor')
    original = net.latents_extractor
    net.latents_extractor = AreaLatentsExtractor(original.edge)
    try:
        yield net
    finally:
        net.latents_extractor = original


def supported_modes(net):
    return [m for m in MODES if m != 'full_areapool' or has_latents_extractor(net)]


def evaluate_depth(net, loader, metrics, mode, tile, stride, device, limit_batches=None):
    """Depth metrics of ``net`` over ``loader`` in one mode. ``metrics`` is a MetricsDepth (reset here)."""
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode}, expected one of {MODES}')
    metrics.reset()
    num_images = 0
    started = time.time()
    context = area_pooled_latents(net) if mode == 'full_areapool' else contextlib.nullcontext()
    with context, torch.no_grad():
        for i, batch in enumerate(loader):
            if limit_batches is not None and i >= limit_batches:
                break
            rgb = batch['rgb'].to(device)
            target = batch['depth'].to(device).squeeze(1)
            if mode == 'tiled':
                pred = predict_tiled(net, rgb, tile, stride)
            else:
                pred = predict_full(net, rgb)
            metrics.update_batch(pred, target)
            num_images += rgb.shape[0]
    summary = {k: float(v) for k, v in metrics.get_metrics_summary().items()}
    return {'metrics': summary, 'num_images': num_images, 'images_with_valid_depth': metrics.counter,
            'seconds': round(time.time() - started, 1)}


def checkpoint_epoch(checkpoint):
    match = CHECKPOINT_RE.match(os.path.basename(checkpoint))
    if not match:
        raise ValueError(f'not a best-epochNN.ckpt, last-epochNN.ckpt or epochNN.ckpt checkpoint: {checkpoint}')
    return int(match.group(1))


def logged_depth_metrics(run_dir, epoch):
    """Depth validation metrics logged at ``epoch`` in <run_dir>/csv/version_0/metrics.csv (name without prefix)."""
    path = os.path.join(run_dir, 'csv', 'version_0', 'metrics.csv')
    logged = {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            if row.get('epoch') in (None, '') or int(float(row['epoch'])) != epoch:
                continue
            for key, value in row.items():
                if key.startswith(LOGGED_PREFIX) and value not in (None, ''):
                    logged[key[len(LOGGED_PREFIX):]] = float(value)
    if not logged:
        raise ValueError(f'no depth validation metrics logged at epoch {epoch} in {path}')
    return logged


def compare_to_logged(measured, logged):
    """measured - logged for every metric present in both."""
    return {k: measured[k] - logged[k] for k in sorted(measured) if k in logged}
