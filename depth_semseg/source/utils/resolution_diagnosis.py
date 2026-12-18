"""
Input-resolution diagnosis of a trained model (step 5 of the ablation plan): depth and semantic segmentation.

The adaptive-bins model resizes its 1/4-resolution decoder features to a fixed sqrt(num_bins) x sqrt(num_bins) grid
(LatentsExtractor, bilinear, no antialiasing). On 256x256 training crops each grid cell summarizes a 4x4 area of
features; on full validation frames it samples a few points of a much larger, non-square area. The depth metrics of
one checkpoint are measured on the validation split in three modes (and the segmentation metrics of models
with a segmentation output, in the first two):

* ``full``: full frames, as in validation during training (must reproduce the logged metrics);
* ``tiled``: overlapping square tiles of the training-crop size, predicted separately; depth values and segmentation
  logits are averaged where tiles overlap, then the class is the arg max;
* ``full_areapool``: full frames with the latent grid area-averaged (adaptive average pooling) instead of bilinearly
  sampled; inference only, the weights are unchanged. Only for models with a LatentsExtractor.
"""
import contextlib
import csv
import json
import os
import re
import time

import torch
import torch.nn.functional as F

from source.models.model_parts import LatentsExtractor

MODES = ('full', 'tiled', 'full_areapool')
TASKS = ('depth', 'semseg')
CHECKPOINT_RE = re.compile(r'^(?:best-epoch|last-epoch|epoch)(\d+)\.ckpt$')  # best, latest, periodic
LOGGED_PREFIX = {'depth': 'metrics_task_depth/', 'semseg': 'metrics_task_semseg/'}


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


def final_output(outputs, task):
    """Final prediction of one task from a model output dict (the last one under deep supervision): depth
    (B, 1, H, W) or segmentation logits (B, C, H, W)."""
    out = outputs[task]
    return out[-1] if isinstance(out, list) else out


def final_depth(outputs):
    return final_output(outputs, 'depth')


def predict_full(net, rgb, tasks=('depth',)):
    """{task: final prediction} of the full input."""
    outputs = net(rgb)
    return {task: final_output(outputs, task) for task in tasks}


def predict_tiled(net, rgb, tile, stride, tasks=('depth',), tiles_per_forward=64):
    """{task: prediction} with each tile predicted separately; predictions (depth values, segmentation logits) are
    averaged where tiles overlap."""
    b, _, h, w = rgb.shape
    coords = [(y, x) for y in tile_starts(h, tile, stride) for x in tile_starts(w, tile, stride)]
    crops = torch.cat([rgb[:, :, y:y + tile, x:x + tile] for y, x in coords])  # tile-major: (len(coords) * b, ...)
    chunks = [predict_full(net, crops[i:i + tiles_per_forward], tasks)
              for i in range(0, crops.shape[0], tiles_per_forward)]
    count = rgb.new_zeros((1, 1, h, w))
    for y, x in coords:
        count[:, :, y:y + tile, x:x + tile] += 1
    result = {}
    for task in tasks:
        preds = torch.cat([chunk[task] for chunk in chunks])
        out = rgb.new_zeros((b, preds.shape[1], h, w))
        for k, (y, x) in enumerate(coords):
            out[:, :, y:y + tile, x:x + tile] += preds[k * b:(k + 1) * b]
        result[task] = out / count
    return result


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


def evaluate(net, loader, metrics, tasks, mode, tile, stride, device, limit_batches=None):
    """Metrics of ``net`` over ``loader`` in one mode, for each task in ``tasks``. ``metrics`` maps a task to its
    MetricsDepth / MetricsSemseg (reset here). Returns {task: summary, 'num_images', 'images_with_valid_depth' (with
    depth), 'seconds'}; segmentation summary keys use '_' for spaces, as in the training logs."""
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode}, expected one of {MODES}')
    unknown = [t for t in tasks if t not in TASKS]
    if unknown or not tasks:
        raise ValueError(f'tasks must be a non-empty subset of {TASKS}, got {tasks}')
    if mode == 'full_areapool' and tuple(tasks) != ('depth',):
        raise ValueError('full_areapool measures depth only')
    for task in tasks:
        metrics[task].reset()
    num_images = 0
    started = time.time()
    context = area_pooled_latents(net) if mode == 'full_areapool' else contextlib.nullcontext()
    with context, torch.no_grad():
        for i, batch in enumerate(loader):
            if limit_batches is not None and i >= limit_batches:
                break
            rgb = batch['rgb'].to(device)
            if mode == 'tiled':
                pred = predict_tiled(net, rgb, tile, stride, tasks)
            else:
                pred = predict_full(net, rgb, tasks)
            if 'depth' in tasks:
                metrics['depth'].update_batch(pred['depth'], batch['depth'].to(device).squeeze(1))
            if 'semseg' in tasks:
                metrics['semseg'].update_batch(pred['semseg'].argmax(dim=1), batch['semseg'].to(device).squeeze(1))
            num_images += rgb.shape[0]
    result = {'num_images': num_images, 'seconds': round(time.time() - started, 1)}
    if 'depth' in tasks:
        result['depth'] = {k: float(v) for k, v in metrics['depth'].get_metrics_summary().items()}
        result['images_with_valid_depth'] = metrics['depth'].counter
    if 'semseg' in tasks:
        result['semseg'] = {k.replace(' ', '_'): float(v)
                            for k, v in metrics['semseg'].get_metrics_summary().items()}
    return result


def evaluate_depth(net, loader, metrics, mode, tile, stride, device, limit_batches=None):
    """Depth metrics of ``net`` over ``loader`` in one mode. ``metrics`` is a MetricsDepth (reset here)."""
    res = evaluate(net, loader, {'depth': metrics}, ('depth',), mode, tile, stride, device, limit_batches)
    return {'metrics': res['depth'], 'num_images': res['num_images'],
            'images_with_valid_depth': res['images_with_valid_depth'], 'seconds': res['seconds']}


def checkpoint_epoch(checkpoint):
    match = CHECKPOINT_RE.match(os.path.basename(checkpoint))
    if not match:
        raise ValueError(f'not a best-epochNN.ckpt, last-epochNN.ckpt or epochNN.ckpt checkpoint: {checkpoint}')
    return int(match.group(1))


def logged_metrics(run_dir, epoch, task):
    """Validation metrics of ``task`` logged at ``epoch`` in <run_dir>/csv/version_0/metrics.csv (name without
    prefix)."""
    prefix = LOGGED_PREFIX[task]
    path = os.path.join(run_dir, 'csv', 'version_0', 'metrics.csv')
    logged = {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            if row.get('epoch') in (None, '') or int(float(row['epoch'])) != epoch:
                continue
            for key, value in row.items():
                if key.startswith(prefix) and value not in (None, ''):
                    logged[key[len(prefix):]] = float(value)
    if not logged:
        raise ValueError(f'no {task} validation metrics logged at epoch {epoch} in {path}')
    return logged


def logged_depth_metrics(run_dir, epoch):
    return logged_metrics(run_dir, epoch, 'depth')


def compare_to_logged(measured, logged):
    """measured - logged for every metric present in both."""
    return {k: measured[k] - logged[k] for k in sorted(measured) if k in logged}


SPLITS = ('val', 'test')


def existing_test_results(folder, run_dir, checkpoint):
    """JSON files in ``folder`` that already hold a test-split evaluation of ``checkpoint`` of ``run_dir``. The test
    split is evaluated once per checkpoint; files without a "split" key are validation results (written before the
    key existed)."""
    found = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.json'):
            continue
        try:
            with open(os.path.join(folder, name)) as f:
                result = json.load(f)
        except (OSError, ValueError):
            continue
        if (isinstance(result, dict) and result.get('split') == 'test'
                and os.path.normpath(str(result.get('run_dir'))) == os.path.normpath(run_dir)
                and os.path.normpath(str(result.get('checkpoint'))) == os.path.normpath(checkpoint)):
            found.append(name)
    return found
