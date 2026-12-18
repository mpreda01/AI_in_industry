"""Input-resolution diagnosis (source/utils/resolution_diagnosis.py, source/scripts/diagnose_resolution.py)."""
import json
import os
from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F

from source.models import ModelDeepLabV3Plus
from source.models.model_adaptive_depth import ModelAdaptiveDepth
from source.models.model_parts import LatentsExtractor
from source.experiments import ExperimentMultiTask
from source.scripts.diagnose_resolution import main as diagnose
from source.scripts.train import main as train
from source.utils import resolution_diagnosis as rd
from source.utils.metrics import MetricsDepth

CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs')


def adaptive_cfg():
    return Namespace(model_encoder_name='resnet18', pretrained=False, num_bins=256, num_heads=8, expansion=2,
                     num_transformer_layers=1, latents_source='decoder', bin_values='widths', positional_embedding=True)


class PixelwiseNet(torch.nn.Module):
    """Depth depends only on the pixel itself, so tiling must not change the prediction."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, 1)

    def forward(self, x):
        return {'depth': self.conv(x).abs() + 1}


class TileMeanNet(torch.nn.Module):
    """Depth = mean of the input it sees, so each tile gets one constant value."""

    def forward(self, x):
        return {'depth': x.mean(dim=(1, 2, 3), keepdim=True).expand(-1, 1, *x.shape[2:]) + 0}


# --- tiles ----------------------------------------------------------------------------------------------------------

def test_tile_starts_on_the_validation_frame():
    assert rd.tile_starts(704, 256, 128) == [0, 128, 256, 384, 448]
    assert rd.tile_starts(1440, 256, 128) == [0, 128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1184]
    assert rd.tile_starts(256, 256, 128) == [0]
    assert rd.tile_starts(10, 4, 4) == [0, 4, 6]


@pytest.mark.parametrize('length, tile, stride', [(100, 7, 3), (64, 64, 1), (99, 32, 32), (1000, 256, 200)])
def test_tiles_cover_every_pixel_and_stay_inside(length, tile, stride):
    starts = rd.tile_starts(length, tile, stride)
    covered = set()
    for s in starts:
        assert 0 <= s <= length - tile
        covered.update(range(s, s + tile))
    assert covered == set(range(length))
    assert all(b - a <= stride for a, b in zip(starts, starts[1:]))


@pytest.mark.parametrize('length, tile, stride', [(100, 128, 64), (100, 32, 0), (100, 32, 33), (100, 0, 1)])
def test_tile_starts_rejects_bad_settings(length, tile, stride):
    with pytest.raises(ValueError):
        rd.tile_starts(length, tile, stride)


@pytest.mark.parametrize('tiles_per_forward', [1, 3, 64])
def test_tiled_prediction_equals_full_for_a_pixelwise_model(tiles_per_forward):
    torch.manual_seed(0)
    net = PixelwiseNet()
    rgb = torch.randn(2, 3, 48, 80)
    full = rd.predict_full(net, rgb)['depth']
    tiled = rd.predict_tiled(net, rgb, tile=32, stride=12, tiles_per_forward=tiles_per_forward)['depth']
    assert tiled.shape == full.shape
    torch.testing.assert_close(tiled, full)


def test_tiled_prediction_averages_overlapping_tiles():
    torch.manual_seed(0)
    rgb = torch.randn(2, 3, 8, 12)
    tiled = rd.predict_tiled(TileMeanNet(), rgb, tile=8, stride=2)['depth']  # x starts 0, 2, 4
    means = [rgb[:, :, :, x:x + 8].mean(dim=(1, 2, 3)) for x in (0, 2, 4)]
    torch.testing.assert_close(tiled[:, 0, 3, 1], means[0])                       # only the first tile
    torch.testing.assert_close(tiled[:, 0, 3, 3], (means[0] + means[1]) / 2)      # first two tiles
    torch.testing.assert_close(tiled[:, 0, 3, 5], sum(means) / 3)                 # all three
    torch.testing.assert_close(tiled[:, 0, 3, 11], means[2])                      # only the last


class PixelwiseTwoTaskNet(torch.nn.Module):
    """Depth and 5-class segmentation logits that depend only on the pixel itself."""

    def __init__(self):
        super().__init__()
        self.depth = torch.nn.Conv2d(3, 1, 1)
        self.semseg = torch.nn.Conv2d(3, 5, 1)

    def forward(self, x):
        return {'depth': self.depth(x).abs() + 1, 'semseg': [self.semseg(x) * 0, self.semseg(x)]}


@pytest.mark.parametrize('tiles_per_forward', [1, 7, 64])
def test_tiled_segmentation_logits_equal_full_for_a_pixelwise_model(tiles_per_forward):
    torch.manual_seed(0)
    net = PixelwiseTwoTaskNet()
    rgb = torch.randn(2, 3, 48, 80)
    full = rd.predict_full(net, rgb, ('depth', 'semseg'))
    tiled = rd.predict_tiled(net, rgb, 32, 12, ('depth', 'semseg'), tiles_per_forward=tiles_per_forward)
    assert tiled['semseg'].shape == (2, 5, 48, 80) and tiled['depth'].shape == (2, 1, 48, 80)
    for task in ('depth', 'semseg'):
        torch.testing.assert_close(tiled[task], full[task])


def test_tiled_segmentation_averages_logits_where_tiles_overlap():
    class TileMeanLogits(torch.nn.Module):
        def forward(self, x):
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            return {'semseg': torch.cat([m, -m], dim=1).expand(-1, 2, *x.shape[2:]) + 0}
    torch.manual_seed(0)
    rgb = torch.randn(1, 3, 8, 12)
    tiled = rd.predict_tiled(TileMeanLogits(), rgb, 8, 2, ('semseg',))['semseg']  # x starts 0, 2, 4
    means = [rgb[:, :, :, x:x + 8].mean() for x in (0, 2, 4)]
    torch.testing.assert_close(tiled[0, 0, 3, 3], (means[0] + means[1]) / 2)
    torch.testing.assert_close(tiled[0, 1, 3, 5], -sum(means) / 3)


def test_evaluate_rejects_bad_task_settings():
    for tasks, mode in ((('semseg',), 'full_areapool'), (('depth', 'semseg'), 'full_areapool'), (('normals',), 'full'),
                        ((), 'full')):
        with pytest.raises(ValueError):
            rd.evaluate(PixelwiseTwoTaskNet(), [], {}, tasks, mode, 4, 2, 'cpu')


def test_final_depth_takes_the_last_deep_supervision_output():
    a, b = torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)
    assert rd.final_depth({'depth': [a, b]}) is b
    assert rd.final_depth({'depth': a}) is a


# --- area-pooled latents --------------------------------------------------------------------------------------------

def test_area_latents_keep_the_latent_order_of_the_original():
    x = torch.randn(2, 5, 16, 16)  # grid size = input size: both extractors return the input
    torch.testing.assert_close(rd.AreaLatentsExtractor(16)(x), LatentsExtractor(256)(x))


@pytest.mark.parametrize('h, w', [(64, 64), (176, 360), (17, 40)])
def test_area_latents_average_the_whole_area(h, w):
    x = torch.randn(2, 5, h, w)
    out = rd.AreaLatentsExtractor(16)(x)
    assert out.shape == (2, 256, 5)
    torch.testing.assert_close(out, F.adaptive_avg_pool2d(x, 16).permute(0, 2, 3, 1).reshape(2, 256, 5))
    if h % 16 == 0 and w % 16 == 0:
        torch.testing.assert_close(out, F.avg_pool2d(x, (h // 16, w // 16)).permute(0, 2, 3, 1).reshape(2, 256, 5))


def test_area_pooled_latents_swaps_and_restores():
    torch.manual_seed(0)
    net = ModelAdaptiveDepth(adaptive_cfg(), {'depth': 1}).eval()
    original = net.latents_extractor
    keys = set(net.state_dict())
    x = torch.randn(1, 3, 128, 256)  # features 32x64: bilinear and area grids differ
    with torch.no_grad():
        before = net(x)['depth']
        with rd.area_pooled_latents(net):
            assert isinstance(net.latents_extractor, rd.AreaLatentsExtractor)
            pooled = net(x)['depth']
        after = net(x)['depth']
    assert net.latents_extractor is original and set(net.state_dict()) == keys
    torch.testing.assert_close(after, before)
    assert not torch.allclose(pooled, before)
    with pytest.raises(RuntimeError):
        with rd.area_pooled_latents(net):
            raise RuntimeError('inside')
    assert net.latents_extractor is original


def test_modes_per_model():
    adaptive = ModelAdaptiveDepth(adaptive_cfg(), {'depth': 1})
    deeplab = ModelDeepLabV3Plus(Namespace(model_encoder_name='resnet18', pretrained=False, aspp=True,
                                           decoder_skip=True), {'depth': 1})
    assert rd.supported_modes(adaptive) == ['full', 'tiled', 'full_areapool']
    assert rd.supported_modes(deeplab) == ['full', 'tiled']
    with pytest.raises(ValueError):
        with rd.area_pooled_latents(deeplab):
            pass


def test_evaluate_depth_rejects_unknown_mode():
    with pytest.raises(ValueError):
        rd.evaluate_depth(PixelwiseNet(), [], MetricsDepth(), 'crop', 4, 2, 'cpu')


# --- logged metrics -------------------------------------------------------------------------------------------------

def test_checkpoint_epoch():
    assert rd.checkpoint_epoch('/r/checkpoints/best-epoch09.ckpt') == 9
    assert rd.checkpoint_epoch('/r/checkpoints/best-epoch49.ckpt') == 49
    assert rd.checkpoint_epoch('/r/checkpoints/last-epoch49.ckpt') == 49
    assert rd.checkpoint_epoch('/r/checkpoints/epoch05.ckpt') == 5
    for bad in ('/r/checkpoints/last.ckpt', '/r/checkpoints/best-epoch9x.ckpt', '/r/checkpoints/epoch=3.ckpt',
                '/r/checkpoints/last-epoch.ckpt'):
        with pytest.raises(ValueError):
            rd.checkpoint_epoch(bad)


def test_logged_depth_metrics_reads_the_validation_row_of_the_epoch(tmp_path):
    folder = tmp_path / 'csv' / 'version_0'
    folder.mkdir(parents=True)
    (folder / 'metrics.csv').write_text(
        'epoch,step,loss_train/depth,metrics_task_depth/si_log_rmse,metrics_task_depth/mae\n'
        '0,49,0.5,,\n0,311,,30.5,6.0\n1,361,0.4,,\n1,623,,25.25,5.5\n')
    assert rd.logged_depth_metrics(str(tmp_path), 1) == {'si_log_rmse': 25.25, 'mae': 5.5}
    assert rd.logged_depth_metrics(str(tmp_path), 0) == {'si_log_rmse': 30.5, 'mae': 6.0}
    with pytest.raises(ValueError):
        rd.logged_depth_metrics(str(tmp_path), 2)
    assert rd.compare_to_logged({'si_log_rmse': 26.0, 'delta1': 1.0}, {'si_log_rmse': 25.25, 'mae': 5.5}) == \
        {'si_log_rmse': 0.75}


# --- end to end on a tiny trained run --------------------------------------------------------------------------------

def tiny_run(tiny_dataset, tmp_path, config, *extra):
    return train([
        '--config', os.path.join(CONFIGS, config),
        f'paths.dataset_root={tiny_dataset}', f'paths.output_dir={tmp_path / "out"}',
        'data.workers=0', 'data.workers_validation=0', 'data.batch_size_validation=2',
        'optimization.batch_size=4', 'optimization.num_epochs=2', 'optimization.optimizer_lr=0.001',
        'augmentation.aug_input_crop_size=64', 'trainer.accelerator=cpu', 'trainer.devices=1',
        'trainer.log_every_n_steps=1', 'trainer.test_after_fit=false', 'wandb.mode=disabled', *extra])


def best_checkpoint(run_dir):
    with open(os.path.join(run_dir, 'final_metrics.json')) as f:
        return json.load(f)['best_model_path']


def test_diagnosis_of_an_adaptive_run(tiny_dataset, tmp_path, cpu_only, monkeypatch):
    run_dir = tiny_run(tiny_dataset, tmp_path, 'adaptive_depth.yaml', 'model.num_transformer_layers=1')
    checkpoint = best_checkpoint(run_dir)
    before = sorted(os.listdir(run_dir))
    out = str(tmp_path / 'diag.json')
    diagnose(['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', out])
    with open(out) as f:
        result = json.load(f)
    assert sorted(os.listdir(run_dir)) == before  # the run directory is only read
    assert list(result['modes']) == ['full', 'tiled', 'full_areapool']
    assert result['tile'] == 64 and result['stride'] == 32 and result['num_val_images'] == 4
    assert result['checkpoint_epoch'] == rd.checkpoint_epoch(checkpoint)
    for mode in result['modes'].values():
        assert mode['num_images'] == 4 and mode['images_with_valid_depth'] == 4
        assert set(mode['metrics']) >= {'si_log_rmse', 'delta1', 'mae'}
    # full mode reproduces what validation logged for the checkpoint
    for name, diff in result['modes']['full']['minus_logged'].items():
        assert abs(diff) < 1e-4 * max(1.0, abs(result['logged_at_checkpoint_epoch'][name])), name
    assert result['modes']['tiled']['metrics'] != result['modes']['full']['metrics']
    assert result['modes']['full_areapool']['metrics'] != result['modes']['full']['metrics']

    limited = str(tmp_path / 'limited.json')
    diagnose(['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', limited, '--modes', 'full',
              '--limit-batches', '1'])
    with open(limited) as f:
        assert json.load(f)['modes']['full']['num_images'] == 2  # one validation batch of 2

    def no_evaluation(*args, **kwargs):
        raise AssertionError('evaluation started')
    with monkeypatch.context() as m:
        m.setattr(rd, 'evaluate_depth', no_evaluation)
        with pytest.raises(FileExistsError):  # refused before any evaluation
            diagnose(['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', out])
    one = str(tmp_path / 'one.json')
    diagnose(['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', one, '--modes', 'tiled',
              '--tile', '128', '--stride', '64'])
    with open(one) as f:
        result = json.load(f)
    assert list(result['modes']) == ['tiled'] and result['tile'] == 128


def test_diagnosis_of_a_deeplab_run(tiny_dataset, tmp_path, cpu_only):
    run_dir = tiny_run(tiny_dataset, tmp_path, 'baseline_depth.yaml')
    checkpoint = best_checkpoint(run_dir)
    out = str(tmp_path / 'diag.json')
    with pytest.raises(ValueError, match='not supported'):
        diagnose(['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', out, '--modes', 'full_areapool'])
    diagnose(['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', out])
    with open(out) as f:
        result = json.load(f)
    assert list(result['modes']) == ['full', 'tiled']
    for name, diff in result['modes']['full']['minus_logged'].items():
        assert abs(diff) < 1e-4 * max(1.0, abs(result['logged_at_checkpoint_epoch'][name])), name


def test_diagnosis_refusals(tiny_dataset, tmp_path, cpu_only):
    run_dir = tiny_run(tiny_dataset, tmp_path, 'baseline_depth.yaml', 'optimization.num_epochs=1')
    checkpoint = best_checkpoint(run_dir)
    out = str(tmp_path / 'diag.json')
    other = tmp_path / 'elsewhere' / os.path.basename(checkpoint)
    other.parent.mkdir()
    other.write_bytes(open(checkpoint, 'rb').read())
    cases = [
        (['--run-dir', os.path.relpath(run_dir), '--checkpoint', checkpoint, '--out', out], 'absolute'),
        (['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', 'diag.json'], 'absolute'),
        (['--run-dir', run_dir, '--checkpoint', str(other), '--out', out], 'checkpoints'),
        (['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', str(tmp_path / 'missing' / 'd.json')],
         'output folder'),
    ]
    for argv, message in cases:
        with pytest.raises((ValueError, FileNotFoundError), match=message):
            diagnose(argv)
    assert not os.path.exists(out)

    semseg_dir = tiny_run(tiny_dataset, tmp_path, 'baseline_semseg.yaml', 'optimization.num_epochs=1')
    with pytest.raises(ValueError, match='not in the run'):
        diagnose(['--run-dir', semseg_dir, '--checkpoint', best_checkpoint(semseg_dir), '--out', out,
                  '--tasks', 'depth'])
    with pytest.raises(ValueError, match='not supported'):
        diagnose(['--run-dir', run_dir, '--checkpoint', checkpoint, '--out', out, '--tasks', 'depth',
                  '--modes', 'full_areapool'])


def test_diagnosis_of_variant_b_on_latest_and_periodic_checkpoints(tiny_dataset, tmp_path, cpu_only):
    run_dir = tiny_run(tiny_dataset, tmp_path, 'adaptive_depth_handout.yaml', 'model.num_transformer_layers=1',
                       'trainer.checkpoint_every_n_epochs=1')
    ckpt = os.path.join(run_dir, 'checkpoints')
    assert {'epoch00.ckpt', 'epoch01.ckpt', 'last-epoch01.ckpt'} <= set(os.listdir(ckpt))
    for name, epoch in (('epoch00.ckpt', 0), ('epoch01.ckpt', 1), ('last-epoch01.ckpt', 1)):
        out = str(tmp_path / f'{name}.json')
        diagnose(['--run-dir', run_dir, '--checkpoint', os.path.join(ckpt, name), '--out', out])
        with open(out) as f:
            result = json.load(f)
        assert result['checkpoint_epoch'] == epoch
        assert list(result['modes']) == ['full', 'tiled', 'full_areapool']
        for metric, diff in result['modes']['full']['minus_logged'].items():  # full = logged at that epoch
            assert abs(diff) < 1e-4 * max(1.0, abs(result['logged_at_checkpoint_epoch'][metric])), (name, metric)


def test_diagnosis_of_a_run_made_before_the_later_config_keys(tiny_dataset, tmp_path, cpu_only):
    """Runs trained before model.latents_source / bin_values / positional_embedding and
    trainer.checkpoint_every_n_epochs existed (all runs up to 2c7c1e4) are evaluated with the first-round values."""
    import yaml
    run_dir = tiny_run(tiny_dataset, tmp_path, 'adaptive_depth.yaml', 'model.num_transformer_layers=1')
    path = os.path.join(run_dir, 'config.yaml')
    with open(path) as f:
        raw = yaml.safe_load(f)
    for section, key in (('model', 'latents_source'), ('model', 'bin_values'), ('model', 'positional_embedding'),
                         ('trainer', 'checkpoint_every_n_epochs')):
        del raw[section][key]
    with open(path, 'w') as f:
        yaml.safe_dump(raw, f)
    out = str(tmp_path / 'old.json')
    diagnose(['--run-dir', run_dir, '--checkpoint', best_checkpoint(run_dir), '--out', out, '--modes', 'full'])
    with open(out) as f:
        result = json.load(f)
    for metric, diff in result['modes']['full']['minus_logged'].items():
        assert abs(diff) < 1e-4 * max(1.0, abs(result['logged_at_checkpoint_epoch'][metric])), metric


def assert_reproduces_logged(minus_logged, logged):
    assert minus_logged and set(minus_logged) == set(logged)  # every logged metric compared (class names with '_')
    for metric, diff in minus_logged.items():
        assert abs(diff) < 1e-4 * max(1.0, abs(logged[metric])), metric


def test_diagnosis_of_a_segmentation_run(tiny_dataset, tmp_path, cpu_only):
    run_dir = tiny_run(tiny_dataset, tmp_path, 'baseline_semseg.yaml')
    out = str(tmp_path / 'semseg.json')
    diagnose(['--run-dir', run_dir, '--checkpoint', best_checkpoint(run_dir), '--out', out])
    with open(out) as f:
        result = json.load(f)
    assert result['tasks'] == ['semseg'] and list(result['modes']) == ['full', 'tiled']
    assert 'logged_at_checkpoint_epoch' not in result
    for mode in result['modes'].values():
        assert 'metrics' not in mode and 'mean_iou' in mode['semseg_metrics']
    assert_reproduces_logged(result['modes']['full']['semseg_minus_logged'], result['semseg_logged_at_checkpoint_epoch'])


@pytest.mark.parametrize('config', ['joint.yaml', 'branched.yaml'])
def test_diagnosis_of_a_two_task_run_measures_both_tasks(tiny_dataset, tmp_path, cpu_only, config):
    run_dir = tiny_run(tiny_dataset, tmp_path, config)
    out = str(tmp_path / 'joint.json')
    diagnose(['--run-dir', run_dir, '--checkpoint', best_checkpoint(run_dir), '--out', out])
    with open(out) as f:
        result = json.load(f)
    assert result['tasks'] == ['depth', 'semseg'] and list(result['modes']) == ['full', 'tiled']
    full = result['modes']['full']
    assert_reproduces_logged(full['minus_logged'], result['logged_at_checkpoint_epoch'])
    assert_reproduces_logged(full['semseg_minus_logged'], result['semseg_logged_at_checkpoint_epoch'])
    assert 'si_log_rmse' in result['modes']['tiled']['metrics'] and 'mean_iou' in result['modes']['tiled']['semseg_metrics']
    only_depth = str(tmp_path / 'depth.json')
    diagnose(['--run-dir', run_dir, '--checkpoint', best_checkpoint(run_dir), '--out', only_depth, '--tasks', 'depth'])
    with open(only_depth) as f:
        result = json.load(f)
    assert result['tasks'] == ['depth'] and 'semseg_metrics' not in result['modes']['tiled']


def test_existing_test_results_finds_only_test_evaluations_of_the_same_checkpoint(tmp_path):
    run, ckpt = '/r/run_seed42_20261201-000000', '/r/run_seed42_20261201-000000/checkpoints/last-epoch49.ckpt'
    files = {
        'old_val.json': {'run_dir': run, 'checkpoint': ckpt, 'modes': {}},          # before the split key: validation
        'val.json': {'split': 'val', 'run_dir': run, 'checkpoint': ckpt},
        'test.json': {'split': 'test', 'run_dir': run + '/', 'checkpoint': ckpt},   # path compared normalized
        'test_other_ckpt.json': {'split': 'test', 'run_dir': run, 'checkpoint': ckpt.replace('49', '44')},
        'test_other_run.json': {'split': 'test', 'run_dir': run + 'x', 'checkpoint': ckpt},
        'list.json': [1, 2],
    }
    for name, content in files.items():
        (tmp_path / name).write_text(json.dumps(content))
    (tmp_path / 'broken.json').write_text('{')
    (tmp_path / 'test.txt').write_text(json.dumps(files['test.json']))
    assert rd.existing_test_results(str(tmp_path), run, ckpt) == ['test.json']


def test_diagnosis_on_the_test_split(tiny_dataset, tmp_path, cpu_only, monkeypatch):
    run_dir = tiny_run(tiny_dataset, tmp_path, 'joint.yaml', 'trainer.checkpoint_every_n_epochs=1')
    latest = os.path.join(run_dir, 'checkpoints', 'last-epoch01.ckpt')
    first = os.path.join(run_dir, 'checkpoints', 'epoch00.ckpt')
    out_dir = tmp_path / 'diagnostics'
    out_dir.mkdir()
    # a validation evaluation of the checkpoint does not block its test evaluation
    diagnose(['--run-dir', run_dir, '--checkpoint', latest, '--out', str(out_dir / 'val.json')])
    out = str(out_dir / 'test.json')
    diagnose(['--run-dir', run_dir, '--checkpoint', latest, '--out', out, '--split', 'test'])
    with open(out) as f:
        result = json.load(f)
    with open(out_dir / 'val.json') as f:
        val = json.load(f)
    assert result['split'] == 'test' and val['split'] == 'val'
    assert result['num_images'] == 2 and val['num_images'] == val['num_val_images'] == 4  # test split: 2 images
    assert not {'num_val_images', 'logged_at_checkpoint_epoch', 'semseg_logged_at_checkpoint_epoch'} & set(result)
    assert list(result['modes']) == ['full', 'tiled']
    for mode in result['modes'].values():
        assert mode['num_images'] == 2
        assert set(mode['metrics']) >= {'si_log_rmse', 'delta1', 'mae'} and 'mean_iou' in mode['semseg_metrics']
        assert 'minus_logged' not in mode and 'semseg_minus_logged' not in mode
    assert result['modes']['full']['metrics'] != val['modes']['full']['metrics']

    def no_evaluation(*args, **kwargs):
        raise AssertionError('evaluation started')
    os.rename(out, out_dir / 'renamed.json')  # found by content, not by name
    with monkeypatch.context() as m:
        m.setattr(rd, 'evaluate', no_evaluation)
        m.setattr(ExperimentMultiTask, 'load_from_checkpoint', no_evaluation)
        with pytest.raises(FileExistsError, match='already evaluated'):
            diagnose(['--run-dir', run_dir, '--checkpoint', latest, '--out', str(out_dir / 'again.json'),
                      '--split', 'test'])
        with pytest.raises(ValueError, match='limit-batches'):
            diagnose(['--run-dir', run_dir, '--checkpoint', first, '--out', str(out_dir / 'limited.json'),
                      '--split', 'test', '--limit-batches', '1'])
    assert not (out_dir / 'again.json').exists() and not (out_dir / 'limited.json').exists()
    # another checkpoint of the same run, and validation of the evaluated one, are still allowed
    diagnose(['--run-dir', run_dir, '--checkpoint', first, '--out', str(out_dir / 'test_first.json'),
              '--split', 'test', '--modes', 'full'])
    diagnose(['--run-dir', run_dir, '--checkpoint', latest, '--out', str(out_dir / 'val2.json'), '--modes', 'full'])
    with pytest.raises(SystemExit):
        diagnose(['--run-dir', run_dir, '--checkpoint', first, '--out', str(out_dir / 'x.json'), '--split', 'train'])
