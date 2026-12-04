import copy
import glob
import os

import pytest
import yaml

from source.utils.config import (KEYS_ADDED_LATER, build_config, build_run_config, config_to_nested,
                                 parse_overrides, load_config)

PART1_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE_CONFIG = os.path.join(PART1_DIR, 'config.yaml')
EXPERIMENT_CONFIGS = sorted(glob.glob(os.path.join(PART1_DIR, 'configs', '*.yaml')))
# Fixed base for the tests: a versioned experiment file whose model and tasks do not change.
BASE_CONFIG = os.path.join(PART1_DIR, 'configs', 'joint.yaml')

# Keys that define an experiment; every other key must be identical across the experiment configs.
EXPERIMENT_DEFINING_KEYS = {'name', 'tasks', 'model_name', 'trainer_checkpoint_monitor', 'trainer_checkpoint_mode',
                            'wandb_group', 'latents_source', 'bin_values'}


def _read(path):
    with open(path) as f:
        return yaml.safe_load(f)


@pytest.fixture()
def raw(tmp_path):
    raw = _read(BASE_CONFIG)
    raw['paths'] = {'dataset_root': str(tmp_path / 'data'), 'output_dir': str(tmp_path / 'out')}
    return raw


def test_experiment_configs_exist():
    names = {os.path.splitext(os.path.basename(p))[0] for p in EXPERIMENT_CONFIGS}
    assert {'baseline_semseg', 'baseline_depth', 'joint', 'branched', 'adaptive_depth', 'adaptive_depth_handout'} <= names


@pytest.mark.parametrize('path', [REFERENCE_CONFIG] + EXPERIMENT_CONFIGS, ids=os.path.basename)
def test_repo_configs_are_valid_with_absolute_paths(path):
    cfg = build_config(_read(path))
    assert os.path.isabs(cfg.dataset_root) and os.path.isabs(cfg.output_dir)
    assert set(cfg.tasks) <= {'semseg', 'depth'} and isinstance(cfg.optimizer_lr, float)


@pytest.mark.parametrize('path', EXPERIMENT_CONFIGS, ids=os.path.basename)
def test_experiment_name_matches_file_name(path):
    # the run directory is named after experiment.name: it must identify the config file
    assert build_config(_read(path)).name == os.path.splitext(os.path.basename(path))[0]


def test_experiment_configs_share_the_same_setup():
    """Compared runs may differ only in the keys that define the experiment (no hidden confounders)."""
    base = vars(build_config(_read(BASE_CONFIG)))
    for path in [REFERENCE_CONFIG] + EXPERIMENT_CONFIGS:
        other = vars(build_config(_read(path)))
        differing = {k for k in base if base[k] != other[k]}
        assert differing <= EXPERIMENT_DEFINING_KEYS, (os.path.basename(path), differing - EXPERIMENT_DEFINING_KEYS)


def test_config_is_flattened(raw, tmp_path):
    cfg = build_config(raw)
    assert cfg.wandb_mode in ('online', 'offline', 'disabled') and hasattr(cfg, 'trainer_accelerator')
    assert cfg.dataset_root == str(tmp_path / 'data')
    assert cfg.output_dir == str(tmp_path / 'out')


def test_roundtrip_nested(raw):
    cfg = build_config(raw)
    nested = config_to_nested(cfg)
    assert set(nested) == set(raw)
    assert build_config(copy.deepcopy(nested)).__dict__ == cfg.__dict__


def test_overrides_dotted_and_bare_key(raw):
    # tasks=[semseg] must be paired with a semseg-compatible monitor, whatever the repo file currently monitors
    cfg = build_config(raw, parse_overrides([
        'optimization.optimizer_lr=1e-3', 'tasks=[semseg]', 'depth_loss=l2',
        'trainer.checkpoint_monitor=metrics_task_semseg/mean_iou', 'trainer.checkpoint_mode=max']))
    assert cfg.optimizer_lr == 1e-3
    assert cfg.tasks == ['semseg']
    assert cfg.depth_loss == 'l2'


@pytest.mark.parametrize('overrides', [
    ['optimization.nope=1'],              # unknown key
    ['nope.optimizer_lr=1'],              # unknown section
    ['optimization.optimizer=rmsprop'],   # not a valid choice
    ['optimization.batch_size=abc'],      # wrong type
    ['optimization.batch_size=true'],     # bool is not an int
    ['experiment.tasks=[flow]'],          # unknown task
    ['experiment.tasks=[]'],              # no task
    # adaptive_depth only supports tasks=[depth], regardless of what the repo file currently trains
    ['experiment.tasks=[semseg, depth]', 'model.model_name=adaptive_depth'],
])
def test_invalid_config_is_rejected(raw, overrides):
    with pytest.raises((KeyError, ValueError, TypeError)):
        build_config(raw, parse_overrides(overrides))


def test_missing_key_is_rejected(raw):
    del raw['optimization']['optimizer_lr']
    with pytest.raises(KeyError, match='optimizer_lr'):
        build_config(raw)


def test_environment_variables_are_expanded(raw, monkeypatch, tmp_path):
    monkeypatch.setenv('DATASET_ROOT', str(tmp_path / 'from_env'))
    raw['paths']['dataset_root'] = '${DATASET_ROOT}'
    assert build_config(raw).dataset_root == str(tmp_path / 'from_env')


def test_unset_environment_variable_is_an_error(raw, monkeypatch):
    monkeypatch.delenv('DATASET_ROOT', raising=False)
    raw['paths']['dataset_root'] = '${DATASET_ROOT}'
    with pytest.raises(ValueError, match='DATASET_ROOT'):
        build_config(raw)


@pytest.mark.parametrize('override', [
    'paths.dataset_root=data',
    'paths.dataset_root=./data',
    'paths.output_dir=out',
    'paths.output_dir=~/out',             # '~' depends on HOME and is not expanded
    'experiment.resume=last.ckpt',
    'wandb.key_file=wandb.key',
])
def test_relative_paths_are_rejected(raw, override):
    key = override.split('=', 1)[0]
    with pytest.raises(ValueError, match=f'{key}.*absolute'):
        build_config(raw, parse_overrides([override]))


def test_environment_variable_with_a_relative_path_is_rejected(raw, monkeypatch):
    monkeypatch.setenv('DATASET_ROOT', 'relative/data')
    raw['paths']['dataset_root'] = '${DATASET_ROOT}'
    with pytest.raises(ValueError, match='absolute'):
        build_config(raw)


def test_absolute_optional_paths_are_accepted_and_normalized(raw, tmp_path):
    cfg = build_config(raw, parse_overrides([
        f'experiment.resume={tmp_path}/runs/../last.ckpt', f'wandb.key_file={tmp_path}/key']))
    assert cfg.resume == str(tmp_path / 'last.ckpt')
    assert cfg.wandb_key_file == str(tmp_path / 'key')


def test_load_config_from_command_line(raw, tmp_path):
    path = tmp_path / 'experiment.yaml'
    path.write_text(yaml.safe_dump(raw))
    cfg = load_config(['--config', str(path), 'experiment.seed=7'])
    assert cfg.seed == 7
    assert cfg.config_path == str(path)


def test_relative_config_file_path_is_rejected(raw, tmp_path, monkeypatch):
    (tmp_path / 'experiment.yaml').write_text(yaml.safe_dump(raw))
    monkeypatch.chdir(tmp_path)  # the relative path would resolve here: it must still be refused
    with pytest.raises(ValueError, match='--config.*absolute'):
        load_config(['--config', 'experiment.yaml'])


def test_checkpoint_monitor_must_belong_to_a_trained_task(raw):
    overrides = parse_overrides([
        'experiment.tasks=[semseg, depth]', 'trainer.checkpoint_monitor=metrics_task_semseg/mean_iou',
        'trainer.checkpoint_mode=max'])
    build_config(raw, overrides)  # semseg is trained: fine
    with pytest.raises(ValueError, match='checkpoint_monitor'):
        build_config(raw, overrides + parse_overrides(['experiment.tasks=[depth]']))


def test_checkpoint_mode_must_match_the_monitor_direction(raw):
    """Regression test: monitoring an error metric (e.g. si_log_rmse) with mode='max' silently keeps the
    WORST checkpoint instead of the best, because it looks for the highest value of a "lower is better" metric."""
    base = ['experiment.tasks=[semseg, depth]']

    # si_log_rmse is lower-is-better
    with pytest.raises(ValueError, match='checkpoint_mode'):
        build_config(raw, parse_overrides(base + [
            'trainer.checkpoint_monitor=metrics_task_depth/si_log_rmse', 'trainer.checkpoint_mode=max']))
    build_config(raw, parse_overrides(base + [
        'trainer.checkpoint_monitor=metrics_task_depth/si_log_rmse', 'trainer.checkpoint_mode=min']))

    # mean_iou is higher-is-better
    with pytest.raises(ValueError, match='checkpoint_mode'):
        build_config(raw, parse_overrides(base + [
            'trainer.checkpoint_monitor=metrics_task_semseg/mean_iou', 'trainer.checkpoint_mode=min']))
    build_config(raw, parse_overrides(base + [
        'trainer.checkpoint_monitor=metrics_task_semseg/mean_iou', 'trainer.checkpoint_mode=max']))

    # delta1 (depth) is also higher-is-better (fraction of pixels within a threshold)
    with pytest.raises(ValueError, match='checkpoint_mode'):
        build_config(raw, parse_overrides([
            'experiment.tasks=[depth]', 'trainer.checkpoint_monitor=metrics_task_depth/delta1',
            'trainer.checkpoint_mode=min']))

    # a metric whose direction is not known (not one of loss_*/metrics_*) is not checked
    build_config(raw, parse_overrides([
        'experiment.tasks=[semseg]', 'trainer.checkpoint_monitor=trainer/LR', 'trainer.checkpoint_mode=min']))


@pytest.mark.parametrize('value', [0, -1, True, 2.5, 'five'])
def test_checkpoint_every_n_epochs_rejects_bad_values(raw, value):
    raw['trainer']['checkpoint_every_n_epochs'] = value
    with pytest.raises((ValueError, TypeError)):
        build_config(raw)


@pytest.mark.parametrize('key, value', [('latents_source', 'encoder'), ('bin_values', 'centers'),
                                        ('positional_embedding', 'yes')])
def test_adaptive_variant_keys_are_validated(raw, key, value):
    raw['model'][key] = value
    with pytest.raises((ValueError, TypeError)):
        build_config(raw)


def test_run_config_of_older_runs_gets_the_first_round_values(raw):
    for section, key in KEYS_ADDED_LATER:
        del raw[section][key]
    with pytest.raises(KeyError):
        build_config(copy.deepcopy(raw))  # experiment files must still contain every key
    cfg = build_run_config(raw)
    assert (cfg.latents_source, cfg.bin_values, cfg.positional_embedding) == ('decoder', 'widths', True)
    assert cfg.trainer_checkpoint_every_n_epochs is None


def test_run_config_keeps_the_values_written_in_the_file(raw):
    raw['model']['latents_source'] = 'bottleneck'
    raw['trainer']['checkpoint_every_n_epochs'] = 5
    cfg = build_run_config(raw)
    assert cfg.latents_source == 'bottleneck' and cfg.trainer_checkpoint_every_n_epochs == 5
