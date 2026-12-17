"""SILog depth loss (source/losses/si_log.py) and the depth-loss choice (loss.depth_loss)."""
import math

import pytest
import torch

from source.losses import MaskedDepthRegressionLoss, SILogLoss, build_depth_loss
from source.utils.metrics import depth_metrics_calc_one


def reference(pred, target, gamma, eps):
    """Direct computation, one image at a time, in float64."""
    values = []
    for p, t in zip(pred.double(), target.double()):
        valid = torch.isfinite(t) & (t > 0)
        if not valid.any():
            continue
        g = p[valid].clamp(min=eps).log() - t[valid].log()
        values.append(math.sqrt(float(g.var(unbiased=False) + gamma * g.mean() ** 2) + eps))
    return sum(values) / len(values)


def sample(seed=0, b=3, h=12, w=16):
    gen = torch.Generator().manual_seed(seed)
    target = torch.rand(b, h, w, generator=gen) * 80 + 4
    target[:, :2] = 0                                   # invalid rows (sky / out of range)
    pred = target * torch.exp(0.3 * torch.randn(b, h, w, generator=gen)) * 1.4
    return pred, target


@pytest.mark.parametrize('gamma', [0.0, 0.15, 1.0])
def test_matches_a_direct_computation(gamma):
    pred, target = sample()
    loss = SILogLoss(gamma=gamma)(pred, target)
    assert float(loss) == pytest.approx(reference(pred, target, gamma, 1e-5), rel=1e-5)


def test_gamma_zero_equals_the_validation_metric():
    # per image sqrt(var(g)) = si_log_rmse / 100 of source.utils.metrics, averaged over the images
    pred, target = sample()
    metric = sum(float(depth_metrics_calc_one(p, t)[0]['si_log_rmse']) for p, t in zip(pred, target)) / 300
    assert float(SILogLoss(gamma=0.0, eps=0.0)(pred, target)) == pytest.approx(metric, rel=1e-5)


def test_default_gamma_is_lambda_0_85():
    # sqrt(var + 0.15 mean^2) = sqrt(mean(g^2) - 0.85 mean(g)^2)
    pred, target = sample()
    g = (pred[0, 2:].log() - target[0, 2:].log()).double()
    expected = math.sqrt(float((g ** 2).mean() - 0.85 * g.mean() ** 2) + 1e-5)
    assert SILogLoss().gamma == 0.15
    assert float(SILogLoss()(pred[:1], target[:1])) == pytest.approx(expected, rel=1e-5)


def test_invalid_pixels_are_ignored():
    pred, target = sample()
    target[0, 5, 5] = float('nan')
    target[1, 6, 6] = float('inf')
    loss = SILogLoss()(pred, target)
    changed = pred.clone()
    changed[:, :2] = 1000.0                             # predictions at invalid pixels
    changed[0, 5, 5] = changed[1, 6, 6] = 0.0
    assert torch.isfinite(loss)
    assert float(SILogLoss()(changed, target)) == pytest.approx(float(loss), rel=1e-6)
    changed.requires_grad_(True)
    SILogLoss()(changed, target).backward()
    assert torch.isfinite(changed.grad).all() and float(changed.grad[0, 5, 5]) == float(changed.grad[1, 6, 6]) == 0.0


def test_images_without_valid_pixels_are_left_out_of_the_mean():
    pred, target = sample(b=2)
    empty_target = target.clone()
    empty_target[1] = 0
    assert float(SILogLoss()(pred, empty_target)) == pytest.approx(float(SILogLoss()(pred[:1], target[:1])), rel=1e-6)


def test_all_invalid_batch_gives_zero_with_a_connected_graph():
    pred = torch.rand(2, 4, 4, requires_grad=True)
    loss = SILogLoss()(pred, torch.zeros(2, 4, 4))
    loss.backward()
    assert float(loss) == 0.0 and pred.grad is not None and float(pred.grad.abs().sum()) == 0.0


def test_scale_behaviour():
    _, target = sample()
    pred = target * 2.0                                 # right up to a global factor
    assert float(SILogLoss(gamma=0.0)(pred, target)) == pytest.approx(math.sqrt(1e-5), abs=1e-6)
    expected = math.sqrt(0.15 * math.log(2.0) ** 2 + 1e-5)
    assert float(SILogLoss()(pred, target)) == pytest.approx(expected, rel=1e-5)
    noisy, _ = sample()
    assert float(SILogLoss(gamma=0.0)(noisy * 7.0, target)) == pytest.approx(
        float(SILogLoss(gamma=0.0)(noisy, target)), rel=1e-5)


def test_gradient_is_finite_also_for_a_perfect_prediction():
    _, target = sample()
    zero_at_invalid = target * 1.3
    zero_at_invalid[:, :2] = 0.0                        # log(0) at pixels that are masked out
    for pred in (target.clone(), target * 1.3, zero_at_invalid):
        pred.requires_grad_(True)
        SILogLoss()(pred, target).backward()
        assert torch.isfinite(pred.grad).all()
        assert float(pred.grad[:, :2].abs().sum()) == 0.0  # no gradient at invalid pixels


def test_zero_predictions_at_invalid_pixels_do_not_produce_nan():
    pred, target = sample()
    pred[:, :2] = 0.0
    assert float(SILogLoss(eps=0.0)(pred, target)) == pytest.approx(reference(pred, target, 0.15, 0.0), rel=1e-5)


def test_channel_dimension_is_accepted():
    pred, target = sample()
    assert float(SILogLoss()(pred[:, None], target[:, None])) == pytest.approx(float(SILogLoss()(pred, target)))


def test_gamma_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        SILogLoss(gamma=-0.1)
    with pytest.raises(ValueError):
        SILogLoss(gamma=1.5)


def test_build_depth_loss():
    assert isinstance(build_depth_loss('silog'), SILogLoss)
    l1 = build_depth_loss('l1', scale=29.1264)
    assert isinstance(l1, MaskedDepthRegressionLoss) and (l1.kind, l1.scale) == ('l1', 29.1264)
    assert build_depth_loss('l2').kind == 'l2'
    with pytest.raises(ValueError):
        build_depth_loss('silog', scale=29.1264)
    with pytest.raises(ValueError):
        build_depth_loss('huber')
