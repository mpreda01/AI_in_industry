"""Variants of the adaptive-bins model: model.latents_source, model.bin_values, model.positional_embedding."""
from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F

from source.models.model_adaptive_depth import ModelAdaptiveDepth

FIRST_ROUND_PREFIXES = {'encoder', 'decoder', 'conv3x3', 'pos_embed', 'transformer', 'latents_norm', 'width_head'}


def cfg(latents_source='decoder', bin_values='widths', positional_embedding=True):
    return Namespace(model_encoder_name='resnet18', pretrained=False, num_bins=256, num_heads=8, expansion=2,
                     num_transformer_layers=1, latents_source=latents_source, bin_values=bin_values,
                     positional_embedding=positional_embedding)


def prefixes(model):
    return {k.split('.')[0] for k in model.state_dict()}


def test_first_round_variant_keeps_its_parameters():
    # checkpoints of the first round and of the runs before this change load with strict=True
    assert prefixes(ModelAdaptiveDepth(cfg(), {'depth': 1})) == FIRST_ROUND_PREFIXES


def test_bottleneck_projection_variant_parameters():
    model = ModelAdaptiveDepth(cfg('bottleneck', 'projection'), {'depth': 1})
    assert prefixes(model) == FIRST_ROUND_PREFIXES - {'width_head'} | {'latents_proj', 'value_head'}
    assert model.latents_proj.in_features == 512 and model.latents_proj.out_features == 256
    # a zero input to the last layer gives the initial bin depth
    bias = model.value_head[-1].bias
    assert float(F.softplus(bias.detach()) + model.MIN_DEPTH) == pytest.approx(model.INIT_BIN_DEPTH, rel=1e-5)


def test_positional_embedding_switch():
    model = ModelAdaptiveDepth(cfg(positional_embedding=False), {'depth': 1})
    assert model.pos_embed is None and 'pos_embed' not in prefixes(model)


@pytest.mark.parametrize('latents_source', ['decoder', 'bottleneck'])
@pytest.mark.parametrize('bin_values', ['widths', 'projection'])
@pytest.mark.parametrize('positional_embedding', [True, False])
@pytest.mark.parametrize('h, w', [(64, 64), (64, 128)])
def test_forward_backward_all_variants(latents_source, bin_values, positional_embedding, h, w):
    torch.manual_seed(0)
    model = ModelAdaptiveDepth(cfg(latents_source, bin_values, positional_embedding), {'depth': 1})
    out = model(torch.randn(2, 3, h, w))
    assert out['depth'].shape == (2, 1, h, w) and out['bin_centers'].shape == (2, 256)
    assert torch.isfinite(out['depth']).all()
    assert (out['bin_centers'] >= model.MIN_DEPTH).all()
    # depth is a convex combination of the bin values
    assert (out['depth'] >= out['bin_centers'].min() - 1e-3).all()
    assert (out['depth'] <= out['bin_centers'].max() + 1e-3).all()
    (out['depth'].mean() + out['bin_centers'].mean()).backward()
    head = model.width_head if bin_values == 'widths' else model.value_head
    assert head[-1].weight.grad is not None and head[-1].weight.grad.abs().sum() > 0
    if latents_source == 'bottleneck':
        assert model.latents_proj.weight.grad.abs().sum() > 0
    if positional_embedding:
        assert model.pos_embed.grad.abs().sum() > 0


def test_bottleneck_latents_come_from_the_encoder_output():
    """At 256x256 the stride-16 bottleneck is 16x16, the bin grid itself: each latent is one bottleneck cell."""
    torch.manual_seed(0)
    model = ModelAdaptiveDepth(cfg('bottleneck', 'projection'), {'depth': 1}).eval()
    x = torch.randn(1, 3, 256, 256)
    seen = {}
    model.latents_proj.register_forward_hook(lambda m, i, o: seen.update(inp=i[0]))
    with torch.no_grad():
        model(x)
        bottleneck = model.encoder(x)[16]
    assert bottleneck.shape[-2:] == (16, 16)
    torch.testing.assert_close(seen['inp'], bottleneck.permute(0, 2, 3, 1).reshape(1, 256, 512))


def test_projection_bin_values_depend_on_the_image():
    torch.manual_seed(0)
    model = ModelAdaptiveDepth(cfg('bottleneck', 'projection'), {'depth': 1}).eval()
    with torch.no_grad():
        a = model(torch.randn(1, 3, 64, 64))['bin_centers']
        b = model(torch.randn(1, 3, 64, 64))['bin_centers']
    assert not torch.allclose(a, b)
    assert a.std() > 0  # bins differ from each other


def test_chamfer_loss_with_projection_bins():
    torch.manual_seed(0)
    model = ModelAdaptiveDepth(cfg('bottleneck', 'projection'), {'depth': 1})
    out = model(torch.randn(2, 3, 64, 64))
    depth = torch.rand(2, 1, 64, 64) * 50 + 4
    loss = model.compute_aux_losses(out, {'depth': depth})['bin_centers']
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert model.value_head[-1].weight.grad.abs().sum() > 0


def test_projection_bin_values_stay_positive():
    torch.manual_seed(0)
    model = ModelAdaptiveDepth(cfg('bottleneck', 'projection'), {'depth': 1}).eval()
    with torch.no_grad():
        model.value_head[-1].bias.fill_(-100.0)  # projection far below zero
        out = model(torch.randn(1, 3, 64, 64))
    assert (out['bin_centers'] >= model.MIN_DEPTH).all() and (out['depth'] > 0).all()
