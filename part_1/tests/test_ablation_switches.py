"""Ablation switches of the DeepLabV3+ models: model.aspp and model.decoder_skip."""
from argparse import Namespace

import pytest
import torch

from source.models.model_deeplab_v3_plus import ModelDeepLabV3Plus
from source.models.model_deeplab_v3_plus_multitask import ModelDeepLabV3PlusMultiTask
from source.models.model_parts import ASPP, ASPPpart, DecoderDeeplabV3p, build_context_module

TASKS = {'semseg': 19, 'depth': 1}


def cfg(aspp=True, decoder_skip=True):
    return Namespace(model_encoder_name='resnet18', pretrained=False, aspp=aspp, decoder_skip=decoder_skip)


def context_modules(model):
    return [model.aspp] if isinstance(model, ModelDeepLabV3Plus) else list(model.aspps.values())


def decoders(model):
    return [model.decoder] if isinstance(model, ModelDeepLabV3Plus) else list(model.decoders.values())


MODELS = [ModelDeepLabV3Plus, ModelDeepLabV3PlusMultiTask]


@pytest.mark.parametrize('model_class', MODELS)
def test_default_keeps_the_first_round_modules(model_class):
    # checkpoints of the runs before the switches load with strict=True
    model = model_class(cfg(), TASKS)
    keys = model.state_dict().keys()
    assert all(isinstance(m, ASPP) for m in context_modules(model))
    assert all(d.use_skip and hasattr(d, 'skip_reduce') for d in decoders(model))
    assert any('.branches.4.' in k for k in keys) and any('skip_reduce' in k for k in keys)


@pytest.mark.parametrize('model_class', MODELS)
def test_no_aspp_is_a_1x1_conv_and_leaves_the_decoder_unchanged(model_class):
    default, ablated = model_class(cfg(), TASKS), model_class(cfg(aspp=False), TASKS)
    for module in context_modules(ablated):
        assert isinstance(module, ASPPpart) and not isinstance(module, ASPP)
        conv, bn, relu = module
        assert (conv.in_channels, conv.out_channels, conv.kernel_size) == (512, 256, (1, 1))
        assert isinstance(bn, torch.nn.BatchNorm2d) and isinstance(relu, torch.nn.ReLU)
    shapes = lambda m: [{k: v.shape for k, v in d.state_dict().items()} for d in decoders(m)]
    assert shapes(ablated) == shapes(default)
    assert not any('branches' in k for k in ablated.state_dict())


@pytest.mark.parametrize('model_class', MODELS)
def test_no_skip_drops_the_skip_branch(model_class):
    model = model_class(cfg(decoder_skip=False), TASKS)
    for decoder in decoders(model):
        assert not decoder.use_skip and not hasattr(decoder, 'skip_reduce')
        assert decoder.refine[0][0].in_channels == 256
    assert all(isinstance(m, ASPP) for m in context_modules(model))


@pytest.mark.parametrize('use_skip', [True, False])
def test_decoder_uses_the_skip_features_only_with_the_skip(use_skip):
    torch.manual_seed(0)
    decoder = DecoderDeeplabV3p(256, 64, 5, use_skip=use_skip).eval()
    bottleneck = torch.randn(1, 256, 4, 6)
    skip_a, skip_b = torch.randn(1, 64, 16, 24), torch.randn(1, 64, 16, 24)
    with torch.no_grad():
        out_a, _ = decoder(bottleneck, skip_a)
        out_b, _ = decoder(bottleneck, skip_b)
    assert out_a.shape == (1, 5, 16, 24)  # the skip still sets the output size
    assert torch.equal(out_a, out_b) != use_skip


def test_context_module_without_aspp_has_no_image_level_branch():
    """ASPP's image-pooling branch makes every output pixel depend on the whole input; the 1x1 replacement does
    not: a change far away from a pixel leaves it unchanged."""
    torch.manual_seed(0)
    x = torch.randn(1, 512, 8, 8)
    y = x.clone()
    y[..., 7, 7] += 10.0
    for use_aspp, expect_equal in ((True, False), (False, True)):
        module = build_context_module(512, 256, use_aspp=use_aspp).eval()
        with torch.no_grad():
            assert torch.equal(module(x)[..., 0, 0], module(y)[..., 0, 0]) == expect_equal


@pytest.mark.parametrize('model_class', MODELS)
@pytest.mark.parametrize('aspp, decoder_skip', [(False, True), (True, False), (False, False)])
def test_forward_backward_of_the_ablated_models(model_class, aspp, decoder_skip):
    torch.manual_seed(0)
    model = model_class(cfg(aspp, decoder_skip), TASKS)
    out = model(torch.randn(2, 3, 64, 96))
    assert out['semseg'].shape == (2, 19, 64, 96) and out['depth'].shape == (2, 1, 64, 96)
    assert (out['depth'] > 0).all()
    (out['semseg'].mean() + out['depth'].mean()).backward()
    for module in context_modules(model):
        assert next(module.parameters()).grad.abs().sum() > 0
