import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models.resnet as resnet


class BasicBlockWithDilation(torch.nn.Module):
    """Workaround for prohibited dilation in BasicBlock in 0.4.0"""
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(BasicBlockWithDilation, self).__init__()
        if norm_layer is None:
            norm_layer = torch.nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        self.conv1 = resnet.conv3x3(inplanes, planes, stride=stride)
        self.bn1 = norm_layer(planes)
        self.relu = torch.nn.ReLU()
        self.conv2 = resnet.conv3x3(planes, planes, dilation=dilation)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


_basic_block_layers = {
    'resnet18': (2, 2, 2, 2),
    'resnet34': (3, 4, 6, 3),
}


def get_encoder_channel_counts(encoder_name):
    is_basic_block = encoder_name in _basic_block_layers
    ch_out_encoder_bottleneck = 512 if is_basic_block else 2048
    ch_out_encoder_4x = 64 if is_basic_block else 256
    return ch_out_encoder_bottleneck, ch_out_encoder_4x


class Encoder(torch.nn.Module):
    def __init__(self, name, **encoder_kwargs):
        super().__init__()
        encoder = self._create(name, **encoder_kwargs)
        del encoder.avgpool
        del encoder.fc
        self.encoder = encoder

    def _create(self, name, **encoder_kwargs):
        if name not in _basic_block_layers.keys():
            fn_name = getattr(resnet, name)
            model = fn_name(**encoder_kwargs)
        else:
            # special case due to prohibited dilation in the original BasicBlock
            pretrained = encoder_kwargs.pop('pretrained', False)
            progress = encoder_kwargs.pop('progress', True)
            model = resnet.ResNet(BasicBlockWithDilation, list(_basic_block_layers[name]), **encoder_kwargs)
            if pretrained:
                weights = getattr(resnet, f'{name.replace("resnet", "ResNet")}_Weights').IMAGENET1K_V1
                model.load_state_dict(weights.get_state_dict(progress=progress, check_hash=True))

        replace_stride_with_dilation = encoder_kwargs.get('replace_stride_with_dilation', (False, False, False))
        assert len(replace_stride_with_dilation) == 3
        if replace_stride_with_dilation[0]:
            model.layer2[0].conv2.padding = (2, 2)
            model.layer2[0].conv2.dilation = (2, 2)
        if replace_stride_with_dilation[1]:
            model.layer3[0].conv2.padding = (2, 2)
            model.layer3[0].conv2.dilation = (2, 2)
        if replace_stride_with_dilation[2]:
            model.layer4[0].conv2.padding = (2, 2)
            model.layer4[0].conv2.dilation = (2, 2)
        return model

    def update_skip_dict(self, skips, x, sz_in):
        rem, scale = sz_in % x.shape[3], sz_in // x.shape[3]
        assert rem == 0
        skips[scale] = x

    def forward(self, x):
        """
        DeepLabV3+ style encoder
        :param x: RGB input of reference scale (1x)
        :return: dict(int->Tensor) feature pyramid mapping downscale factor to a tensor of features
        """
        out = {1: x}
        sz_in = x.shape[3]

        x = self.encoder.conv1(x)
        x = self.encoder.bn1(x)
        x = self.encoder.relu(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.maxpool(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer1(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer2(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer3(x)
        self.update_skip_dict(out, x, sz_in)

        x = self.encoder.layer4(x)
        self.update_skip_dict(out, x, sz_in)

        return out


class DecoderDeeplabV3p(torch.nn.Module):
    def __init__(self, bottleneck_ch, skip_4x_ch, num_out_ch, use_skip=True):
        super(DecoderDeeplabV3p, self).__init__()

        # DeepLabV3+ decoder (Chen et al., 2018): the 4x skip features are reduced to 48 channels so they do
        # not outweigh the ASPP features, concatenated with the upsampled ASPP output and refined by two 3x3 convs.
        # use_skip=False (ablation): no skip branch, the upsampled bottleneck features are refined alone.
        self.use_skip = use_skip
        skip_ch = 48 if use_skip else 0
        if use_skip:
            self.skip_reduce = ASPPpart(skip_4x_ch, 48, kernel_size=1, stride=1, padding=0, dilation=1)
        self.refine = torch.nn.Sequential(
            ASPPpart(bottleneck_ch + skip_ch, 256, kernel_size=3, stride=1, padding=1, dilation=1),
            ASPPpart(256, 256, kernel_size=3, stride=1, padding=1, dilation=1),
        )
        self.features_to_predictions = torch.nn.Conv2d(256, num_out_ch, kernel_size=1, stride=1)

    def forward(self, features_bottleneck, features_skip_4x):
        """
        DeepLabV3+ style decoder
        :param features_bottleneck: bottleneck features of scale > 4
        :param features_skip_4x: features of encoder of scale == 4 (with use_skip=False only their size is used)
        :return: features with 256 channels and the final tensor of predictions
        """
        features_bottleneck_4x = F.interpolate(
            features_bottleneck, size=features_skip_4x.shape[2:], mode='bilinear', align_corners=False
        )
        if self.use_skip:
            features_skip = self.skip_reduce(features_skip_4x)
            features_4x = self.refine(torch.cat([features_bottleneck_4x, features_skip], dim=1))
        else:
            features_4x = self.refine(features_bottleneck_4x)
        predictions_4x = self.features_to_predictions(features_4x)
        return predictions_4x, features_4x


class ASPPpart(torch.nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__(
            torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(),
        )


class ASPPPooling(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.conv = ASPPpart(in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1)

    def forward(self, x):
        out = self.conv(self.pool(x))
        return F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)


class ASPP(torch.nn.Module):
    def __init__(self, in_channels, out_channels, rates=(3, 6, 9)):
        super().__init__()
        branches = [ASPPpart(in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1)]
        for rate in rates:
            branches.append(ASPPpart(in_channels, out_channels, kernel_size=3, stride=1, padding=rate, dilation=rate))
        branches.append(ASPPPooling(in_channels, out_channels))
        self.branches = torch.nn.ModuleList(branches)
        self.conv_out = ASPPpart(
            len(branches) * out_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1
        )

    def forward(self, x):
        out = torch.cat([branch(x) for branch in self.branches], dim=1)
        out = self.conv_out(out)
        return out


def build_context_module(in_channels, out_channels, use_aspp=True):
    """Module between the encoder bottleneck and the DeepLabV3+ decoder: ASPP, or (use_aspp=False, ablation) a
    1x1 conv + BN + ReLU with the same output channels, so the decoder is unchanged and only the multi-scale and
    image-pooling context of ASPP is removed."""
    if use_aspp:
        return ASPP(in_channels, out_channels)
    return ASPPpart(in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1)


class MLP(torch.nn.Module):
    def __init__(self, dim, expansion):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj1 = nn.Linear(dim, int(dim * expansion))
        self.act = nn.GELU()
        self.proj2 = nn.Linear(int(dim * expansion), dim)

    def forward(self, x):
        """
        MLP with pre-normalization with one hidden layer
        :param x: batched tokens with dimesion dim (B,N,C)
        :return: tensor (B,N,C)
        """
        x = self.norm(x)
        x = self.proj1(x)
        x = self.act(x)
        x = self.proj2(x)
        return x


class SelfAttention(torch.nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.temperature = 1.0
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pos_embed=None):
        """
        Pre-normalziation style self-attetion
        :param x: batched tokens with dimesion dim (B,N,C)
        :param pos_embed: batched positional with shape (B, N, C), or None
        :return: tensor processed with output shape same as input
        """
        B, N, C = x.shape
        H = self.num_heads

        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        if pos_embed is not None:
            q = q + pos_embed

        q, k, v = (t.reshape(B, N, H, C // H).transpose(1, 2) for t in (q, k, v))  # B H N C/H

        similarity = q @ k.transpose(-2, -1) * (C // H) ** -0.5 / self.temperature  # B H N N
        attention = self.dropout(F.softmax(similarity, dim=-1))

        x = (attention @ v).transpose(1, 2).reshape(B, N, C)
        x = self.out(x)
        return x


class TransformerBlock(torch.nn.Module):
    def __init__(self, dim, num_heads=4, expansion=4):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = dim
        self.mlp = MLP(dim, expansion=expansion)
        self.attn = SelfAttention(dim=dim, num_heads=num_heads)

    def forward(self, x, pos_embed=None):
        x = self.attn(x, pos_embed) + x
        x = self.mlp(x) + x
        return x
    

class LatentsExtractor(torch.nn.Module):
    def __init__(self, num_latents: int = 256):
        super().__init__()
        edge = num_latents ** 0.5
        assert edge.is_integer(), "Remeber to give num_bins a number whose sqrt is still an integere, e.g., 256"
        self.edge = int(edge)
    
    def forward(self, x):
        B, C = x.shape[:2]
        x_down = F.interpolate(x, size=(self.edge, self.edge), mode="bilinear", align_corners=False)
        x_down_flat = x_down.permute(0, 2, 3, 1).view(B, self.edge*self.edge, C)
        return x_down_flat
    
