from .cross_entropy import CrossEntropyLoss
from .si_log import SILogLoss
from .depth_regression import MaskedDepthRegressionLoss, build_depth_loss

__all__ = [
    'CrossEntropyLoss',
    'SILogLoss',
    'MaskedDepthRegressionLoss',
    'build_depth_loss',
]