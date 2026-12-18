from typing import List

import torch

@torch.jit.script
def masked_mean_var(data: torch.Tensor, mask: torch.Tensor, dim: List[int]):
    if mask is None:
        return data.mean(dim=dim), data.var(dim=dim, unbiased=False)
    mask_sum = torch.sum(mask, dim=dim, keepdim=True)
    mask_mean = torch.sum(data * mask, dim=dim, keepdim=True) / torch.clamp(mask_sum, min=1.0)
    mask_var = torch.sum(mask * (data - mask_mean) ** 2, dim=dim, keepdim=True) / torch.clamp(mask_sum, min=1.0)
    return mask_mean, mask_var


class SILogLoss(torch.nn.Module):
    """
    Scale-invariant logarithmic loss (Eigen et al., 2014), per image over the valid ground-truth pixels
    (finite and > 0; 0 marks out-of-range/sky pixels in the dataset), averaged over the images that have valid pixels:

        g = log(prediction) - log(target)
        loss = sqrt(var(g) + gamma * mean(g)^2) = sqrt(mean(g^2) - (1 - gamma) * mean(g)^2)

    gamma = 0.15 is the usual lambda = 0.85. With gamma = 0 the loss is fully scale-invariant and equals the
    validation metric si_log_rmse / 100 of the image; gamma > 0 keeps a small penalty on the global scale.
    ``eps`` is added under the square root (finite gradient when the loss is 0) and is the lower clamp of the
    prediction before the log. Computed in meters: dividing prediction and target by the same constant does not
    change g, so no normalization of the depth is needed.
    """

    def __init__(
            self,
            gamma: float = 0.15,
            eps: float = 1e-5
        ):
        super().__init__()
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f'gamma must be in [0, 1], got {gamma}')
        self.name: str = self.__class__.__name__
        self.gamma: float = gamma
        self.eps = eps

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        input = input.float()
        target = target.float()
        # Avoid dummy channel dimension
        if input.ndim == 4:
            input = input.squeeze(1)
        if target.ndim == 4:
            target = target.squeeze(1)

        valid = torch.isfinite(target) & (target > 0)
        has_valid = valid.flatten(1).any(dim=1)
        if not has_valid.any():
            # keep the graph connected so backward() does not fail on an all-invalid batch
            return input.sum() * 0.0

        g = torch.log(input.clamp(min=self.eps)) - torch.log(target)
        # invalid pixels (log of 0 or nan) selected out, not multiplied by 0: 0 * inf would be nan
        g = torch.where(valid, g, torch.zeros_like(g))
        g_mean, g_var = masked_mean_var(g, valid.to(g.dtype), [1, 2])
        per_image = torch.sqrt(g_var + self.gamma * g_mean ** 2 + self.eps).flatten()
        return per_image[has_valid].mean()
