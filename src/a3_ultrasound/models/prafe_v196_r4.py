"""R4 upstream-conditioned local filters. The original gain uses the base bank."""
import torch
from torch import nn
from torch.nn import functional as F

from .prafe_v196 import D, LOCAL_CHANNELS, condition_summary, signed_segments


class AdaptiveLocal(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.mix = nn.Linear(D, 2, bias=False)
        self.delta = nn.Parameter(torch.zeros(2, LOCAL_CHANNELS, 1, kernel_size))

    def forward(self, x, base, source):
        # Compute both basis responses at once. Linear mixing commutes with convolution.
        b, k = source.shape[:2]
        u = base.transpose(1, 2).reshape(b, k, -1, LOCAL_CHANNELS)
        reference = signed_segments(u).mean(-2).flatten(-2)
        upstream = condition_summary(reference, source, self_condition=False)
        alpha = self.mix(upstream).tanh()
        corrections = F.conv1d(x, self.delta.flatten(0, 1)).unflatten(1, (2, LOCAL_CHANNELS))
        residual = (alpha.flatten(0, 1)[:, :, None, None] * corrections).sum(1)
        return base + residual, reference
