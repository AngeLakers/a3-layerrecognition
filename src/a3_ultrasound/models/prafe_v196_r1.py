"""v1.9.6-r1: one masked pass of the registered tsai InceptionTime trunk."""
import torch
from torch import nn

from .backbone import TemporalBackboneOutput, TsaiTimePreservingBackbone, _validate_temporal_inputs


def _fill(x, valid, value=0.0):
    return x.masked_fill(~valid, value)


def _normalize(x, norm, valid, lengths, *, fill=_fill):
    # GroupNorm uses population variance over channels within a group and time.
    # Zero invalid entries *again* after centering, before the squared reduction.
    b, c, t = x.shape
    groups = norm.num_groups
    z = fill(x, valid).reshape(b, groups, c // groups, t)
    count = (lengths * (c // groups)).to(x.dtype)[:, None, None, None]
    mean = z.sum((2, 3), keepdim=True) / count
    centered = fill(z - mean, valid[:, None])
    var = centered.square().sum((2, 3), keepdim=True) / count
    scaled = (centered * torch.rsqrt(var + norm.eps)).reshape_as(x)
    return fill(scaled * norm.weight[:, None] + norm.bias[:, None], valid)


class MaskedInceptionTime(nn.Module):
    """Reuse all original modules and state keys. Only the padding policy changes."""

    def __init__(self, backbone):
        super().__init__()
        if not (isinstance(backbone, TsaiTimePreservingBackbone)
                and backbone.name == "inceptiontime" and backbone.backbone_norm == "group8"
                and not backbone.canonical_per_trace and backbone.output_dim == 128):
            raise ValueError("Expected the registered v1.9.6 InceptionTime trunk")
        self.trunk = backbone.trunk
        self.output_dim = backbone.output_dim
        block = self.trunk[0]
        if not (len(self.trunk) == 1 and block.residual and len(block.inception) == 6
                and len(block.shortcut) == 2 and len(block.shortcut[0]) == 2
                and isinstance(block.shortcut[0][0], nn.Conv1d)
                and isinstance(block.shortcut[0][1], nn.GroupNorm)
                and isinstance(block.shortcut[1], nn.GroupNorm)):
            raise ValueError("Unsupported InceptionTime residual path")
        for layer in block.inception:
            if not (isinstance(layer.bn, nn.GroupNorm) and len(layer.convs) == 3
                    and len(layer.maxconvpool) == 2
                    and isinstance(layer.maxconvpool[0], nn.MaxPool1d)
                    and isinstance(layer.maxconvpool[1], nn.Conv1d)):
                raise ValueError("Unsupported InceptionTime module")
        self.train(backbone.training)

    _fill = staticmethod(_fill)
    _norm = staticmethod(_normalize)

    def forward(self, x_raw, length_mask):
        if x_raw.dtype != torch.float32 or torch.is_autocast_enabled(x_raw.device.type):
            raise ValueError("v1.9.6-r1 requires FP32 without autocast")
        lengths = _validate_temporal_inputs(x_raw, length_mask)
        width = int(lengths.max().item())
        mask = length_mask[:, :width].contiguous()
        valid = mask[:, None]
        x = x_raw.unsqueeze(1) if x_raw.ndim == 2 else x_raw
        x = self._fill(x[..., :width], valid)
        block = self.trunk[0]
        residual = x
        for i, layer in enumerate(block.inception):
            reduced = self._fill(layer.bottleneck(x), valid)
            branches = [conv(reduced) for conv in layer.convs]
            # Match implicit MaxPool padding even for entirely negative signals.
            # Never feed -inf from an all-padding pool into a convolution.
            pool, project = layer.maxconvpool
            pooled = self._fill(pool(self._fill(x, valid, -torch.inf)), valid)
            branches.append(project(pooled))
            x = layer.act(self._norm(layer.concat(branches), layer.bn, valid, lengths))
            if i % 3 == 2:
                shortcut = block.shortcut[i // 3]
                if i == 2:
                    projection, shortcut = shortcut
                    residual = projection(residual)
                skip = self._norm(residual, shortcut, valid, lengths)
                x = residual = self._fill(block.act(block.add(x, skip)), valid)
        centers = torch.arange(width, device=x.device, dtype=x.dtype).expand_as(mask)
        return TemporalBackboneOutput(x.transpose(1, 2).contiguous(), centers.masked_fill(~mask, 0),
                                      mask, effective_stride=1.0)


EXECUTIONS = ("grouped", "masked-r1")


def configure_execution(model, execution):
    if execution not in EXECUTIONS:
        raise ValueError("Unknown v1.9.6 execution mode")
    if execution == "masked-r1":
        enable_masked_trunk(model)
    return model


def enable_masked_trunk(model):
    """L has no trunk. All other registered readers have exactly one."""
    targets = [(m, name, child) for m in model.modules() for name, child in m.named_children()
               if isinstance(child, TsaiTimePreservingBackbone)]
    if not targets and getattr(model, "arm", None) == "L":
        return
    if len(targets) != 1:
        raise ValueError("Expected exactly one unmodified temporal backbone")
    parent, name, backbone = targets[0]
    setattr(parent, name, MaskedInceptionTime(backbone))
