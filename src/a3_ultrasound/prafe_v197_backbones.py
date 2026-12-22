"""Time-preserving backbone pairs on the v1.9.6 nf16 C-NR reader."""

import torch
from torch import nn

from . import prafe_v196_r6_nf16 as nf16
from .models.backbone import (
    CommonTemporalBackboneAdapter,
    LengthGroupedTCNBackbone,
    TsaiTimePreservingBackbone,
    _encode_by_valid_length,
)
from .prafe_v196_r6 import predict_with_gain

__all__ = ["network", "predict_with_gain"]


class _ResNet1D(nn.Module):
    """Use the three tsai residual blocks at GroupNorm-compatible widths."""

    def __init__(self):
        super().__init__()
        from tsai.models.ResNet import ResBlock

        self.output_dim = 56
        self.trunk = nn.Sequential(ResBlock(1, 32), ResBlock(32, 56), ResBlock(56, 56))
        TsaiTimePreservingBackbone._replace_batch_norm(self.trunk)

    def forward(self, x_raw, length_mask):
        return _encode_by_valid_length(
            x_raw, length_mask, self.trunk, output_dim=self.output_dim
        )


def network(backbone, mechanism, device, *, mode="fused"):
    """Return the reader and AdamW for one backbone/mechanism pair.

    ``fused`` is an alias for ``where`` here. The old fused normalization is
    specific to InceptionTime, so every pair uses the same unfused FP32 policy.
    """
    if backbone not in ("inceptiontime", "resnet1d", "tcn"):
        raise ValueError(f"Unknown v1.9.7 backbone: {backbone!r}")
    if mechanism not in ("cnr", "no_gain"):
        raise ValueError(f"Unknown v1.9.7 mechanism: {mechanism!r}")
    if mode not in ("fused", "where"):
        raise ValueError(f"Unknown v1.9.7 execution mode: {mode!r}")

    net, opt = nf16.network("A", 0.0, device, mode="where")
    if backbone != "inceptiontime":
        if backbone == "resnet1d":
            trunk = _ResNet1D()
        else:
            trunk = LengthGroupedTCNBackbone(
                channels=(56, 64, 64), kernel_size=5, dilations=(1, 2, 4),
                dropout=0.0, use_norm="group8", input_channels=1,
            )
        encoder = net.encoder
        width = encoder.backbone_adapter.output_dim
        encoder.backbone = trunk.to(device)
        encoder.backbone_adapter = CommonTemporalBackboneAdapter(trunk.output_dim, width).to(device)
    if mechanism == "no_gain":
        # ConditionalReader.gains already returns ones when the gate is absent.
        net.gate = None
    if backbone != "inceptiontime" or mechanism == "no_gain":
        opt = torch.optim.AdamW(net.parameters(), lr=opt.defaults["lr"],
                                weight_decay=opt.defaults["weight_decay"])
    return net, opt
