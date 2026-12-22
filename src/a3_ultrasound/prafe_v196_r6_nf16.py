"""nf16 paired training. Keep wide G replay on its original constructor."""
import torch
from torch import nn
from .models.backbone import TsaiTimePreservingBackbone, CommonTemporalBackboneAdapter
from .models.prafe_v196_r4 import AdaptiveLocal
from . import prafe_v196_r4 as core
from .prafe_v196_r4 import require
from .prafe_v196_r6 import fit_epoch, predict_with_gain, make_ema

def _base(nf, device, mode):
    require(nf in (16, 32) and mode in ("where", "fused"), "Invalid contrast")
    net, opt = core.network("A", "A", mode, device)
    if nf == 32:
        return net, opt
    # Keep the initialisation of the unaffected query, scorer and local reader.
    # Reuse the original masked execution and the same adapter class.
    backbone = TsaiTimePreservingBackbone("inceptiontime", inception_nf=nf,
        backbone_norm="group8", canonical_per_trace=False, input_channels=1)
    dim = backbone.output_dim
    require(dim == 64 and len(backbone.trunk[0].inception) == 6 and
            all(layer.bn.num_channels == dim and layer.bn.num_groups == 8
                for layer in backbone.trunk[0].inception), "Unexpected trunk")
    enc = net.encoder
    require(enc.backbone_adapter.output_dim == 128, "Unexpected reader width")
    enc.backbone.trunk = backbone.trunk.to(device)
    enc.backbone.output_dim = dim
    enc.backbone_adapter = CommonTemporalBackboneAdapter(dim, 128).to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=0.)


def network(arm, dropout, device, *, mode="fused"):
    require(arm in ("A", "G", "G-Key", "G-P") and dropout in (0., .1), "Invalid nf16 arm")
    net, opt = _base(16, device, mode)
    require(sum(p.numel() for p in net.parameters()) == 143857, "Wrong width")
    if arm != "A":
        net.adaptive = AdaptiveLocal(net.local.kernel_size[0]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=0.)
    net.local_values = arm
    if dropout:
        net.head.network[1] = nn.Sequential(net.head.network[1], nn.Dropout(dropout)).to(device)
    return net, opt
