"""Opt-in v1.9.6-r5 compact C-NR. No R4 entrypoint imports this module."""
from torch import nn

from .models.backbone import CommonTemporalBackboneAdapter, TsaiTimePreservingBackbone
from .models.indexed_readout import IndexedReadout
from .models.pcc import LocalBaseScorer
from .models.prafe_v196 import ConditionalReader, D, LOCAL_CHANNELS, NO_RAW
from .models.prafe_v196_r4 import AdaptiveLocal
from .models.query import InterfaceQueryEncoder
from .prafe_v195_r1_run import model_settings
from .prafe_v196_benchmark import _FusedTrunk, _WhereTrunk

MODEL_ID = "cnr-nf16-d64-q32-a32-l16-h32-v1"
PROTOTYPE_ID = "cnr-nf16-d64-q32-a32-l16-h16-v1"


def build_compact(*, mode="where", hidden_dim=32, adaptive=False):
    """Build on CPU after caller seeding. Move to device before creating optimizer.

    Mode selects the masked trunk. The fused path requires the native CUDA runtime.
    Keep the same local bank and initialization as H16. All readout arithmetic,
    eligibility, fallback, diagnostics and gain sharing stay in ConditionalReader.
    """
    trunks = {"where": _WhereTrunk, "fused": _FusedTrunk}
    if mode not in trunks or type(adaptive) is not bool:
        raise ValueError("Invalid compact configuration")
    if type(hidden_dim) is not int or hidden_dim not in (16, 32):
        raise ValueError("Use hidden_dim=32 for R5 or 16 for the original prototype")
    reader = ConditionalReader(model_settings(), NO_RAW)
    enc = reader.encoder
    # As in the H16 study, wrap the registered trunk before installing its
    # narrower counterpart. No nf=32 weights survive in the backbone.
    enc.backbone = trunks[mode](enc.backbone)
    narrow = TsaiTimePreservingBackbone(
        "inceptiontime", inception_nf=16, backbone_norm="group8",
        canonical_per_trace=False, input_channels=1,
    )
    d = narrow.output_dim
    layers = narrow.trunk[0].inception
    if (d != 64 or len(layers) != 6 or D != 96 or LOCAL_CHANNELS != 16
            or any(x.bn.num_channels != d or x.bn.num_groups != 8 for x in layers)):
        raise ValueError("Unexpected compact backbone or local geometry")
    enc.backbone.trunk = narrow.trunk
    enc.backbone.output_dim = d
    enc.backbone_adapter = CommonTemporalBackboneAdapter(d, d)
    enc.query_encoder = InterfaceQueryEncoder(32, query_view="position2")
    enc.local_readout = IndexedReadout(
        feature_dim=d, query_dim=32, attention_dim=32, relative_time_attention=True,
    )
    reader.head = LocalBaseScorer(d, hidden_dim=hidden_dim)
    reader.score = nn.Linear(d, LOCAL_CHANNELS, bias=False)
    reader.value = nn.Linear(D, d, bias=False)
    if adaptive:
        reader.adaptive = AdaptiveLocal(reader.local.kernel_size[0])
    model_id = MODEL_ID if hidden_dim == 32 else PROTOTYPE_ID
    reader.model_id = model_id + ("-adaptive" if adaptive else "")
    return reader
