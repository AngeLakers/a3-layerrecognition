"""Source-only affine logit alignment, preregistered convex weight and working point."""
from dataclasses import dataclass
import math
import numpy as np
import torch

from a3_ultrasound.models.prafe_v194 import Alignment, fuse


@dataclass(frozen=True)
class SourcePrediction:
    board: str
    row: int
    interface: int
    # Union of every board used for training, tuning or preprocessing this prediction.
    fit_boards: frozenset[str]
    b: float
    p: float | None
    label: int | None


@dataclass(frozen=True)
class LockedFusion:
    fold: str
    alignment: Alignment
    threshold: float
    source_boards: tuple[str, ...]
    normal_count: int
    evaluation_boards: tuple[str, ...]
    negative_counts: tuple[tuple[str, str, int, int], ...]


def lock_from_source(rows, *, fold, source_boards, evaluation_boards, sealed_boards,
                     expected_source_keys, weight, max_interface_fpr):
    """Engineering option. All inputs must come from one input/config and fold.
    The caller must supply verified prediction lineage, including transforms.
    Missing P uses aligned B. The empirical negative budget is per interface.
    """
    src = set(source_boards)
    excluded = set(evaluation_boards) | set(sealed_boards)
    if (not fold or not src or not evaluation_boards or src & excluded
        or set(evaluation_boards) & set(sealed_boards) or not 0 <= max_interface_fpr < 1):
        raise ValueError("Invalid fold roles or working-point budget")
    rows = list(rows)
    keys = {(r.board,r.row,r.interface) for r in rows}
    if (not rows or len(keys) != len(rows) or keys != set(expected_source_keys)
        or {r.board for r in rows} != src):
        raise ValueError("Source predictions must cover the registered eligible keys and boards")
    for r in rows:
        if (r.board not in src or not isinstance(r.fit_boards,(set,frozenset)) or
            not r.fit_boards or not r.fit_boards <= src-{r.board}
            or not math.isfinite(r.b) or (r.p is not None and not math.isfinite(r.p))
            or r.label not in (None,0,1)):
            raise ValueError("Ineligible source prediction or fitting lineage")
    paired = [r for r in rows if r.p is not None]
    if len({r.board for r in paired}) < 2:
        raise ValueError("Insufficient shared source support")
    # Equal-board location and variance, on the same P-available source keys for B and P.
    def affine(field):
        groups = [np.asarray([getattr(r,field) for r in paired if r.board == b])
                  for b in sorted({r.board for r in paired})]
        center = float(np.mean([g.mean() for g in groups]))
        sd = float(np.sqrt(np.mean([np.mean((g-center)**2) for g in groups])))
        if sd <= 0 or not math.isfinite(sd):
            raise ValueError("Unidentifiable score scale")
        return 1/sd, -center/sd
    bs,bi = affine("b")
    ps,pi = affine("p")
    a = Alignment(bs,bi,ps,pi,weight)
    neg = []
    by_route = {}
    for r in rows:
        if r.label == 0:
            b = bs*r.b+bi
            value = b if r.p is None else (1-weight)*b+weight*(ps*r.p+pi)
            neg.append(value)
            by_route.setdefault((r.board,"fallback" if r.p is None else "fused"),[]).append(value)
    if not neg or not all(map(math.isfinite,neg)):
        raise ValueError("Cannot lock an empirical source working point")
    # Scores >= threshold are positive. Ties are handled conservatively.
    n_allowed = math.floor(len(neg)*max_interface_fpr)
    threshold = float(np.nextafter(sorted(neg,reverse=True)[n_allowed], np.inf))
    if not math.isfinite(threshold):
        raise ValueError("Nonfinite threshold")
    counts = tuple((board,route,len(values),sum(v>=threshold for v in values))
                   for (board,route),values in sorted(by_route.items()))
    return LockedFusion(fold,a,threshold,tuple(sorted(src)),len(neg),tuple(sorted(evaluation_boards)),counts)


@torch.inference_mode()
def apply_locked(locked, *, fold, boards, b, p, p_valid, interface):
    """Apply one source lock. Float64 preserves the conservative tie convention."""
    if (locked.fold != fold or len(boards) != b.shape[0] or
            not set(boards) <= set(locked.evaluation_boards)):
        raise ValueError("Lock belongs to another evaluation fold")
    ba, pa, score, fallback = fuse(b.double(), p.double(), p_valid, interface, locked.alignment)
    return ba, pa, score, fallback, (score >= locked.threshold) & interface
