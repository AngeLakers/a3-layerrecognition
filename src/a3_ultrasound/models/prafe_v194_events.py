"""Fixed-window RF measurements on the prepared trace, before any backbone."""
from dataclasses import dataclass
from functools import lru_cache
import math

import torch
from torch import Tensor
from a3_ultrasound.models.prafe import WINDOW_SIZE, rf_window, validate_anchors


@dataclass(frozen=True)
class EventScale:
    floor: float
    upstream_base: float
    upstream_scale: float
    target_center: float
    target_scale: float
    fs: float
    f0: float
    edge: int

    def __post_init__(self):
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("Nonfinite event calibration")
        if min(self.floor, self.upstream_scale, self.target_scale, self.fs, self.f0) <= 0:
            raise ValueError("Expected a positive scale and frequency")
        if self.f0 >= self.fs / 2 or type(self.edge) is not int or self.edge < 0:
            raise ValueError("Invalid demodulation or edge convention")

    @property
    def lag(self):
        return max(1, round(self.fs / (4 * self.f0)))


def measure_windows(batch, anchors):
    anchors = validate_anchors(batch, anchors)
    _, pos, inside, x, live, _ = rf_window(batch, anchors)
    real = batch.interface_mask
    if ((real[:, 1:] & ~real[:, :-1]).any() or
            ((anchors[:, 1:] <= anchors[:, :-1]) & real[:, 1:]).any()):
        raise ValueError("Expected ordered contiguous real interface slots")
    if not torch.isfinite(x[live]).all():
        raise ValueError("Nonfinite live RF")
    # Each candidate upstream reference stops strictly before the next target window.
    pre = torch.zeros_like(live)
    pre[:, :-1] = live[:, :-1] & real[:, 1:, None] & (pos[:, :-1] < pos[:, 1:, :1])
    minimum = (inside.sum(-1) + 1) // 2

    def stats(mask):
        n = mask.sum(-1)
        return (x.masked_fill(~mask, 0).square().sum(-1) / n.clamp_min(1),
                real & (n > 0) & (n >= minimum))
    power, ok = stats(live)
    up, up_ok = stats(pre)
    return x, pos - anchors[..., None], live, power, ok, up, up_ok, pre.sum(-1)


def _analytic_weights(size, device):
    h = torch.zeros(size, dtype=torch.float64, device=device)
    h[0] = 1
    h[1:(size + 1) // 2] = 2
    if size % 2 == 0:
        h[size // 2] = 1
    return h


@lru_cache(maxsize=1)
def _cpu_hilbert_kernel():
    # Exact restricted convolution for zero-extension by one full window on each side.
    # Rows are source times, columns are requested output times. Build once, even in inference.
    with torch.inference_mode(False):
        ix = torch.arange(WINDOW_SIZE, device="cpu")
        size = 3 * WINDOW_SIZE
        impulse = torch.fft.ifft(_analytic_weights(size, "cpu")).imag
        return impulse[(ix[None, :] - ix[:, None]) % size].contiguous()


def analytic_window(clean):
    n = clean.shape[-1]
    if clean.device.type == "cpu" and n == WINDOW_SIZE:
        return torch.complex(clean, clean @ _cpu_hilbert_kernel())
    padded = torch.nn.functional.pad(clean, (n, n))
    return torch.fft.ifft(torch.fft.fft(padded) * _analytic_weights(3*n, clean.device))[..., n:2*n]


def morphology(x, offset, live, scale, *, audit=False):
    """Six real features: dimensionless phase pair, relative difference, seconds, normalized I/Q."""
    n = x.shape[-1]
    lag = scale.lag
    if lag >= n or 2 * scale.edge + lag >= n:
        raise ValueError("No usable pair interval")
    idx = torch.arange(n, device=x.device)
    first = torch.where(live, idx, n).amin(-1, keepdim=True)
    last = torch.where(live, idx, -1).amax(-1, keepdim=True)
    contiguous = (last - first + 1).squeeze(-1) == live.sum(-1)
    core = live & (idx >= first + scale.edge) & (idx <= last - scale.edge)
    core &= contiguous[..., None]
    # Zero extension by a full window on both sides. Mask first, including NaN padding.
    clean = x.masked_fill(~live, 0).double()
    z = analytic_window(clean)
    u = offset.double() / scale.fs
    b = z * torch.exp(-2j * math.pi * scale.f0 * u)
    a = z.abs()
    count = core.sum(-1)
    energy = (a.square() * core).sum(-1)
    eps_amp = math.sqrt(scale.floor)
    pair = core[..., lag:] & core[..., :-lag]
    c = pair.sum(-1)
    left, right = b[..., :-lag], b[..., lag:]
    phase = (right * left.conj()) / (left.abs() * right.abs()).clamp_min(scale.floor)
    ph = (phase * pair).sum(-1) / c.clamp_min(1)
    delta_sum = ((right-left).abs().square() * pair).sum(-1)
    pair_energy = ((left.abs().square()+right.abs().square())*pair).sum(-1)
    diff = delta_sum / pair_energy.clamp_min(scale.floor)
    mu = (u * a.square() * core).sum(-1) / energy.clamp_min(scale.floor)
    mass = (a * core).sum(-1)
    iq = (b * core).sum(-1) / mass.clamp_min(eps_amp)
    ok = ((c > 0) & (energy > count * scale.floor) & (mass > count * eps_amp)
          & (pair_energy > 2*c*scale.floor))
    o = torch.stack((ph.real, ph.imag, diff, mu, iq.real, iq.imag), -1)
    result = o.masked_fill(~ok[..., None], 0).float(), ok, iq.abs().masked_fill(~ok, 0).float(), c
    return (*result, (delta_sum/c.clamp_min(1)).float()) if audit else result


@dataclass
class Events:
    e: Tensor
    rho: Tensor
    o: Tensor
    target_ok: Tensor
    t_state: Tensor  # 0 no upstream; 1 incomplete; 2 complete/zero contribution; 3 complete/positive
    o_ok: Tensor
    power: Tensor
    reference_power: Tensor
    reference_count: Tensor
    contribution: Tensor
    reference_ok: Tensor
    target_count: Tensor
    pair_count: Tensor
    concentration: Tensor
    raw_diff: Tensor  # RF squared, for amplitude audit only

    @property
    def mode(self):
        return self.t_state * 2 + self.o_ok.long()


def read_events(batch, anchors, scale):
    x, off, live, power, ok, up, up_ok, up_count = measure_windows(batch, anchors)
    logp = lambda p: p.clamp_min(scale.floor).log()
    d = ((logp(up)-scale.upstream_base)/scale.upstream_scale).clamp_min(0).masked_fill(~up_ok, 0)
    k = torch.arange(ok.shape[-1], device=x.device)
    needed = (k[:, None] > k[None, :]) & batch.interface_mask[:, None, :]
    has = needed.any(-1)
    complete = has & ((~needed) | up_ok[:, None, :]).all(-1)
    total = (d[:, None, :] * needed).sum(-1)
    state = has.long() + complete.long() + (complete & (total > 0)).long()
    rho = (total / (1 + total)).masked_fill(~complete, 0)
    o, o_ok, concentration, pairs, raw_diff = morphology(x, off, live, scale, audit=True)
    o_ok &= ok
    return Events(((logp(power)-scale.target_center)/scale.target_scale).masked_fill(~ok,0),
                  rho, o.masked_fill(~o_ok[...,None],0), ok, state, o_ok, power, up, up_count,
                  d, up_ok, live.sum(-1), pairs, concentration, raw_diff)
