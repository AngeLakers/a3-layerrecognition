"""Run the four-arm, untrained engineering readback on registered development RF."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from a3_ultrasound.data.epoch_sampling import use_epoch
from a3_ultrasound.models.prafe_v194 import Learning, Measurement, Alignment, historical_local, fuse
from a3_ultrasound.models.prafe_v194_events import EventScale, measure_windows, read_events
from a3_ultrasound.prafe_run import (load_panels, bind_registered_front_alignment, anchors_for,
                                      setup, read_json, write_json, fingerprint)


def prepare(panel, ids, reader):
    batch = panel.make_batch(ids, device="cpu")
    return reader.apply(panel, ids, batch, anchors_for(panel, ids, batch))


def groups(panel, n):
    for shard_id, shard in enumerate(panel.shards):
        rows = np.flatnonzero(panel.refs[:, 0] == shard_id)
        if len(rows):
            yield shard["entity"], rows[np.linspace(0, len(rows)-1, min(n,len(rows)), dtype=int)]


def source_scale(panel, reader, opts, approved):
    if not panel.training or {s["entity"] for s in panel.shards} != set(approved):
        raise ValueError("Event calibration requires just this fold's registered source panel")
    floor, fs = opts["power_floor"], opts["fs_hz"]
    if fs != reader.manifest["sampling_rate_hz"] or floor <= 0:
        raise ValueError("Invalid sampling or RF floor")
    lower, upper = opts["frequency_band_hz"]
    if not 0 < lower < upper < fs / 2:
        raise ValueError("Invalid frequency search band")
    rows, used = [], {}
    for board, ids in groups(panel, opts["source_rows_per_board"]):
        batch, anchors = prepare(panel, ids, reader)
        x, _, valid, target, ok, up, uok, _ = measure_windows(batch, anchors)
        tp = target[ok].clamp_min(floor).log().numpy()
        rp = up[uok].clamp_min(floor).log().numpy()
        peaks = []
        for vals, live in zip(x[ok], valid[ok], strict=True):
            at = live.nonzero().flatten()
            if len(at) < 4 or int(at[-1]-at[0]+1) != len(at):
                continue
            s = vals[live].double().numpy()
            if np.mean(s*s) <= floor:
                continue
            spec = abs(np.fft.rfft((s-s.mean()) * np.hanning(len(s)), 512))
            freq = np.fft.rfftfreq(512, 1/fs)
            use = (freq >= lower) & (freq <= upper)
            if not np.any(use):
                raise ValueError("Frequency band contains no FFT bin")
            if spec[use].max() > 0:
                peaks.append(freq[use][np.argmax(spec[use])])
        if not (len(tp) and len(rp) and peaks):
            raise ValueError("No supported event statistics on a calibration board")
        # Board-balanced summaries, no defect labels or evaluation rows.
        rows.append([np.quantile(rp,.25), np.quantile(rp,.75)-np.quantile(rp,.25),
                     np.median(tp), np.quantile(tp,.75)-np.quantile(tp,.25), np.median(peaks)])
        used[board] = [int(panel.shards[int(s)]["arrays"]["source_row"][j]) for s,j in panel.refs[ids]]
    if set(used) != set(approved):
        raise ValueError("Missing source board in event calibration")
    b, s, center, spread, f0 = map(float,np.median(rows,axis=0))
    return EventScale(floor,b,s,center,spread,fs,f0,opts["edge"]), used


@torch.inference_mode()
def run(config_path, pointer_path, view, fold, dest):
    cfg, pointer = read_json(config_path), read_json(pointer_path)
    if cfg["scope"] != "engineering_only" or cfg["version"] != "v194-engineering-1":
        raise ValueError("Engineering config required")
    inputs = Path(pointer["configs"][view][fold])
    if fingerprint(inputs) != pointer["config_sha256"][view][fold]:
        raise ValueError("Fold input fingerprint mismatch")
    seed = cfg["seed"]
    setup(seed)
    conf, roles, sig, src, val = load_panels(inputs, fold, seed, front_alignment=True)
    if set(roles["train"]) & set(roles["validation"]):
        raise ValueError("Source and validation overlap")
    use_epoch(src, conf["epoch_selection_root"], 1, seed=seed, catalog_signature=sig)
    reader = bind_registered_front_alignment(inputs)
    if reader.variant != view:
        raise ValueError("Unexpected RF view")
    reader.bind(sig, src, val)
    scale, source = source_scale(src, reader, cfg["measurement"], roles["train"])
    b = Learning(cfg["model"]).eval()
    old = historical_local(cfg["model"]).eval()
    # Same initial context representation for the two architecture checks.
    old.frontend.load_state_dict(b.encoder.state_dict())
    p = Measurement().eval()
    align = Alignment(**cfg["diagnostic_fusion"])
    rows = []
    for board, ids in groups(val, 3):
        batch, anchors = prepare(val, ids, reader)
        v = read_events(batch, anchors, scale)
        b_raw, old_raw = b(batch), old(batch,anchors).logits
        p_raw, pv = p(batch, v)
        ba, pa, score, fallback = fuse(b_raw,p_raw,pv,batch.interface_mask,align)
        # Separate arithmetic check under explicitly simulated coverage, never a prediction.
        _, _, simulated, _ = fuse(b_raw,p_raw,v.target_ok,batch.interface_mask,align)
        for i, data_id in enumerate(ids):
            sid, j = val.refs[data_id]
            key = int(val.shards[int(sid)]["arrays"]["source_row"][j])
            for k in batch.interface_mask[i].nonzero().flatten().tolist():
                ok = bool(pv[i,k])
                rows.append(dict(board=board,source_row=key,k=k+1,K=int(batch.interface_mask[i].sum()),
                    old_logit=float(old_raw[i,k]),b_logit=float(b_raw[i,k]),
                    p_candidate=float(p_raw[i,k]) if v.target_ok[i,k] else None,
                    p_logit=float(p_raw[i,k]) if ok else None,b_aligned=float(ba[i,k]),
                    p_aligned=float(pa[i,k]) if ok else None,f_score=float(score[i,k]),
                    fallback=bool(fallback[i,k]), reason="available" if ok else
                    ("untrained_mode" if v.target_ok[i,k] else "invalid_target"),
                    mode=int(v.mode[i,k]),target_valid=bool(v.target_ok[i,k]),o_valid=bool(v.o_ok[i,k]),
                    t_state=int(v.t_state[i,k]),o=v.o[i,k].tolist() if v.o_ok[i,k] else None,
                    concentration=float(v.concentration[i,k]),pairs=int(v.pair_count[i,k]),
                    raw_diff_energy=float(v.raw_diff[i,k]) if v.o_ok[i,k] else None,
                    target_count=int(v.target_count[i,k]),power=float(v.power[i,k]),e=float(v.e[i,k]),
                    rho=float(v.rho[i,k]),upstream=[dict(n=int(v.reference_count[i,j]),
                        valid=bool(v.reference_ok[i,j]),power=float(v.reference_power[i,j]),
                        d=float(v.contribution[i,j]) if v.reference_ok[i,j] else None) for j in range(k)],
                    simulated_mix=float(simulated[i,k])))
    if not rows or len({(r["board"],r["source_row"],r["k"]) for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate engineering rows")
    write_json(dest,dict(version=cfg["version"],scope="untrained_engineering_only",fold=fold,view=view,
        trained=False,outer=False,weights_are_random=True,alignment_status="diagnostic_identity_unfitted",
        calibration_order=["align_source_logits","lock_weight","lock_threshold"],threshold=None,
        input_sha256=fingerprint(inputs),model_config_sha256=fingerprint(config_path),seed=seed,
        event_scale=asdict(scale),phase_lag=scale.lag,source_rows=source,diagnostic_alignment=asdict(align),
        clipped_status="unknown_adc_rails_after_lp20",gain_status="not_corrected",rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--fold",choices=[f"F{i}" for i in range(1,6)],required=True)
    parser.add_argument("--view",choices=["A","Z","A+jitter"],default="A")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    run(args.config,args.input,args.view,args.fold,args.output)


if __name__ == "__main__":
    main()
