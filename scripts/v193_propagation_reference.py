"""Finite pressure-wave paths and matched v1.9.3 native-window contrasts."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from v193_rf_identifiability import FOLDS, load_context, panel_weights, read, sha, write_json

F0 = 5e6
CHI_GOOD = 100.
RATIO = .055
BASE = ("residual_1", 1., 3, 0., RATIO)
SCENARIOS = (BASE, ("open", 0., 3, 0., RATIO), ("residual_0p3", .3, 3, 0., RATIO),
             ("residual_3", 3., 3, 0., RATIO), ("pulse_5", 1., 5, 0., RATIO),
             ("loss_1dB_per_us", 1., 3, 1., RATIO), ("free_back", 1., 3, 0., 0.))
REGIONS = ("pre", "target", "post", "full")
MAX_HALF = 5 / (2 * F0)


@dataclass(frozen=True)
class PathRecord:
    events: tuple
    counts: tuple
    delay: float

    @property
    def key(self):
        return " ".join(f"{action}{idx}{'d' if direction > 0 else 'u'}"
                        for action, idx, direction in self.events)


def enumerate_paths(one_way, limit):
    k = len(one_way) - 1
    paths = [PathRecord((("R", 0, 1),), (0,) * (k + 1), 0.)]

    def walk(idx, direction, events, counts):
        elapsed = float(counts @ one_way)
        if elapsed > limit + 1e-15:
            return
        if idx == 0:
            paths.append(PathRecord(events + (("T", 0, -1),), tuple(counts), elapsed))
        else:
            if idx <= k:
                next_layer = min(idx, idx + direction)
                changed = counts.copy()
                changed[next_layer] += 1
                walk(idx + direction, direction, events + (("T", idx, direction),), changed)
        reflected = counts.copy()
        reflected[min(idx, idx-direction)] += 1
        walk(idx-direction, -direction, events + (("R", idx, direction),), reflected)

    visits = np.zeros(k + 1, dtype=int)
    visits[0] = 1
    walk(1, 1, (("T", 0, 1),), visits)
    return sorted(paths, key=lambda p: (p.delay, p.key))


def scatter(s, state, bad, rear):
    k = len(state)
    r0 = (1 - RATIO) / (1 + RATIO)
    coeff = {("R", 0, 1): r0, ("R", 0, -1): -r0,
             ("T", 0, 1): 1+r0, ("T", 0, -1): 1-r0,
             ("R", k+1, 1): (rear-1)/(rear+1)}
    for j, bit in enumerate(state, 1):
        chi = (bad if bit == "1" else CHI_GOOD) * 2*np.pi*F0
        r, t = -s/(chi+s), chi/(chi+s)
        for direction in (-1, 1):
            coeff[("R", j, direction)] = r
            coeff[("T", j, direction)] = t
    return coeff


def group(path, k):
    touched = {idx for _, idx, _ in path.events}
    n_reflect = sum(action == "R" for action, _, _ in path.events)
    if k not in touched:
        return "upstream_only"
    if k + 1 in touched:
        return "backwall"
    if n_reflect == 1:
        return "direct"
    return "target_reverberation"


def chain_frequency(coeff, path):
    result = 1.
    for action in path.events:
        result = result * coeff[action]
    return result


def reference_recursion(s, one_way, coeff, gamma):
    k = len(one_way) - 1
    r = coeff[("R", k+1, 1)]
    for j in range(k, 0, -1):
        q = r * np.exp(-2*(s+gamma)*one_way[j])
        rk, tk = coeff[("R", j, 1)], coeff[("T", j, 1)]
        r = rk + tk*tk*q/(1-rk*q)
    q = r * np.exp(-2*(s+gamma)*one_way[0])
    r0 = coeff[("R", 0, 1)]
    return r0 + (1-r0*r0)*q/(1+r0*q)


def windows(meta, geometry, k):
    left = int(np.ceil(geometry["centers"][k-1] - 80))
    right = left + 160
    length = geometry["length"]
    assert 0 <= left < right < length
    return {"pre": slice(0, left), "target": slice(left, right), "post": slice(right, length),
            "full": slice(0, length)}


def input_info(dataset, geometry):
    m = read(dataset / "RF_VIEW_MANIFEST.json")
    c = read(dataset / "configs/A/F1.json")
    t = {a["board"]: a for a in read(c["timebase_calibration_path"])["rows"]}
    return {b: (np.r_[round(t[b]["t_start"]["median"]), t[b]["selected_tau"],
                      m["boards"][b]["backwall_center"]], m["policy"]["left_samples"]) for b in geometry}


def metrics(delta, aperture, fs):
    d = delta[..., aperture]
    return np.sum(d*d, axis=-1)/fs


def compare_empirical(source, output, geometry, info):
    records = []
    shapes = {}
    for name in geometry:
        k = len(geometry[name]["centers"])
        assert k in (2, 3)
    for fold in FOLDS:
        for k in (2, 3):
            for s in range(0, 2**k, 2):
                low, high = f"{s:0{k}b}", f"{s+1:0{k}b}"
                with np.load(source / f"{fold}_K{k}_I{k}_{low}_{high}.npz", allow_pickle=False) as z:
                    frame = pd.DataFrame({key:z[key] for key in ("board","source_row","row_index","label","weight","cell")})
                for name, p in frame.groupby("board"):
                    b = geometry[name]
                    n, left = info[name]
                    spans = b["spans"][p.row_index.to_numpy()]
                    np.testing.assert_array_equal(spans["source_row"], p.source_row)
                    assert (spans["A_length"] == b["length"]).all()
                    x = b["rf"][spans["A_start"][:, None] + np.arange(b["length"])] / b["divisor"]
                    assert np.isfinite(x).all()
                    for matched in (False, True):
                        mass, cells = panel_weights(p, matched)
                        label = p.label.to_numpy()
                        m0, m1 = (mass[label == i].sum() for i in (0, 1))
                        if not (m0 and m1):
                            continue
                        means = [np.average(x[label == i], weights=mass[label == i], axis=0) for i in (0, 1)]
                        delta = means[1] - means[0]
                        w = windows(n, b, k)
                        d = {r: float(metrics(delta, w[r], b["fs"])) for r in REGIONS}
                        assert np.isclose(sum(d[r] for r in REGIONS[:3]), d["full"], rtol=1e-12, atol=1e-20)
                        scope = "matched_4x4" if matched else "board"
                        key = f"{fold}_{name}_{low}_{high}_{scope}"
                        shapes[key] = delta
                        records.append(dict(fold=fold, board=name, K=k, pair=f"{low}↔{high}", support=scope,
                         n0=int(sum((label==0)&(mass>0))), n1=int(sum((label==1)&(mass>0))), common_cells=cells,
                         **{f"D_{r}":d[r] for r in REGIONS},
                         target_share=d["target"]/d["full"], post_share=d["post"]/d["full"]))
    pd.DataFrame(records).to_csv(output / "MEASURED_DIFFERENCE.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(output / "MEASURED_DELTA.npz", **shapes)
    return pd.DataFrame(records)


def sinc_grid(board, geom, n, timing, paths, tables, archive):
    fs = geom["fs"]
    k = len(n) - 2
    view_n = np.arange(geom["length"]) + timing
    view_t = (view_n - n[0]) / fs
    one_way = np.diff(n)/(2*fs)
    assert np.all(one_way > 0)
    if len({p.key for p in paths}) != len(paths):
        raise ValueError("Duplicate ray histories")
    primary = {j: next(p for p in paths if p.key == " ".join(
        [*(f"T{i}d" for i in range(j)),f"R{j}d",*(f"T{i}u" for i in range(j-1,-1,-1))]))
        for j in range(1,k+2)}
    for j, p in primary.items():
        assert abs(p.delay - (n[j]-n[0])/fs)<1e-15
    delay = np.array([p.delay for p in paths])
    for j in range(1,k+1):
        wj = windows(n, geom, j)
        for p in paths:
            center = n[0] + p.delay*fs
            half = 3/(2*F0)*fs
            begin, end = center-half, center+half
            overlap = {key:max(0.,min(end, timing+w.stop)-max(begin,timing+w.start))/(2*half)
                       for key,w in wj.items()}
            tables["path"].append(dict(board=board,K=k,target=j,path=p.key,
                    reflected=" ".join(str(i) for action,i,_ in p.events if action=="R"),
                    transmitted=" ".join(str(i) for action,i,_ in p.events if action=="T"),
                    tau_s=p.delay,arrival_sample=center,probe_support_first_sample=begin,
                    probe_support_last_sample=end,layer_traversals=" ".join(map(str,p.counts)),
                    target_collision=p.key != primary[j].key and abs(p.delay-primary[j].delay) < 3/F0,
                    **{key+"_pulse_fraction":v for key,v in overlap.items()}))
    w = windows(n, geom, k)
    archive[f"{board}_time_s"] = view_t
    archive[f"{board}_paths"] = np.array([p.key for p in paths])
    archivestates = {}
    max_eq, max_open, max_energy = 0., 0., 0.
    for scenario, bad, cycles, db, rear in SCENARIOS:
        pulse_half = cycles/(2*F0)
        use = np.flatnonzero(delay <= view_t[-1] + pulse_half + 1/fs)
        arrivals = delay[use]
        axs = [paths[i] for i in use]
        sigma = 7e5
        fft_n = 8192
        time = np.arange(fft_n)/fs
        f = np.fft.rfftfreq(fft_n,1/fs)
        s = sigma+2j*np.pi*f
        gamma = db/20*np.log(10)*1e6
        pulse = np.zeros(fft_n)
        period = time <= 2*pulse_half
        phase = time[period]-pulse_half
        pulse[period] = np.sin(2*np.pi*F0*phase)*np.cos(np.pi*phase/(2*pulse_half))**2
        pulse /= np.max(abs(pulse))
        g = np.fft.rfft(pulse*np.exp(-sigma*time))
        carrier = 2j*np.pi*F0
        propagation = np.exp(-(s[None,:]+gamma)*arrivals[:,None])
        target_path = axs.index(primary[k])
        states = {}
        coeffs = {}
        for q in range(2**k):
            state = f"{q:0{k}b}"
            coeff = scatter(s,state,bad,rear)
            narrow = scatter(carrier,state,bad,rear)
            c = np.stack([np.broadcast_to(chain_frequency(coeff,p),s.shape) for p in axs])
            a0 = np.array([chain_frequency(narrow,p)*np.exp(-gamma*p.delay) for p in axs])
            coeffs[state] = a0
            spectra = c * propagation * g
            rf = np.fft.irfft(spectra, n=fft_n, axis=1)
            query = view_t + pulse_half
            x = np.stack([np.interp(query,time,t,left=0) for t in rf])*np.exp(sigma*query)
            # Causal paths have zero support before the known source pulse onset.
            x[query[None,:]<arrivals[:,None]-1/fs] = 0.
            exact = np.fft.irfft(reference_recursion(s,one_way,coeff,gamma)*g,n=fft_n)
            exact = np.interp(query,time,exact,left=0)*np.exp(sigma*query)
            err = np.max(np.abs(x.sum(axis=0)-exact))
            # Fractional-delay interpolation and causal truncation differ by
            # tiny FFT sidelobes near the first nonzero sample of a path.
            if err > 1e-5:
                raise ValueError(f"Path/recursion mismatch {board} {scenario} {state}: {err}")
            max_eq = max(max_eq,float(err))
            states[state] = x
            if scenario == BASE[0]:
                archive[f"{board}_RF_{state}"] = x.sum(axis=0)
                for p,a in zip(axs,a0):
                    tables["coef"].append(dict(board=board,K=k,state=state,path=p.key,
                        abs_a=abs(a),a_real=a.real,a_imag=a.imag,phase_deg=np.angle(a,deg=True)))
        ref = abs(coeffs["0"*(k-1)+"1"][target_path]-coeffs["0"*k][target_path])
        for q in range(0,2**k,2):
            lo,hi = f"{q:0{k}b}",f"{q+1:0{k}b}"
            pair = f"{lo}↔{hi}"
            meta = dict(board=board,K=k,pair=pair,scenario=scenario)
            dp = states[hi]-states[lo]
            da = coeffs[hi][target_path]-coeffs[lo][target_path]
            total = dp.sum(axis=0)
            if scenario == "open" and q:
                max_open = max(max_open,float(np.max(np.abs(total))))
                assert np.max(np.abs(total)) <= 1e-15
            if scenario == BASE[0]:
                archive[f"{board}_{lo}_{hi}_delta"] = total
                archive[f"{board}_{lo}_{hi}_paths"] = dp
                archive[f"{board}_{lo}_{hi}_path_keys"] = np.array([p.key for p in axs])
            tables["direct"].append(dict(**meta,raw_abs_lo=abs(coeffs[lo][target_path]),
                 raw_abs_hi=abs(coeffs[hi][target_path]),abs_delta=abs(da),
                 abs_rel_clean=abs(da)/ref,phase_delta_deg=np.angle(da,deg=True) if abs(da)>1e-15 else None,
                 upstream_extra_group_delay_ns=(2*lo[:-1].count("1")/(2*np.pi*F0)*1e9 *
                     (bad/(1+bad**2)-CHI_GOOD/(1+CHI_GOOD**2))) if abs(da)>1e-15 else None))
            entities = np.array([group(p,k) for p in axs])
            for region, sl in w.items():
                pm = metrics(dp,sl,fs)
                d = float(metrics(total,sl,fs))
                contribution = np.einsum("pt,t->p",dp[:,sl],total[sl])/fs
                cross = d-pm.sum()
                error = abs(contribution.sum()-d)
                max_energy = max(max_energy,float(error))
                assert error < 1e-15
                tables["energy"].append(dict(**meta,window=region,D=d,sum_incoherent=float(pm.sum()),
                    cross_total=float(cross),cross_over_incoherent=float(cross/pm.sum()) if pm.sum() else None,
                    abs_peak_time_s=float(view_t[sl][np.argmax(abs(total[sl]))]) if d else None))
                for label in ("direct","upstream_only","target_reverberation","backwall"):
                    select = entities==label
                    sub = dp[select,sl].sum(axis=0)
                    tables["group"].append(dict(**meta,window=region,path_group=label,
                            D_group=float(sub@sub/fs),within_group_path_energy=float(pm[select].sum()),
                            signed_contribution=float(contribution[select].sum())))
                if scenario == BASE[0]:
                    for p, category, a, energy, signed in zip(axs,entities, coeffs[hi]-coeffs[lo],pm,contribution):
                        tables["parts"].append(dict(**meta,window=region,path=p.key,path_group=category,
                                tau_s=p.delay,abs_delta_a=abs(a),D_path=float(energy),signed_contribution=float(signed)))
    return max_eq,max_open,max_energy


def final_join(theory, observed, source, out):
    main = theory.query("scenario == 'residual_1'").pivot(index=["board","K","pair"],columns="window",values="D")
    main["model_post_share"] = main["post"]/main["full"]
    main["model_target_share"] = main["target"]/main["full"]
    stats = ["target_share","post_share"]
    waves = observed.groupby(["board","K","pair","support"])[stats].mean().reset_index()
    probes = pd.read_csv(source/"BOARD_MEAN.csv")
    relevant = probes.query("K==target and arm=='A' and budget==.02")
    performance = relevant.groupby(["board","K","pair","support","view"]).recall_matched.median().unstack()
    result = waves.merge(main[["model_post_share","model_target_share"]].reset_index(),on=["board","K","pair"])
    result = result.merge(performance[["target","target_after","full"]].reset_index(),on=["board","K","pair","support"])
    result.to_csv(out/"MODEL_MEASUREMENT_JOIN.csv",index=False,encoding="utf-8-sig")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=False)
    version=args.root/"experiments/v193_dataalign_rf_20261207"
    source=version/"rf_identifiability_20261207/results"
    _, geometry = load_context(version/"dataset")
    times=input_info(version/"dataset",geometry)
    observed=compare_empirical(source,args.out,geometry,times)
    keys=("path","coef","direct","energy","group","parts")
    names=("PATH_TABLE","PATH_COEFFICIENTS_5MHZ","DIRECT_REFLECTION","REGION_ENERGY",
           "PATH_GROUP_ENERGY","PATH_DIFFERENCES")
    values={key:[] for key in keys}
    archive={}
    receipts=[]
    for board,b in geometry.items():
        n,left=times[board]
        fs=b["fs"]
        limit=(left+b["length"]-1-n[0])/fs + MAX_HALF + 1/fs
        one_way=np.diff(n)/(2*fs)
        paths=enumerate_paths(one_way,limit)
        err, opened, closure=sinc_grid(board,b,n,left,paths,values,archive)
        receipts.append(dict(board=board,K=len(b["centers"]),timebase_samples=n.tolist(),
              capture_samples=b["length"],paths=len(paths),max_wave_recursion_error=err,
              max_open_difference=opened,max_energy_closure=closure))
        print(board,len(paths),flush=True)
    tables={}
    for k,name in zip(keys,names):
        tables[k]=pd.DataFrame(values[k])
        tables[k].to_csv(args.out/(name+".csv"),index=False,encoding="utf-8-sig")
    np.savez_compressed(args.out/"SIMULATED_RF_AND_PATH_DELTAS.npz",**archive)
    final_join(tables["energy"],observed,source,args.out)
    write_json(args.out/"VERIFY.json",dict(boards=receipts,rows={k:len(v) for k,v in tables.items()},
        measured_panel_rows=len(observed),config_sha256=sha(version/"dataset/INPUT.json"),
        stage1_summary_sha256=sha(source/"BOARD_MEAN.csv"),script_sha256=sha(__file__),
        assumptions=dict(frequency_hz=F0,chi_good=CHI_GOOD,front_ratio=RATIO,scenarios=SCENARIOS,
                         physical_phase_calibrated=False),
        outputs={p.name:sha(p) for p in sorted(args.out.iterdir())}))


if __name__=="__main__":
    main()
