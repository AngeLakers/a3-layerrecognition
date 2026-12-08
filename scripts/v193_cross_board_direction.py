"""Run v1.9.3 signed RF difference, shape, and block/board transfer checks."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import auc

from v193_rf_identifiability import (
    FOLDS, all_pairs, balanced_indices, curve, expected_tpr, features, fit,
    load_context, panel_weights, predict, sha, threshold_under, write_json,
)


VIEWS = ("target", "target_after", "full", "spectrum")
REGIONS = ("pre", "target", "post", "full")
BLOCK_MM = 4.
GUARD_MM = 1.
REQUIRED = 10


def load_panel(archive, geometry, k, target, lo, hi):
    frames = []
    for fold in FOLDS:
        path = archive/f"{fold}_K{k}_I{target+1}_{lo:0{k}b}_{hi:0{k}b}.npz"
        with np.load(path, allow_pickle=False) as z:
            data = pd.DataFrame({key:z[key] for key in ("board","source_row","row_index","label","weight","cell")})
        frames.append(data)
    combined = pd.concat(frames, ignore_index=True)
    panel = combined.drop_duplicates(["board","source_row"]).reset_index(drop=True)
    duplicate = combined.duplicated(["board","source_row"], keep=False)
    if duplicate.any():
        variation = combined[duplicate].groupby(["board","source_row"])[["row_index","label","weight","cell"]].nunique()
        assert (variation == 1).all().all()
    xy = np.empty((len(panel), 2))
    for name, inds in panel.groupby("board").indices.items():
        b = geometry[name]
        rows = panel.row_index.to_numpy()[inds]
        xy[inds] = b["xy"][rows]
        np.testing.assert_array_equal(b["spans"]["source_row"][rows], panel.source_row.to_numpy()[inds])
    panel["x_mm"], panel["y_mm"] = xy.T
    return panel


def regions(center, length):
    a = int(np.ceil(center-80))
    b = a+160
    return dict(pre=slice(0,a),target=slice(a,b),post=slice(b,length),full=slice(0,length))


def cosine(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-15 else np.nan


def amplitude_shape(mean, fs):
    energy = np.cumsum(mean*mean)
    lo, hi = np.searchsorted(energy, energy[-1]*np.array([.05,.95]))
    spec = abs(np.fft.rfft(mean*np.hanning(len(mean)),n=1024))
    hz = np.fft.rfftfreq(1024,1/fs)
    band = (hz>=2e6) & (hz<=12e6)
    return {"median_energy_width_ns": (hi-lo)*1e9/fs,
            "dominant_period_ns": 1e9/hz[band][spec[band].argmax()]}


def shape_fit(a, b, max_shift=24):
    # Every candidate is scored on these same samples of the positive mean.
    reach=min(max_shift,(len(a)-20)//2)
    if reach<1:
        return {}
    source=b[reach:-reach]
    total=np.sum((source-a[reach:-reach])**2)
    if total<=1e-20:
        return {}
    candidates=[]
    for lag in range(-reach, reach+1):
        ref=a[reach-lag:len(a)-reach-lag]
        square=ref@ref
        gain=(ref@source)/square if square>1e-20 else 0.
        nonneg=max(0.,gain)
        candidates.append((lag,gain,np.sum((source-nonneg*ref)**2),np.sum((source-gain*ref)**2)))
    zero=candidates[reach]
    result=dict(amplitude_only_relative_residual=zero[2]/total, zero_lag_signed_gain=zero[1])
    for cap in (8,24):
        subset=[entry for entry in candidates if abs(entry[0])<=cap]
        positive=min(subset,key=lambda q:(q[2],abs(q[0])))
        signed=min(subset,key=lambda q:(q[3],abs(q[0])))
        result.update({f"positive_lag_{cap}":positive[0],f"positive_gain_{cap}":max(0.,positive[1]),
                       f"signed_lag_{cap}":signed[0],f"signed_gain_{cap}":signed[1],
                       f"positive_residual_{cap}":positive[2]/total,f"signed_residual_{cap}":signed[3]/total})
    return result


def mean_wave(b, frame, w):
    y = frame.label.to_numpy()
    return [np.average(b[y==i],axis=0,weights=w[y==i]) for i in (0,1)]


def direction_and_shape(panel, geometry, k, target, meta, output):
    metrics,directions,archive,curves = [],[],{},{}
    for name, frame in panel.groupby("board"):
        geom = geometry[name]
        center, fs = geom["centers"][target], geom["fs"]
        masks = regions(center, geom["length"])
        span = geom["spans"][frame.row_index.to_numpy()]
        y = frame.label.to_numpy()
        native_time = (np.arange(geom["length"])-center)/fs
        if len(np.unique(y)) != 2:
            continue
        local_stats={}
        for arm in ("A","Z"):
            assert (span[arm+"_length"]==geom["length"]).all()
            x = geom["rf"][span[arm+"_start"][:,None] + np.arange(geom["length"])] / geom["divisor"]
            for support in ("board","matched_4x4"):
                weights, cells = panel_weights(frame,support=="matched_4x4")
                if not weights[y==0].sum() or not weights[y==1].sum():
                    continue
                means = mean_wave(x,frame,weights)
                delta = means[1]-means[0]
                curves[arm,support,name]=(native_time,delta,masks)
                save=f"{arm}__{support}__{name}"
                archive[save+"__time_s"] = native_time
                archive[save+"__means"] = means
                archive[save+"__delta"] = delta
                full_energy=float(delta@delta/fs)
                for region, inds in masks.items():
                    mu0,mu1 = (m[inds] for m in means)
                    d = mu1-mu0
                    row=dict(**meta,board=name,arm=arm,support=support,region=region,
                             n0=int(sum((weights>0)&(y==0))),n1=int(sum((weights>0)&(y==1))),cells=cells,
                             D=float(d@d/fs),D_share=float(d@d/fs/full_energy) if full_energy else None,
                             wave_cosine=cosine(mu0,mu1))
                    if arm=="A":
                        if region not in local_stats:
                            region_x = x[:,inds]
                            rss=np.einsum("ij,ij->i",region_x,region_x,dtype=np.float64)
                            local_stats[region]=(np.sqrt(rss/region_x.shape[1]),np.max(region_x,axis=1),
                                                 -np.min(region_x,axis=1))
                        rms,positive,negative = local_stats[region]
                        statistics=dict(rms=rms,peak=np.maximum(positive,negative),
                                        positive_peak=positive,negative_peak_abs=negative)
                        good=weights>0
                        rx=curve(y[good],rms[good],weights[good])
                        row["ascending_rms_auc"]=auc(rx[0],rx[1])
                        for label in (0,1):
                            take=y==label
                            for key, val in statistics.items():
                                row[f"{key}_{label}"]=np.average(val[take],weights=weights[take])
                            mu=(mu0,mu1)[label]
                            row[f"positive_peak_ns_{label}"]=native_time[inds][np.argmax(mu)]*1e9
                            row.update({f"{key}_{label}":v for key,v in amplitude_shape(mu,fs).items()})
                        row.update(shape_fit(mu0,mu1))
                    metrics.append(row)
    for arm in ("A","Z"):
        for scope in ("board","matched_4x4"):
            names=[name for a,s,name in curves if (a,s)==(arm,scope)]
            for first, second in combinations(names,2):
                t1,x1,mask1=curves[arm,scope,first]
                t2,x2,mask2=curves[arm,scope,second]
                fs=geometry[first]["fs"]
                assert fs==geometry[second]["fs"]
                for region in REGIONS:
                    m1,m2=mask1[region],mask2[region]
                    start=max(t1[m1][0],t2[m2][0])
                    stop=min(t1[m1][-1],t2[m2][-1])
                    seq=np.arange(np.ceil(start*fs),np.floor(stop*fs)+1)/fs
                    a,b=np.interp(seq,t1,x1),np.interp(seq,t2,x2)
                    row=dict(**meta,arm=arm,support=scope,region=region,board_i=first,board_j=second,
                             shared_samples=len(seq),cosine=cosine(a,b))
                    for cap in (8,24):
                        if len(seq)>2*cap+16:
                            core=b[cap:-cap]
                            score=[cosine(a[cap-lag:len(a)-cap-lag],core) for lag in range(-cap,cap+1)]
                            if np.isfinite(score).any():
                                pos=int(np.nanargmax(score))
                                row.update({f"core_cosine_{cap}":score[cap],
                                            f"best_cosine_{cap}":score[pos],
                                            f"best_lag_{cap}":pos-cap})
                    directions.append(row)
    np.savez_compressed(output/(meta["code"]+"_MEANS.npz"),**archive)
    return metrics,directions


def metrics_at2(y, score, weight):
    flags=weight>0
    y,score,weight=y[flags],score[flags],weight[flags]
    out=dict(n0=int(sum(y==0)),n1=int(sum(y==1)),auc=None,recall_2pct=None,
             fpr_deterministic=None,recall_deterministic=None)
    if out["n0"] and out["n1"]:
        rc=curve(y,score,weight)
        fpr,tpr,_=threshold_under(rc,.02)
        out.update(auc=auc(rc[0],rc[1]),recall_2pct=expected_tpr(rc,.02),
                   fpr_deterministic=fpr,recall_deterministic=tpr)
    return out


def spatial_folds(frame, origin):
    xy=frame[["x_mm","y_mm"]].to_numpy()
    tiles=np.floor((xy-origin)/BLOCK_MM).astype(int)
    _, inverse=np.unique(tiles,axis=0,return_inverse=True)
    if len(set(inverse))<4 or len(set(frame.label))<2:
        return
    # Assign large blocks first, balancing each state's count across folds.
    # A fold receives whole tiles even when the two states occupy disjoint tiles.
    counts=np.zeros((inverse.max()+1,2),dtype=float)
    np.add.at(counts,(inverse,frame.label.to_numpy()),1)
    mass=counts/counts.sum(axis=0)
    rng=np.random.default_rng(23)
    order=np.lexsort((rng.random(len(mass)),-mass.max(axis=1)))
    assigned=np.empty(len(mass),dtype=int)
    totals=np.zeros((4,2))
    for tile in order:
        penalty=((totals+mass[tile])**2-totals**2).sum(axis=1)
        choice=int(np.argmin(penalty))
        assigned[tile]=choice
        totals[choice]+=mass[tile]
    fold_ids=assigned[inverse]
    for i in range(1,5):
        test=np.flatnonzero(fold_ids==i-1)
        learn=np.flatnonzero(fold_ids!=i-1)
        if not len(test):
            continue
        distance=cKDTree(xy[test]).query(xy[learn])[0]
        initial=len(learn)
        learn=learn[distance>=GUARD_MM]
        assert set(inverse[learn]).isdisjoint(inverse[test])
        yield i,frame.index.to_numpy()[learn],frame.index.to_numpy()[test],initial-len(learn),              int(len(set(inverse[learn]))),int(len(set(inverse[test])))


def enough(panel):
    return min(sum(panel.label==0),sum(panel.label==1))>=REQUIRED


def classify(panel, geom, target, meta, out):
    collection=features(panel,geom,target,"A",VIEWS)
    board_frame={name:frame for name,frame in panel.groupby("board",sort=True)}
    valid=[name for name,frame in board_frame.items() if enough(frame)]
    transfer, collective, paired, audits=[],[],[],[]
    saved={}
    for name in valid:
        other=panel[panel.board.isin(set(valid)-{name})]
        train=balanced_indices(other,128,23)
        target_frame=board_frame[name]
        truth=target_frame.label.to_numpy()
        weights={case:panel_weights(target_frame,case=="matched_4x4")[0]
                 for case in ("board","matched_4x4")}
        if not len(train):
            continue
        assert name not in set(panel.board.to_numpy()[train])
        joint={}
        own_train=balanced_indices(target_frame,128,23)
        for view in VIEWS:
            x=collection[view]
            model=fit("LR",x[train],panel.label.to_numpy()[train])
            joint[view]=predict(model,x[target_frame.index])
            for scope,mass in weights.items():
                collective.append(dict(**meta,board=name,view=view,support=scope,train_boards=len(valid)-1,
                    train_n=len(train),**metrics_at2(truth,joint[view],mass)))
            own=fit("LR",x[own_train],panel.label.to_numpy()[own_train])
            scaler, classifier=tuple(own.named_steps.values())
            direction=classifier.coef_[0]/scaler.scale_
            intercept=classifier.intercept_[0]-direction@scaler.mean_
            saved[f"{name}__transfer__{view}__coefficients"]=np.r_[intercept,direction]
            saved[f"{name}__transfer__source_row"]=panel.source_row.to_numpy()[own_train]
            for dst,df in board_frame.items():
                if dst==name or dst not in valid:
                    continue
                score=predict(own,x[df.index])
                mass=df.weight.to_numpy(dtype=float)
                transfer.append(dict(**meta,from_board=name,to_board=dst,fold="one_fit",view=view,
                    **metrics_at2(df.label.to_numpy(),score,mass)))
        for origin in (0.,2.):
            for fold, fitting, testing, buffered, n_fit_blocks, n_test_blocks in spatial_folds(target_frame,origin):
                test=panel.loc[testing]
                eligible=enough(panel.loc[fitting]) and enough(test)
                audits.append(dict(**meta,board=name,origin=origin,fold=fold,eligible=eligible,
                    test_n0=int(sum(test.label==0)),test_n1=int(sum(test.label==1)),
                    fit_n0=int(sum(panel.label.to_numpy()[fitting]==0)),
                    fit_n1=int(sum(panel.label.to_numpy()[fitting]==1)),
                    buffered=buffered,fit_blocks=n_fit_blocks,test_blocks=n_test_blocks))
                if not eligible:
                    continue
                picked=balanced_indices(panel.loc[fitting],128,23)
                assert set(picked).isdisjoint(testing)
                minimum=float(np.min(cKDTree(test[["x_mm","y_mm"]]).query(panel.loc[picked,["x_mm","y_mm"]])[0]))
                assert minimum >= GUARD_MM
                label=test.label.to_numpy()
                positions=target_frame.index.get_indexer(testing)
                tag=f"{name}__{int(origin)}__{fold}"
                saved[tag+"__source_row"]=test.source_row.to_numpy()
                saved[tag+"__label"]=label
                saved[tag+"__fit_source_row"]=panel.source_row.to_numpy()[picked]
                for view in VIEWS:
                    x=collection[view]
                    own=fit("LR",x[picked],panel.label.to_numpy()[picked])
                    s0=predict(own,x[testing])
                    s1=joint[view][positions]
                    saved[tag+"__"+view+"__within"]=s0
                    saved[tag+"__"+view+"__lobo"]=s1
                    masses={case:panel_weights(test,case=="matched_4x4")[0]
                            for case in ("board","matched_4x4")}
                    for mode,score in (("within",s0),("lobo",s1)):
                        for scope,mass in masses.items():
                            paired.append(dict(**meta,board=name,origin=origin,fold=fold,view=view,mode=mode,
                                               support=scope,min_fit_test_mm=minimum,
                                               **metrics_at2(label,score,mass)))
                    if origin:
                        continue
                    scaler, classifier=tuple(own.named_steps.values())
                    direction=classifier.coef_[0]/scaler.scale_
                    intercept=classifier.intercept_[0]-direction@scaler.mean_
                    np.testing.assert_allclose(x[testing]@direction+intercept,s0,atol=2e-6)
                    saved[tag+"__"+view+"__coefficients"]=np.r_[intercept,direction]
    np.savez_compressed(out/(meta["code"]+"_BLOCK_SCORES.npz"),**saved)
    return collective,paired,transfer,audits


def run_one(spec, archive, geom, out, reuse):
    k,target,lo,hi=spec
    code=f"K{k}_I{target+1}_{lo:0{k}b}_{hi:0{k}b}"
    meta=dict(K=k,target=target+1,pair=f"{lo:0{k}b}↔{hi:0{k}b}",code=code)
    panel=load_panel(archive,geom,k,target,lo,hi)
    if reuse is None:
        curves,shape=direction_and_shape(panel,geom,k,target,meta,out)
    else:
        copyfile(reuse/f"{code}_MEANS.npz",out/f"{code}_MEANS.npz")
        curves,shape=[],[]
    collective,paired,transfer,audits=classify(panel,geom,target,meta,out)
    return curves,shape,collective,paired,transfer,audits


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--reuse-wave-analysis",type=Path)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=False)
    version=args.root/"experiments/v193_dataalign_rf_20261207"
    archive=version/"rf_identifiability_20261207/results"
    _,geom=load_context(version/"dataset")
    keys=("REGION_SHAPE","DIRECTION_COSINE","LOBO_FULL","BLOCK_PAIRED","SINGLE_BOARD_TRANSFER","BLOCK_SUPPORT")
    frames={key:[] for key in keys}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks={spec:pool.submit(run_one,spec,archive,geom,args.out,args.reuse_wave_analysis) for spec in all_pairs()}
        for spec,task in tasks.items():
            for key,rows in zip(keys,task.result()):
                frames[key].extend(rows)
            print(spec,flush=True)
    tables={k:pd.DataFrame(v) for k,v in frames.items()}
    if args.reuse_wave_analysis is not None:
        for key in ("REGION_SHAPE","DIRECTION_COSINE"):
            tables[key]=pd.read_csv(args.reuse_wave_analysis/(key+".csv"),float_precision="round_trip")
    for k,df in tables.items():
        df.to_csv(args.out/(k+".csv"),index=False,encoding="utf-8-sig")
    metrics=["auc","recall_2pct"]
    primary=tables["BLOCK_PAIRED"]
    required=["K","target","pair","board","origin","fold","view","support"]
    w=primary[primary["mode"]=="within"]
    cross=primary[primary["mode"]=="lobo"]
    joined=w.merge(cross,on=required,validate="one_to_one",suffixes=("_within","_lobo"))
    for key in ("n0","n1"):
        np.testing.assert_array_equal(joined[key+"_within"],joined[key+"_lobo"])
    info=joined.groupby([x for x in required if x!="fold"]).agg(
       valid_folds=("auc_within","count"),n0=("n0_within","sum"),n1=("n1_within","sum"),
       within_auc=("auc_within","mean"),lobo_auc=("auc_lobo","mean"),
       within_recall=("recall_2pct_within","mean"),lobo_recall=("recall_2pct_lobo","mean")).reset_index()
    info.to_csv(args.out/"BOARD_PAIRED_SUMMARY.csv",index=False,encoding="utf-8-sig")
    trans=tables["SINGLE_BOARD_TRANSFER"].groupby(["K","target","pair","view","from_board","to_board"])[metrics].mean()
    trans.to_csv(args.out/"TRANSFER_MATRIX.csv",encoding="utf-8-sig")
    write_json(args.out/"VERIFY.json",dict(state_pairs=len(list(all_pairs())),models=["LR"],pca=False,
         read_scope="only archived development validation point IDs, independent of fold test roles",
         spatial_grid_mm=BLOCK_MM,buffer_mm=GUARD_MM,minimum_paired_fit_test_distance_mm=float(primary.min_fit_test_mm.min()),
         reused_wave_analysis=bool(args.reuse_wave_analysis),
         direction_rows=len(tables["DIRECTION_COSINE"]),within_lobo_paired_rows=len(joined),
         fit_views=VIEWS,source_sha256=sha(__file__),files={p.name:sha(p) for p in sorted(args.out.iterdir())}))


if __name__=="__main__":
    main()
