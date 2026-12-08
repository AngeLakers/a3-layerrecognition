"""Independently read back negative controls and render geometry/front comparison."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v193_rf_identifiability import sha, write_json
from v193_rf_identifiability_summary import empirical
from v193_spatial_negative_control import BOARDS, signed_correlation


def verify(output):
    receipt=read_json(output/"VERIFY.json")
    for name,digest in receipt["files"].items():
        assert sha(output/name)==digest
    folds=pd.read_csv(output/"D_FOLD_METRICS.csv",float_precision="round_trip")
    splits=pd.read_csv(output/"D_SPLIT_MATCH.csv")
    checked=0
    tied_export_versions=0
    all_xy_perfect=True
    with np.load(output/"D_SCORES.npz",allow_pickle=False) as archive:
        for entry in splits.itertuples():
            tag=f"{entry.grid}__{entry.board}__{entry.fold}"
            test=archive[tag+"__test_source_row"]
            train=archive[tag+"__fit_source_row"]
            labels=archive[tag+"__label"]
            w=archive[tag+"__weights"]
            assert len(set(test)&set(train))==0
            assert len(test)==entry.test_n and len(train)==entry.fit_n and entry.minimum_train_test_mm>=1-1e-12
            if np.array_equal(archive[tag+"__D2_source_row__LR"],archive[tag+"__D2_export_rank__LR"]):
                tied_export_versions+=1
            for row in folds[(folds.grid==entry.grid)&(folds.board==entry.board)&(folds.fold==entry.fold)].itertuples():
                score=archive[tag+"__"+row.arm+"__"+row.model]
                result=empirical(labels,score,w,.02)
                np.testing.assert_allclose(result[:4],[row.auc,row.recall_2pct,row.recall_deterministic,
                                                       row.fpr_deterministic],atol=1e-11,rtol=0)
                if row.arm=="D1_design_XY":
                    all_xy_perfect &= np.max(score[labels==0]) < np.min(score[labels==1])
                checked+=1
    assert all_xy_perfect
    assert checked==len(folds)
    return dict(recomputed_metric_rows=checked,independent_split_files=len(splits),
                D1_full_separation_every_fold=bool(all_xy_perfect),
                export_rank_exact_score_duplicates=tied_export_versions)


def read_json(path):
    return json.loads(path.read_bytes())


def residual_front(output):
    stats=pd.read_csv(output/"E_FRONT_PAIRWISE.csv")
    rows=[]
    with np.load(output/"E_COMMON_FRONT_RF.npz",allow_pickle=False) as z:
        for entry in stats.itertuples():
            n=8
            lag=int(round(entry.median_best_lag_samples))
            a,b=(z[f"{name}_{entry.trace}"] for name in (entry.board_A,entry.board_B))
            x=a[:,n:-n]
            y=b[:,n+lag:b.shape[1]-n+lag]
            fft=lambda v: np.fft.rfft(np.median(v,axis=0)*np.hanning(v.shape[1]),n=1024)
            sa,sb=fft(x),fft(y)
            freq=np.fft.rfftfreq(1024,5e-9)
            at=[np.argmin(np.abs(freq-f*1e6)) for f in (5,8,10)]
            angles=np.angle(sb[at]*np.conj(sa[at]),deg=True)
            rows.append(dict(board_A=entry.board_A,board_B=entry.board_B,trace=entry.trace,
                             shared_lag_samples=lag,median_corr_after_shared_lag=float(np.median(signed_correlation(x,y))),
                             **{f"residual_phase_B_minus_A_{f}MHz_deg":float(val) for f,val in zip((5,8,10),angles)}))
    pd.DataFrame(rows).to_csv(output/"E_FRONT_RESIDUAL_PHASE.csv",index=False,encoding="utf-8-sig")


def figure(version, result):
    # Coordinates were also snapshotted by the prior same-point waveform readback.
    with np.load(version/"rf_identifiability_20261207/waveforms_110_111/ALIGNED_RF.npz",allow_pickle=False) as z:
        view={name:(z[name+"_xy_mm"],z[name+"_label"]) for name in BOARDS}
    colors=("#0F4D92","#B64342")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.linewidth":.85,"font.size":10})
    fig,axs=plt.subplots(1,4,figsize=(13,4.35),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.975,bottom=.20,top=.73,wspace=.10)
    fig.text(.08,.93,"XY alone separates the 110 and 111 regions",weight="bold",fontsize=17)
    fig.text(.08,.866,"Same 3,070 development points used by the RF probes  |  V4 design coordinates",
             fontsize=10,color="#4D4D4D")
    for ax,name in zip(axs,BOARDS):
        xy,y=view[name]
        for label in (0,1):
            ind=y==label
            ax.scatter(*xy[ind].T,s=4,color=colors[label],alpha=.65,linewidths=0)
        ax.set_title(name,loc="left",weight="bold",fontsize=12)
        ax.set(xlim=(4,96),ylim=(38,63),xticks=(15,50,85),yticks=(40,50,60))
        ax.grid(color="#E2E5E9",linewidth=.5)
        ax.set_axisbelow(True)
    handles=[plt.Line2D([],[],linewidth=0,marker="o",markersize=5,color=c,label=l)
             for c,l in zip(colors,("110","111"))]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.972,.888),ncol=2,frameon=False)
    fig.supxlabel("Design X (mm)",y=.075)
    fig.supylabel("Design Y (mm)",x=.027)
    fig.savefig(result.parent/"D_DESIGN_COORDINATES.png",dpi=210,facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version",type=Path)
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    diagnostics=verify(args.results)
    residual_front(args.results)
    figure(args.version,args.results)
    files=(args.results/"E_FRONT_RESIDUAL_PHASE.csv",args.results.parent/"D_DESIGN_COORDINATES.png")
    write_json(args.results.parent/"VALIDATION.json",dict(**diagnostics,added_artifacts={p.name:sha(p) for p in files}))
    print(diagnostics)


if __name__=="__main__":
    main()
