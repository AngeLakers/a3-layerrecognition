"""Plot all state-pair difference waves and the I3 transfer diagnostic."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v193_rf_identifiability import all_pairs


COLORS=("#0F4D92","#B64342","#35876C","#7A5097","#BA721C","#537EA3","#2F8B9F","#56595D")
K3=("TCL4-1","TCL4-2","TCL4-3","TCL4-4")


def curves(path, scope="board"):
    marker=f"A__{scope}__"
    with np.load(path,allow_pickle=False) as z:
        data={}
        for key in z.files:
            if key.startswith(marker) and key.endswith("__delta"):
                board=key[len(marker):-len("__delta")]
                data[board]=(z[key[:-len("delta")]+"time_s"]*1e6,z[key])
        return data


def style():
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Microsoft YaHei","DejaVu Sans"],
                         "axes.spines.right":False,"axes.spines.top":False,"font.size":11,
                         "axes.linewidth":.9})


def all_pairs_plot(results,out):
    settings=((2,0),(2,1),(3,0),(3,1),(3,2))
    for k,target in settings:
        cases=[]
        for kk,tt,lo,hi in all_pairs():
            if (kk,tt)==(k,target):
                case=f"{lo:0{k}b} ↔ {hi:0{k}b}"
                code=f"K{k}_I{target+1}_{lo:0{k}b}_{hi:0{k}b}"
                cases.append((case,curves(results/(code+"_MEANS.npz"))))
        boards=sorted({b for _,d in cases for b in d})
        palette=dict(zip(boards,COLORS))
        xlo=min(t[0] for _,d in cases for t,_ in d.values())
        xhi=max(t[-1] for _,d in cases for t,_ in d.values())
        fig,axs=plt.subplots(1 if k==2 else 2,2,figsize=(12,5.3 if k==2 else 7.6),sharex=True)
        fig.subplots_adjust(left=.095,right=.975,bottom=.16 if k==2 else .13,top=.75 if k==2 else .81,
                            hspace=.34,wspace=.16)
        fig.text(.095,.945,f"K{k} I{target+1} · Signed RF differences across boards",weight="bold",fontsize=17)
        fig.text(.095,.895 if k==2 else .906,"A view · positive-state mean minus negative-state mean · whole-board support",
                 fontsize=10,color="#4D4D4D")
        for ax,(label,data) in zip(axs.ravel(),cases):
            ax.axvspan(-.4,.4,color="#ECEDF0",zorder=0)
            ax.axhline(0,color="#999999",lw=.6)
            ax.axvline(0,color="#717985",lw=.7,ls=":")
            ax.yaxis.grid(True,alpha=.32,lw=.55)
            ax.set_title(label,loc="left",weight="bold")
            for name,(t,x) in sorted(data.items()):
                ax.plot(t,x,color=palette[name],lw=1.07,alpha=.87)
            ax.set_xlim(xlo-.03,xhi+.03)
        handles=[plt.Line2D([],[],color=palette[name],lw=1.5,label=name) for name in boards]
        legend=fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.089,.866 if k==2 else .873),
                          ncol=len(boards),columnspacing=1.05,frameon=False,fontsize=10)
        for label in legend.get_texts():
            if "厚" in label.get_text():
                label.set_fontfamily("Microsoft YaHei")
        fig.supxlabel(f"Time relative to I{target+1} (µs)",y=.05)
        fig.supylabel("Signed difference amplitude (fixed divisor 131)",x=.015)
        fig.savefig(out/f"DIFFERENCE_K{k}_I{target+1}.png",dpi=210,facecolor="white")
        plt.close(fig)


def diagnostic_focus(results,out):
    data=curves(results/"K3_I3_110_111_MEANS.npz")
    transfer=pd.read_csv(results/"TRANSFER_MATRIX.csv")
    matrix=transfer.query("K==3 and target==3 and pair=='110↔111' and view=='full'").pivot(
        index="from_board",columns="to_board",values="auc").reindex(index=K3,columns=K3)
    paired=pd.read_csv(results/"BOARD_PAIRED_SUMMARY.csv")
    diagonal=paired.query("K==3 and target==3 and pair=='110↔111' and origin==2 and support=='board' and view=='full'")
    for r in diagonal.itertuples():
        if r.valid_folds>=2:
            matrix.loc[r.board,r.board]=r.within_auc
    fig,(ax,heat)=plt.subplots(1,2,figsize=(12,5.5),gridspec_kw={"width_ratios":[1.45,1]})
    fig.subplots_adjust(left=.078,right=.93,bottom=.16,top=.76,wspace=.27)
    fig.text(.078,.94,"K3 I3 · 110 ↔ 111",fontsize=18,weight="bold")
    fig.text(.078,.889,"Aligned measured RF · whole-board support",fontsize=10,color="#4D4D4D")
    ax.axvspan(-.4,.4,color="#ECEDF0",zorder=0)
    ax.axhline(0,color="#999999",lw=.6)
    ax.axvline(0,color="#717985",lw=.7,ls=":")
    for i,name in enumerate(K3):
        t,x=data[name]
        ax.plot(t,x,color=COLORS[i],lw=1.5,label=name)
    ax.set_xlim(-.57,.57)
    peak=max(np.max(abs(x[abs(t)<=.57])) for t,x in data.values())
    ax.set_ylim(-1.14*peak,1.14*peak)
    ax.legend(ncol=2,fontsize=9,frameon=False,loc="upper right")
    ax.yaxis.grid(True,lw=.5,alpha=.32)
    ax.set_title("Target-region signed difference",loc="left",weight="bold")
    ax.set_xlabel("Time relative to I3 (µs)")
    ax.set_ylabel("Signed difference amplitude")
    image=heat.imshow(matrix.to_numpy(),vmin=0,vmax=1,cmap="RdBu")
    heat.set_title("Full-RF Logistic Regression · AUROC",loc="left",weight="bold")
    heat.set_xticks(range(4),K3,rotation=24,ha="right",rotation_mode="anchor")
    heat.set_yticks(range(4),K3)
    heat.set_xlabel("Evaluation board")
    heat.set_ylabel("Fitting board")
    for i in range(4):
        for j in range(4):
            val=matrix.iat[i,j]
            heat.text(j,i,f"{val:.2f}" if np.isfinite(val) else "—",
                      ha="center",va="center",color="white" if abs(val-.5)>.28 else "#20252A")
    fig.text(.652,.82,"Diagonal uses spatial blocks held out on the same board",fontsize=9,color="#4D4D4D")
    fig.colorbar(image,ax=heat,fraction=.037,pad=.04,ticks=[0,.5,1])
    fig.savefig(out/"I3_110_111_WAVES_AND_TRANSFER.png",dpi=230,facecolor="white")
    plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    style()
    all_pairs_plot(args.results,args.output)
    diagnostic_focus(args.results,args.output)


if __name__=="__main__":
    main()
