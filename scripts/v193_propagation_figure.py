"""Plot cumulative difference energy on measured and modeled native RF axes."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def cumulative(x):
    energy = np.cumsum(x*x)
    return energy/energy[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    base = args.results
    specs = {a["board"]: a for a in json.loads((base/"VERIFY.json").read_bytes())["boards"]}
    cases = [("TCL3-4","00","01","matched_4x4"),("TCL3-4","10","11","matched_4x4"),
             ("TCL4-2","000","001","matched_4x4"),("TCL4-2","010","011","board"),
             ("TCL4-2","100","101","board"),("TCL4-2","110","111","board")]
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.linewidth":.9})
    fig,axes=plt.subplots(2,3,figsize=(12.6,6.4),sharey=True,sharex=True)
    fig.subplots_adjust(left=.081,right=.984,top=.80,bottom=.133,hspace=.5,wspace=.25)
    fig.text(.081,.946,"Where the I2 and I3 state contrasts occur in time",fontsize=18,weight="bold")
    fig.text(.081,.899,"Measured A-view contrasts and 1D residual-transmission reference",fontsize=11,color="#555555")
    with (np.load(base/"MEASURED_DELTA.npz",allow_pickle=False) as real,
          np.load(base/"SIMULATED_RF_AND_PATH_DELTAS.npz",allow_pickle=False) as model):
        for ax,(name,lo,hi,scope) in zip(axes.ravel(),cases):
            n=specs[name]["timebase_samples"]
            fs=200e6
            time=model[f"{name}_time_s"]-(n[-2]-n[0])/fs
            m=model[f"{name}_{lo}_{hi}_delta"]
            x=real[f"F1_{name}_{lo}_{hi}_{scope}"]
            assert len(m)==len(x)==len(time)
            bound=(np.ceil(n[-2]-80)-n[-2])/fs*1e6
            ax.axvspan(bound,bound+160/fs*1e6,color="#E9EDF1",zorder=0)
            ax.axvline(0,color="#5B626A",linestyle=":",linewidth=.85)
            ax.axvline((n[-1]-n[-2])/fs*1e6,color="#888888",linestyle=":",linewidth=.85)
            ax.plot(time*1e6,cumulative(x),color="#0F4D92",linewidth=2,label="Measured")
            ax.plot(time*1e6,cumulative(m),color="#B64342",linewidth=2,linestyle="--",label="1D")
            label="same cells" if scope=="matched_4x4" else "whole board"
            ax.set_title(f"{lo} ↔ {hi}  ·  {name}",loc="left",fontsize=12,weight="bold")
            ax.text(.02,.94,label,ha="left",va="top",transform=ax.transAxes,color="#515960",fontsize=9)
            ax.set_ylim(0,1.04)
            ax.set_xlim(-3.4,2.0)
            ax.set_yticks([0,.25,.5,.75,1])
            ax.yaxis.grid(color="#E2E5E8",linewidth=.55)
    handles,labels=axes[0,0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles.extend([Patch(facecolor="#E9EDF1"),Line2D([0],[0],color="#888888",linestyle=":")])
    labels.extend(["Target window","I2 or I3 center and backwall reference"])
    fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.076,.882),ncol=4,frameon=False)
    fig.supxlabel("Time relative to target (µs)",y=.04)
    fig.supylabel("Cumulative share of full-record difference energy",x=.014)
    fig.savefig(args.figure,dpi=220,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
