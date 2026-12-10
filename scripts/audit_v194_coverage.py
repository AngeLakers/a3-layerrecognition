"""Inventory untrained Event availability on every registered development validation row."""
import argparse
from pathlib import Path
import numpy as np
import torch
from a3_ultrasound.data.epoch_sampling import use_epoch
from a3_ultrasound.models.prafe_v194_events import EventScale, read_events, measure_windows
from a3_ultrasound.prafe_v194_run import prepare,groups
from a3_ultrasound.prafe_run import setup,load_panels,bind_registered_front_alignment,read_json,write_json


@torch.inference_mode()
def audit(pointer, receipt):
    fold=receipt["fold"]; seed=receipt["seed"];setup(seed)
    path=Path(pointer["configs"][receipt["view"]][fold])
    cfg,roles,sig,src,val=load_panels(path,fold,seed,front_alignment=True)
    use_epoch(src,cfg["epoch_selection_root"],1,seed=seed,catalog_signature=sig)
    rd=bind_registered_front_alignment(path);rd.bind(sig,src,val)
    scale=EventScale(**receipt["event_scale"])
    spectral={}
    for board,ids in groups(src,32):
        batch,anc=prepare(src,ids,rd)
        x,_,valid,power,ok,*_=measure_windows(batch,anc)
        peaks=[]; energy=[]
        for s,live,p in zip(x[ok],valid[ok],power[ok],strict=True):
            wave=s[live].double().numpy()
            if len(wave)<4 or p<=scale.floor:continue
            spec=abs(np.fft.rfft((wave-wave.mean())*np.hanning(len(wave)),512))
            freq=np.fft.rfftfreq(512,1/scale.fs); span=(freq>=1e6)&(freq<=20e6)
            if spec[span].max()>0:
                peaks.append(float(freq[span][spec[span].argmax()]));energy.append(float(p))
        e=np.asarray(energy);pf=np.asarray(peaks);cut=np.quantile(e,.75)
        spectral[board]=dict(windows=len(e),median_peak_hz=float(np.median(pf)),
                high_energy_q75_median_peak_hz=float(np.median(pf[e>=cut])))
    counts={}
    for sid,shard in enumerate(val.shards):
        ids=np.flatnonzero(val.refs[:,0]==sid)
        cnt=np.zeros(8,dtype=np.int64);invalid=0
        for offset in range(0,len(ids),128):
            batch,anc=prepare(val,ids[offset:offset+128],rd)
            v=read_events(batch,anc,scale);keep=batch.interface_mask & v.target_ok
            cnt+=np.bincount(v.mode[keep].cpu().numpy(),minlength=8)
            invalid+=int((batch.interface_mask&~v.target_ok).sum())
        counts[shard["entity"]]=dict(records=len(ids),invalid_target=invalid,mode_counts=cnt.tolist())
    assert sum(x["records"] for x in counts.values())==len(val.refs)
    return dict(fold=fold,view=receipt["view"],scope="event coverage only; no training or target labels used for scoring",
                validation=counts,source_spectrum_1_to_20_mhz=spectral)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();write_json(a.output,audit(read_json(a.input),read_json(a.receipt)))
