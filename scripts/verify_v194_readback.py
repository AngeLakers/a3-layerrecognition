"""Independent scalar NumPy/SciPy readback on archived real development sample keys."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import hilbert
from a3_ultrasound.prafe_run import read_json, write_json
from a3_ultrasound.prafe_backwall_view import file_sha
from a3_ultrasound.prafe_front_alignment import LEFT


def verify(pointer, receipt):
    assert receipt["view"] in ("A","Z","A+jitter") and not receipt["trained"]
    cfgpath=Path(pointer["configs"][receipt["view"]][receipt["fold"]])
    assert file_sha(cfgpath)==receipt["input_sha256"]
    manifest=read_json(Path(pointer["rf_manifest"]))
    # Read native anchors through the same registered board table, independently of torch RF operators.
    from a3_ultrasound.prafe_run import load_panels
    _,_,_,_,val=load_panels(cfgpath,receipt["fold"],receipt["seed"],front_alignment=True)
    boards={s["entity"]:s for s in val.shards}
    root=Path(pointer["rf_manifest"]).parent
    scale=receipt["event_scale"]; fs,f0=scale["fs"],scale["f0"]
    lag=receipt["phase_lag"]; edge=scale["edge"]; floor=scale["floor"]
    assert not set(receipt["source_rows"]) & set(boards)
    checked=0
    endpoint_iq_dist=[]
    for name, shard in boards.items():
        recs=[row for row in receipt["rows"] if row["board"]==name]
        native=np.load(root/manifest["boards"][name]["index"],mmap_mode="r",allow_pickle=False)
        wanted={row["source_row"] for row in recs}
        indices={int(native["source_row"][i]):i for i in np.flatnonzero(np.isin(native["source_row"],list(wanted)))}
        anchors=np.asarray(val.timebase_rows[name]["selected_tau"],float)-LEFT
        for row in recs:
            key=row["source_row"]; idx=indices[key]; k=row["k"]-1
            proto="Z" if receipt["view"]=="Z" else "A"
            start,length=int(native[idx][proto+"_start"]),int(native[idx][proto+"_length"])
            raw=shard["rf"][start:start+length].astype(np.float32)/np.float32(manifest["divisor"])
            positions=np.ceil(anchors[k]-80).astype(int)+np.arange(161)
            live=(positions>=0)&(positions<length)&(abs(positions-anchors[k])<=80)
            xx=np.zeros(161);xx[live]=raw[positions[live]]
            assert live.sum()==row["target_count"];np.testing.assert_allclose(np.mean(xx[live]**2),row["power"],rtol=2e-6)
            ds=[]
            for j,ref in enumerate(row["upstream"]):
                pos=np.arange(int(np.ceil(anchors[j]-80)),int(np.floor(anchors[j]+80))+1)
                good=(pos>=0)&(pos<length)&(pos<np.ceil(anchors[j+1]-80))
                assert good.sum()==ref["n"]
                if good.any(): np.testing.assert_allclose(np.mean(raw[pos[good]].astype(float)**2),ref["power"],rtol=2e-6)
                if ref["valid"]:
                    d=max(0,(np.log(max(floor,ref["power"]))-scale["upstream_base"])/scale["upstream_scale"])
                    np.testing.assert_allclose(d,ref["d"],atol=2e-6);ds.append(d)
            rr=sum(ds) if len(ds)==k else 0
            np.testing.assert_allclose(rr/(1+rr),row["rho"],atol=2e-6)
            if row["o_valid"]:
                n=len(xx); z=hilbert(np.pad(xx,(n,n)))[n:2*n]; u=(positions-anchors[k])/fs
                b=z*np.exp(-2j*np.pi*f0*u)
                ii=np.flatnonzero(live); ii=ii[edge:len(ii)-edge]
                left,right=b[ii[:-lag]],b[ii[lag:]]
                ph=np.mean(right*left.conj()/np.maximum(abs(left)*abs(right),floor))
                iq=b[ii].sum()/sum(abs(b[ii]));mu=np.average(u[ii],weights=abs(z[ii])**2)
                raw=np.mean(abs(right-left)**2)
                o=[ph.real,ph.imag,raw/np.mean(abs(right)**2+abs(left)**2),mu,iq.real,iq.imag]
                np.testing.assert_allclose(row["raw_diff_energy"],raw,rtol=3e-5,atol=1e-12)
                np.testing.assert_allclose(o,row["o"],atol=1e-12,rtol=3e-5)
                q_end=[]
                for fr in (3515625.,3906250.):
                    demod=z*np.exp(-2j*np.pi*fr*u)
                    q_end.append(demod[ii].sum()/sum(abs(demod[ii])))
                endpoint_iq_dist.append(float(abs(q_end[0]-q_end[1])))
            assert row["fallback"] and row["p_aligned"] is None and row["f_score"]==row["b_aligned"]
            checked+=1
    return dict(checked=checked,anchor_shift_samples=0,endpoint_frequencies_hz=[3515625.,3906250.],
                o_rows=len(endpoint_iq_dist),median_abs_iq_change=float(np.median(endpoint_iq_dist))
                if endpoint_iq_dist else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True);p.add_argument("--receipts",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    pointer=read_json(args.input)
    counts={f.stem:verify(pointer,read_json(f)) for f in args.receipts}
    write_json(args.output,{"status":"independent_numeric_readback_pass","counts":counts,
                             "checked":sum(c["checked"] for c in counts.values()),"classification_performance":None})
