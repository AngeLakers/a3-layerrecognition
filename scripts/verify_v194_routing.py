"""Exercise the actual P checkpoint/routing path on real RF without fitting any real labels."""
import argparse
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import torch
from a3_ultrasound.models.prafe_v194 import Alignment, Measurement, fuse, train_branch_step
from a3_ultrasound.models.prafe_v194_events import EventScale, read_events
from a3_ultrasound.prafe_run import (bind_registered_front_alignment, load_panels, read_json,
                                      write_json, setup, smoke_batch)
from a3_ultrasound.prafe_v194_run import groups, prepare


def run(pointer, files):
    summary={}
    for f in files:
        z=read_json(f);fold=z["fold"]
        setup(z["seed"])
        scale=EventScale(**z["event_scale"])
        toy, anchors=smoke_batch()
        p=Measurement()
        train_branch_step(p,toy,torch.optim.SGD(p.parameters(),lr=.001),read_events(toy,anchors,scale))
        ck=BytesIO();torch.save(p.state_dict(),ck);ck.seek(0)
        loaded=Measurement().eval();loaded.load_state_dict(torch.load(ck,weights_only=True))
        assert torch.equal(loaded.support,p.support)
        path=Path(pointer["configs"][z["view"]][fold])
        _,_,sig,_,val=load_panels(path,fold,z["seed"],front_alignment=True)
        reader=bind_registered_front_alignment(path);reader.bind(sig,val)
        lookup={(row["board"],row["source_row"],row["k"]):row for row in z["rows"]}
        used=0; fallback_count=0; zero_fallback_count=0
        with torch.inference_mode():
            for board,ids in groups(val,3):
                batch,anc=prepare(val,ids,reader);batch=replace(batch,y=None,label_mask=None)
                v=read_events(batch,anc,scale);vals,eligible=loaded(batch,v)
                b=torch.zeros_like(vals)
                for i, data_id in enumerate(ids):
                    s,j=val.refs[data_id];key=int(val.shards[int(s)]["arrays"]["source_row"][j])
                    for k in batch.interface_mask[i].nonzero().flatten().tolist():
                        b[i,k]=lookup[(board,key,k+1)]["b_logit"]
                cal=Alignment(**z["diagnostic_alignment"])
                ba,pa,score,fb=fuse(b,vals,eligible,batch.interface_mask,cal)
                torch.testing.assert_close(score[eligible],((1-cal.weight)*ba+cal.weight*pa)[eligible])
                torch.testing.assert_close(score[fb],ba[fb])
                used+=int(eligible.sum());fallback_count+=int(fb.sum())
                # Real input geometry with deliberately zeroed RF creates previously untrained O-missing modes.
                vz=read_events(replace(batch,x_raw=torch.zeros_like(batch.x_raw)),anc,scale)
                pv,zvalid=loaded(batch,vz)
                _,_,zs,zfb=fuse(b,pv,zvalid,batch.interface_mask,cal)
                assert torch.equal(zfb,batch.interface_mask) and torch.equal(zs[zfb],b[zfb])
                zero_fallback_count+=int(zfb.sum())
        assert used>0 and used+fallback_count==len(lookup)
        summary[fold]=dict(eligible_real_inputs=used,other_real_inputs_fell_back=fallback_count,
                          deliberately_zeroed_inputs_fell_back=zero_fallback_count)
    return dict(scope="engineering_fixture_only",fit="one synthetic QA batch per fold, no real-label training",
                calibration="fixed diagnostic identity, no operating point",performance=None,folds=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True)
    p.add_argument("--receipts",type=Path,nargs="+",required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();write_json(a.output,run(read_json(a.input),a.receipts))
