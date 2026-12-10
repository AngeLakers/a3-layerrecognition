"""Two-thread CPU comparison of the complete Event readout at its registered window size."""
import json,statistics,time,sys
from dataclasses import replace,fields
import torch
from a3_ultrasound.models import prafe_v194_events as ev
from a3_ultrasound.prafe_run import setup,smoke_batch
setup(23); torch.set_num_threads(2)
batch,a=smoke_batch();sc=ev.EventScale(1e-10,-5,2,-2,1,200e6,5e6,4); new=ev.analytic_window
def old(clean):
 n=clean.shape[-1];p=torch.nn.functional.pad(clean,(n,n))
 return torch.fft.ifft(torch.fft.fft(p)*ev._analytic_weights(3*n,clean.device))[...,n:2*n]
def compare(rep):
 kwargs={f.name:getattr(batch,f.name).repeat((rep,)+(1,)*(getattr(batch,f.name).ndim-1)) for f in fields(batch) if isinstance(getattr(batch,f.name),torch.Tensor)}
 x=replace(batch,**kwargs);an=a.repeat(rep,1);stats=[[],[]]
 ev.analytic_window=old;v0=ev.read_events(x,an,sc)
 ev.analytic_window=new;v1=ev.read_events(x,an,sc)
 for field in fields(v0):torch.testing.assert_close(getattr(v0,field.name),getattr(v1,field.name),rtol=1e-6,atol=1e-12)
 for i in range(14):
  for which in ((0,1) if i%2==0 else (1,0)):
   ev.analytic_window=(old,new)[which];s=time.perf_counter()
   for _ in range(7):ev.read_events(x,an,sc)
   stats[which].append((time.perf_counter()-s)*1000/7)
 ms=[statistics.median(v) for v in stats]
 return {'traces':2*rep,'fft_ms':ms[0],'optimized_ms':ms[1],'speedup':ms[0]/ms[1]}
if __name__=='__main__':
 with torch.inference_mode(): result=[compare(n) for n in [2,16,64]]
 ev.analytic_window=new
 print(json.dumps(result));open(sys.argv[1],'x').write(json.dumps(result,indent=2))
