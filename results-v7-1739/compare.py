import torch,blasst,os,test_blasst as t,statistics,json
modes=['32','64','128','128x2']
results={}
for cid in ['B1','B5','B2','B3','B4','B6']:
 p,h,hk,b,L,a,_=t.case_shape(cid,False)
 d=t.get_data(cid,False,'cuda')
 fn=lambda st=None:t.call(blasst,p,d,a,st)
 ts={k:[] for k in modes}
 for it in range(4):
  for mode in modes[it:]+modes[:it]:
   os.environ['ROWS']=str(int(mode.split('x')[0])//32)
   if mode.endswith('x2'):os.environ['EIGHT']='1'
   else:os.environ.pop('EIGHT',None)
   if it==0:
    cfg=blasst.config(b,h,hk,L)['prefill']
    assert cfg['Br']==int(mode.split('x')[0]) and cfg['vote_rows']==32,cfg
    stats=torch.zeros(2,dtype=torch.int64,device='cuda')
    out=fn(stats)
    if mode=='32':ref,rs=out,stats
    assert torch.equal(stats,rs) and torch.equal(out,fn()),(cid,mode,stats,rs)
    if not torch.equal(ref,out):
     print(cid,mode,'vs v66 mismatch',t.mismatch(out,ref),'max_abs',float((out.float()-ref.float()).abs().max()))
     assert cid=='B4' and t.mismatch(out,ref)==0
   ts[mode].append(t.bench(fn,max_iters=8))
 print(cid,{k:round(statistics.median(v),4) for k,v in ts.items()},flush=True)
 results[cid]=ts
with open('times.json','w') as f:json.dump(results,f,indent=2)
