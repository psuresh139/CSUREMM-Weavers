from pathlib import Path
import numpy as np,pandas as pd,json
R=Path(__file__).resolve().parent
def collect(file):
 p=R/file
 out=[]
 with open(p) as fh:
  meta=json.loads(next(fh))
  for raw in fh:
   if not raw.endswith('\n'):break
   x=json.loads(raw)
   for key,rows in x['metrics'].items():
    depth,world,signal=key.split('/')
    if file=='benchmark.jsonl':
     names=['count','sri','linear','mlp','gnn'];labels=['top','auc','loss','brier','count','nullfp','active']
    else:
     names=['sri','linear','mlp','gnn','triangle'];labels=['top','correct','wrong','nullfp','loss','limit','active']
    for k,vals in zip(names,rows):
     a=dict(zip(labels,vals))
     if a['active']==0:
      for v in ['top','auc','correct','wrong']:
       if v in a:a[v]=np.nan
     if k in ['count','sri']:
      a['loss']=np.nan
      if file=='benchmark.jsonl':a['brier']=a['count']=a['nullfp']=np.nan
     out.append(dict(seed=x['seed'],depth=int(depth),scenario=world,q=signal,method=k,**a))
 d=pd.DataFrame(out)
 if not len(d):return
 keys=['depth','scenario','q','method']
 assert not d.duplicated(keys+['seed']).any()
 assert d.groupby(keys).size().nunique()==1
 g=d.groupby(keys)[labels]
 summary=pd.concat([g.mean(),g.sem().add_suffix('_se'),g.size().rename('seeds')],axis=1)
 summary.to_csv(R/(p.stem+'_summary.csv'))
 print(file,d.seed.nunique(),x['elapsed'],meta['batch']*meta['steps']*d.seed.nunique())
 for k,v in ([('gnn','mlp'),('gnn','count')] if file=='benchmark.jsonl' else [('triangle','gnn'),('gnn','mlp'),('triangle','sri')]):
  A,B=[d[d.method==u].set_index(keys[:3]+['seed'])[labels] for u in (k,v)]
  diff=(A-B).groupby(keys[:3])
  pd.concat([diff.mean(),diff.sem().add_suffix('_se')],axis=1).to_csv(R/(p.stem+'_'+k+'_minus_'+v+'.csv'))
if __name__=='__main__':
 for f in ['benchmark.jsonl','robust.jsonl']:collect(f)
