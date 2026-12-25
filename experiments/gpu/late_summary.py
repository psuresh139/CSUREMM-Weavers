from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).resolve().parent
def records(name):
 with open(R/(name+'.jsonl')) as f:
  meta=json.loads(next(f))
  for i,line in enumerate(f):
   if not line.endswith('\n'):break
   r=json.loads(line)
   assert r['seed']==meta['seed']+i
   for key,vals in r['metrics'].items():yield r['seed'],key.split('/'),vals
def save(name,d,index):
 assert not d.duplicated(index+['seed']).any()
 s=d.groupby(index,dropna=False)
 assert s.size().nunique()==1
 base=s.mean().drop(columns='seed')
 sem=s.sem().drop(columns='seed').add_suffix('_se')
 out=pd.concat([base,sem,s.size().rename('seeds')],axis=1)
 out.to_csv(R/(name+'_summary.csv'))
 print(name,len(out),d.seed.nunique())
def causal():
 rows=[]
 for seed,(dep,w),vals in records('causal'):
  for method,v in zip(['difference','mlp','graph','disclosed'],vals):
   z=list(v)
   if method=='disclosed':
    for j in [2,3,4,8]:z[j]=np.nan
   if w in ['sham','invalid','observe']:
    assert abs(z[0]-z[1])<.0005 and abs(z[5]-.5)<.0001,(w,z)
   rows.append([seed,int(dep),w,method,*z])
 d=pd.DataFrame(rows,columns='seed depth world method fpr power correct reverse top auc transfer_fp transfer_power transfer_correct cut'.split())
 if not len(d):return
 save('causal',d,['depth','world','method'])
def selection(name='selection'):
 rows=[]
 for seed,(dep,w,q,how),vals in records(name):
  for method,v in zip(['dyad','global','neighbor','triangle'],vals):
   pos,neg,hit,miss,fp,top,nll,size=v
   assert hit+miss<=pos+.001 and fp<=neg+.001
   def rate(a,b):return a/b if b else np.nan
   rows.append([seed,int(dep),w,q,how,method,pos,neg,rate(hit,pos),rate(miss,pos),rate(fp,neg),rate(top,pos),np.nan if w=="mimic" else rate(nll,pos+neg),size])
 d=pd.DataFrame(rows,columns='seed depth world q rule method positives negatives correct wrong fpr top loss mincal'.split())
 if not len(d):return
 keys=['depth','world','q','rule']
 save(name,d,keys+['method'])
 def frame(k):return d[d.method==k].set_index(keys+['seed']).drop(columns='method')
 for i in ['dyad','global','neighbor']:
  s=(frame('triangle')-frame(i)).groupby(keys)
  pd.concat([s.mean(),s.sem().add_suffix('_se')],axis=1).to_csv(R/(name+'_triangle_minus_'+i+'.csv'))
if __name__=='__main__':
 causal()
 for name in ['selection','transport']:
  if (R/(name+'.jsonl')).is_file():selection(name)
