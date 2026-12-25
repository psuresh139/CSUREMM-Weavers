from pathlib import Path
import numpy as np, time,sys,json,importlib
from benchmark import split
from controls import predict
from threadpoolctl import threadpool_limits
def save(dataset,name,output,elapsed,n,seed):
 path=Path('runs');path.mkdir(exist_ok=True)
 for key in ['p','score']:
  if key not in output:
   assert key=='p' and name in ['count','excess'];continue
  v=np.asarray(output[key],dtype=float)
  assert v.shape==(n,) and np.isfinite(v).all(),(key,v.shape)
  if key=='p':assert np.all((v>=0)&(v<=1))
 np.savez_compressed(path/f'{dataset}_{name}_{seed}.npz',**{k:output[k] for k in ['score','p'] if k in output},elapsed=elapsed)
 print(dataset,name,seed,round(elapsed,3),flush=True)
def run(name,seed=42,datasets=('synthetic',)):
 for dataset in datasets:
  train,test=split(*[dict(np.load(f'{dataset}_{s}.npz')) for s in ['train','test']])
  t=time.perf_counter()
  with threadpool_limits(limits=1):
   if name=='controls':results=predict(train,test)
   else:results={name:importlib.import_module(name+'.model').fit_predict(train,test,seed=seed)}
  for k,v in results.items():save(dataset,k,v,time.perf_counter()-t,len(test['i']),seed)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name)
