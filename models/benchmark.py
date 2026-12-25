"""Shared benchmark. All labels are stripped by split() before inference."""
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
keys='hits ref overlap left right expected bins'.split()
def extract(M,i,j,reference):
 # M [half-hour, minute slot, bird], 0=silence. Choose one location per bird.
 a=M[:,:,i]; b=M[:,:,j];both=(a>0)&(b>0);shared=(a==b)&both
 ref=shared&(a==reference);hits=shared&~ref
 expected=np.zeros((len(M),len(i)))
 for k in range(6):
  expected+=((a==np.roll(b,k,axis=1))&(a>0)&(a!=reference)).sum(1)/6
 slices=np.array_split(np.arange(len(M)),8)
 out={}
 for name,X in zip(keys,[hits,ref,both,a>0,b>0,expected,np.ones_like(expected)*6]):
  Z=X.sum(1) if X.ndim==3 else X
  out[name]=np.stack([Z[s].sum(0) for s in slices],1).astype(float)
 return out
def stack(graphs):
 acc=[];offset=0
 for g,(d,n) in enumerate(graphs):
  x=dict(d);x.update(i=d['i']+offset,j=d['j']+offset,graph=np.full(len(d['i']),g))
  offset+=n;acc.append(x)
 return {k:np.concatenate([a[k] for a in acc]) for k in acc[0]}
def split(train,test):
 train={k:v for k,v in train.items() if k not in ['truth','case','year','row']}
 test={k:v for k,v in test.items() if k in keys+['i','j','graph','exposure']}
 return train,test
def smoke():
 return split(stack([sim(g,'stable') for g in range(3)]),stack([sim(109,'stable'),sim(123,'switch')]))
def sim(seed,case):
 rng=np.random.default_rng(seed)
 n=18;i,j=np.triu_indices(n,1)
 def links():
  group=rng.permutation(n)%3
  return rng.random(len(i))<np.where(group[i]==group[j],.40,.035)
 base=links();last=links() if case=='switch' else base.copy()
 if case=='null':base[:]=False;last[:]=False
 H=96;F=int(rng.integers(24,65));T=H+F
 # Shared resource pulses create coincident detections without planted ties.
 home=rng.integers(1,6,n)
 active=rng.uniform(.015,.075,n)
 M=np.zeros((T,6,n),np.int16)
 mask=rng.random(M.shape)<active
 M[mask]=np.where(rng.random(M.shape)<.74,home,rng.integers(1,6,M.shape))[mask]
 for t in range(T):
  if rng.random()<(.63 if case in ('pulses','null') else .12):
   x=rng.integers(1,6)
   M[t,rng.integers(6),(home==x)&(rng.random(n)<.70)]=x
  # Paired arrivals, randomized order in rare collisions, then imperfect detection.
  live=base if t<72 else last
  for k in rng.permutation(np.flatnonzero(live&(rng.random(len(i))<.052))):
   M[t,rng.integers(6),[i[k],j[k]]]=rng.integers(1,6)
 keep=rng.uniform(.28,.62,n) if case=='thin' else rng.uniform(.76,.98,n)
 M[rng.random(M.shape)>keep]=0
 hist=M[:H]
 counts=np.array([(hist==x).sum((0,1)) for x in range(1,6)])
 common=np.minimum(counts[:,i],counts[:,j])
 x=common.argmax(0)+1
 # Synthetic complete candidate graph includes pairs with no past common location.
 d=extract(hist,i,j,x)
 y=((M[H:,:,i]==M[H:,:,j])&(M[H:,:,i]>0)&(M[H:,:,i]!=x)).any((0,1))
 d.update(i=i,j=j,truth=last.astype(int),y=y.astype(int),case=np.repeat(case,len(i)),exposure=np.full(len(i),float(F)))
 return d,n
def synthetic():
 cases=['stable','switch','thin','pulses','null']
 return (stack([sim(5000+k,cases[k%5]) for k in range(30)]),
         stack([sim(81000+k,cases[k%5]) for k in range(60)]))
