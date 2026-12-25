"""Shared benchmark. All labels are stripped by split() before inference."""
from pathlib import Path
import numpy as np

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

"""Temporal line-graph network. Report the log-odds change when focal synchrony is removed."""
import os
import numpy as np
import torch
from torch import nn

def inputs(d, counter=False, messages=True):
    L,R,H,X,O,E,B=[np.asarray(d[k],float) for k in
        ('left','right','hits','ref','overlap','expected','bins')]
    i,j=d['i'],d['j']
    n=int(max(i.max(),j.max()))+1
    if np.any(H+X>O) or np.any(O>np.minimum(L,R)) or np.any(np.maximum(L,R)>B):
        raise ValueError('Inconsistent past observation counts')
    S=H+X
    chance=L*R/np.maximum(B,1.)
    # Each neighboring dyad supplies a time-stamped message. Remove the
    # receiver itself so the focal-pair contrast leaves context unchanged.
    raw=np.stack([np.log1p(S),np.log1p(O)-np.log1p(chance),
                  np.log1p(H)-np.log1p(E)],-1)
    agg=np.zeros((n,*raw.shape[1:]))
    degree=np.bincount(np.r_[i,j],minlength=n)
    for idx in (i,j):
        np.add.at(agg,idx,raw)
    def others(idx):
        return (agg[idx]-raw)/np.maximum(1,degree[idx,None,None]-1)
    u,v=others(i),others(j)
    if not messages:
        u=np.zeros_like(u); v=np.zeros_like(v)
    if counter:
        # Neutralize timing conditional on the observed nonreference
        # opportunity. X lacks a rotation estimate, so condition on X.
        H=E
        S=H+X
        O=np.maximum(S,chance)
    l=np.log((L+.5)/(B+1))
    r=np.log((R+.5)/(B+1))
    self_features=np.stack([l+r,abs(l-r),np.log1p(B),np.log1p(E),
           np.log1p(H),np.log1p(X),np.log1p(O)-np.log1p(chance),
           np.log1p(H)-np.log1p(E)],-1)
    seq=np.concatenate((self_features,u+v,abs(u-v)),axis=2)
    total=lambda x:x.sum(1)
    a=np.log((total(L)+.5)/(total(B)+1))
    b=np.log((total(R)+.5)/(total(B)+1))
    summary=np.stack([a+b,abs(a-b),np.log1p(total(B)),np.log1p(total(E)),
                 np.log1p(total(H)),np.log1p(total(X)),np.log1p(total(O))],axis=1)
    return seq,summary,B>0

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.message=nn.Sequential(nn.Linear(14,12),nn.Tanh())
        self.memory=nn.GRUCell(12,8)
        self.residual=nn.Linear(8,1,bias=False)
        self.skip=nn.Linear(7,1)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
    def forward(self, seq,summary,active):
        h=seq.new_zeros(seq.size(0),8)
        m=self.message(seq)
        for z,mask in zip(m.unbind(1),active.unbind(1)):
            h=torch.where(mask[:,None],self.memory(z,h),h)
        return (self.skip(summary)+self.residual(h)).flatten()

def fit(train,test,seed=42,messages=True):
    device=os.getenv('WEAVER_DEVICE','cpu')
    torch.manual_seed(seed)
    x=inputs(train,messages=messages)
    params=[(q.mean(axis=0),q.std(axis=0).clip(.18)) for q in (x[0][x[2]],x[1])]
    def tensor(a):
        return torch.tensor(a,dtype=torch.float32,device=device)
    def prep(values):
        seq,static=[tensor(((z-m)/s).clip(-6,6)) for z,(m,s) in zip(values,params)]
        return seq,static,torch.tensor(values[2],device=device)
    X=prep(x)
    prior=(sum(train['y'])+.5)/(len(train['y'])+1.)
    duration=np.median(train['exposure'])
    def offset(d):
        return tensor(np.log(d['exposure']/duration)+np.log(prior/(1-prior)))
    base=offset(train)
    y=tensor(train['y'])
    net=Model().to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.02)
    for epoch in range(60):
        optimizer.zero_grad()
        logits=base+net(*X)
        loss=nn.functional.binary_cross_entropy_with_logits(logits,y)
        if epoch==0:initial=loss.detach()
        # A weak parameter penalty limits recurrent overconfidence.
        obj=loss+.00035*sum(p.square().sum() for p in net.parameters())
        obj.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        optimizer.step()
    with torch.no_grad():
        actual=net(*prep(inputs(test,messages=messages)))
        neutral=net(*prep(inputs(test,counter=True,messages=messages)))
        out=dict(p=(actual+offset(test)).sigmoid().cpu().numpy(),
                 score=(actual-neutral).cpu().numpy())
        metrics=(float(initial),float(nn.functional.binary_cross_entropy_with_logits(base+net(*X),y)))
    return out,metrics

def fit_predict(train,test,seed=42):
    old=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return fit(train,test,seed)[0]
    finally:
        torch.set_num_threads(old)

"""This file is concatenated after synthetic generator + GNN module, no external inputs."""
import json,time,hashlib
torch.set_num_threads(1)
os.environ['WEAVER_DEVICE']='cuda'
assert torch.cuda.is_available()
a,b=synthetic()
train,test=split(a,b)
print(json.dumps({'gpu':torch.cuda.get_device_name(),'version':torch.__version__,'synthetic_hash':hashlib.sha256(b['hits'].tobytes()).hexdigest()}),flush=True)
def average_precision(y,p):
 idx=np.argsort(-p);z=y[idx];r=p[idx]
 k=np.flatnonzero(np.r_[r[1:]!=r[:-1],True])
 tp=z.cumsum()[k]
 return float(np.dot(np.diff(np.r_[0,tp]),tp/(k+1))/tp[-1])
for seed in [42,17,41,73,109,167,218,301,488,614]:
 for messages in [True,False]:
  t0=time.perf_counter();result,_=fit(train,test,seed,messages)
  scores=[]
  for g in np.unique(b['graph']):
   f=b['graph']==g;y=b['truth'][f]
   if y.sum():scores.append(average_precision(y,result['score'][f]))
  print(json.dumps(dict(seed=seed,graph=messages,AP=float(np.mean(scores)),seconds=time.perf_counter()-t0)),flush=True)
