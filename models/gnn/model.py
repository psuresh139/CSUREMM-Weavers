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
