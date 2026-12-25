"""Binned marked shot noise, followed by first-event survival on observation time."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp

HALF=np.array([1.5,8.0])
RIDGE=8.
BASE=['activity','imbalance','duration','rotation','recent_activity','recent_rotation']
MARKS=['overlap_excess','shared_excess','other_excess']
NAMES=BASE+[f'{m}_{h:g}' for h in HALF for m in MARKS]

def features(d):
    l,r,b,o,h,f,e=(np.asarray(d[k],dtype=float) for k in
                   ['left','right','bins','overlap','hits','ref','expected'])
    B=b.sum(1)
    unit=np.maximum(B/8,1.)
    T=np.asarray(d['exposure'],float)*6.
    if np.any(T<=0): raise ValueError('Exposure must be positive.')
    # Measured time since slice end in units of 1/8 of this pair's history.
    age=(B[:,None]-b.cumsum(1))/unit[:,None]
    rate=np.log(2)/HALF
    width=b/unit[:,None]
    q=width[:,:,None]*rate
    # Average exponential kernel for a bin uniformly located inside its slice.
    kernel=np.exp(-age[:,:,None]*rate)*np.divide(-np.expm1(-q),q,
                  out=np.ones_like(q),where=q>0)
    chance=l*r/np.maximum(b,1.)
    def total(x): return x.sum(1)
    def filtered(x): return np.einsum('ij,ijk->ik',x,kernel)
    log_prop=lambda x,n: np.log((x+.5)/(n+1.))
    left=log_prop(total(l),B);right=log_prop(total(r),B)
    recent=lambda x: log_prop(filtered(x)[:,0],filtered(b)[:,0])
    z=np.stack([left+right,np.abs(left-right),np.log1p(B),log_prop(total(e),B),
                recent(l)+recent(r),recent(e)],1)
    # Each filtered count is compared with its filtered opportunity proxy.
    def contrast(x,mu): return np.log1p(filtered(x))-np.log1p(filtered(mu))
    c=np.stack([contrast(o,chance),contrast(h+f,chance),contrast(h,e)],2)
    return np.c_[z,c.reshape(len(b),-1)],T,T/unit

def quadrature(duration,n=12):
    nodes,weights=np.polynomial.legendre.leggauss(n)
    # Integrate decays over the forecast horizon. Log grid improves accuracy
    # near the cutoff even for long windows.
    a=np.log1p(duration)[:,None]
    t=np.expm1(a*(nodes+1.)/2.)
    logw=np.log(weights/2.)+np.log(a/duration[:,None])+np.log1p(t)
    return np.exp(-t[:,:,None]*(np.log(2)/HALF)),logw

def _estimate(train):
    X,T,duration=features(train)
    y=np.asarray(train['y'],float)
    k=len(BASE)
    center=X.mean(0);center[k:]=0.
    scale=X.std(0).clip(.25,None)
    Z=(X-center)/scale
    a=np.c_[np.ones(len(y)),Z[:,:k]]
    C=Z[:,k:].reshape(len(y),2,3)
    decay,logw=quadrature(duration)
    def objective(w):
        state=(C*w[1+k:].reshape(2,3)).sum(2)
        L=logw+(decay*state[:,None,:]).sum(2)
        I=logsumexp(L,axis=1)
        eta=np.log(T)+a@w[:k+1]+I
        value=np.sum(np.logaddexp(0.,eta)-y*eta)+.5*RIDGE*(w[1:]@w[1:])+.0001*w[0]**2
        residual=expit(eta)-y
        D=(np.exp(L-I[:,None])[:,:,None]*decay).sum(1)
        grad=np.r_[residual@a,np.einsum('i,ik,ikm->km',residual,D,C).ravel()]
        grad[1:]+=RIDGE*w[1:];grad[0]+=.0002*w[0]
        return value,grad
    w=np.zeros(X.shape[1]+1)
    w[0]=np.log((y.sum()+.5)/(len(y)-y.sum()+.5))-np.median(np.log(T))
    result=minimize(objective,w,method='L-BFGS-B',jac=True,
                    bounds=[(None,None)]*(1+k)+[(0.,None)]*(X.shape[1]-k),
                    options=dict(ftol=1e-12,gtol=1e-6,maxiter=500))
    if not result.success: raise RuntimeError(result.message)
    return center,scale,result

def _predict(test,fit,n=12):
    center,scale,result=fit
    X,T,duration=features(test)
    effect=(X-center)/scale*result.x[1:]
    base=result.x[0]+effect[:,:len(BASE)].sum(1)
    state=effect[:,len(BASE):].reshape(len(T),2,3).sum(2)
    decay,logw=quadrature(duration,n)
    I=logsumexp(logw+(decay*state[:,None,:]).sum(2),axis=1)
    return {'p':expit(np.log(T)+base+I),'score':state.sum(1)}

def fit_predict(train,test,seed=42):
    return _predict(test,_estimate(train))
