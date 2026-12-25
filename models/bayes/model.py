"""Hierarchical co-detection residuals and a separate Bayesian forecast head."""
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq

def sufficient(d):
    n = np.minimum(d['left'],d['right'])
    q = (np.maximum(d['left'],d['right'])+.5)/(d['bins']+1.)
    k = d['hits'] + d['ref']
    assert np.all((k >= 0)&(k <= n)&(q>0)&(q<1))
    # Weighted likelihood; current strength estimated near the last slice.
    w = 2.**((np.arange(n.shape[1]) - n.shape[1]+1)/3.)
    return n*w, k*w, np.log(q)

def center(train):
    n,k,o = sufficient(train)
    return brentq(lambda b:(n*expit(o+b)-k).sum()+b/4.,-40.,40.)

def infer(d,beta):
    n,k,o = sufficient(d)
    o = o+beta
    strength = np.empty(len(n)); sd = np.empty_like(strength)
    conditional = np.empty_like(strength)
    gradients = []
    for graph in np.unique(d['graph']):
        idx = np.flatnonzero(d['graph']==graph)
        left,right = np.unique(np.stack([d['i'][idx], d['j'][idx]]),
                               return_inverse=True)[1].reshape(2,-1)
        # Graph intercept and two node contributions, in prior-SD units.
        B = np.zeros((len(idx),2+max(left.max(),right.max())))
        B[:,0] = .75
        B[np.arange(len(idx)),1+left] = .50
        B[np.arange(len(idx)),1+right] = .50
        u = np.zeros(B.shape[1]); r = np.zeros(len(idx))
        tau = 1.5
        off,N,K = o[idx],n[idx],k[idx]
        def obj(u,r):
            eta = off + (B@u+tau*r)[:,None]
            return (N*np.logaddexp(0.,eta)-K*eta).sum()+.5*(u@u+r@r)
        for _ in range(60):
            p = expit(off+(B@u+tau*r)[:,None])
            g = (N*p-K).sum(1)
            h = (N*p*(1.-p)).sum(1)
            gu,gr = u+B.T@g, r+tau*g
            # Eliminate all dyad coordinates in a diagonal Schur complement.
            inv = 1./(1.+tau*tau*h)
            Q = np.eye(len(u))+B.T@((h*inv)[:,None]*B)
            C = (h*tau)[:,None]*B
            grad = max(np.abs(gu).max(),np.abs(gr).max())
            if grad < 1.e-6: break
            du = np.linalg.solve(Q,gu-C.T@(gr*inv))
            dr = inv*(gr-C@du)
            step=1.; old=obj(u,r)
            while obj(u-step*du,r-step*dr)>old-1.e-4*step*(gu@du+gr@dr):
                step *= .5
                if step < 1.e-10: raise ArithmeticError("Newton line search failed")
            u-=step*du; r-=step*dr
        if grad>1.e-5: raise ArithmeticError("nonconvergence")
        gradients.append(grad)
        strength[idx]=tau*r
        sd[idx]=tau*np.sqrt(inv+inv**2*np.sum((C@np.linalg.inv(Q))*C,axis=1))
        conditional[idx]=B@u+tau*r
    return strength,sd,conditional,max(gradients)

def features(d,out):
    s,sd,fitted,_ = out
    L,R,H,X,E,O,M = [np.sum(d[key],axis=1) for key in
                    ['left','right','hits','ref','expected','overlap','bins']]
    a,b = (L+.5)/(M+1.),(R+.5)/(M+1.)
    return np.column_stack([np.log(a*b),np.abs(np.log(a/b)),np.log1p(E),
             np.log1p(H),np.log1p(X),np.log1p(O),s,sd,fitted,
             ((d['hits']+d['ref'])>0).sum(1),np.log1p(M)])

def forecast(x,y,z,exposure,future):
    # Ridge logistic posterior. Fixed log-duration offset.
    mu=x.mean(0); scale=x.std(0).clip(.05)
    def transform(a): return np.c_[np.ones(len(a)),(a-mu)/scale]
    x,z=transform(x),transform(z)
    e=np.median(exposure)
    offset=np.log(exposure/e)
    prec=np.diag([1/9]+[5.]*(x.shape[1]-1))
    w=np.zeros(x.shape[1])
    def loss(w):
        eta=x@w+offset
        return (np.logaddexp(0.,eta)-y*eta).sum()+.5*w@prec@w
    for _ in range(50):
        p=expit(x@w+offset)
        grad=x.T@(p-y)+prec@w
        h=x.T@((p*(1-p))[:,None]*x)+prec
        if abs(grad).max()<1.e-6: break
        dw=np.linalg.solve(h,grad)
        t=1.
        while loss(w-t*dw)>loss(w)-1.e-4*t*grad@dw:
            t*=.5
            if t<1.e-10: raise ArithmeticError("forecast line search failed")
        w-=t*dw
    if abs(grad).max()>1.e-5: raise ArithmeticError("forecast nonconvergence")
    v=np.sum(z*(z@np.linalg.inv(h)),axis=1).clip(0.)
    loc=z@w+np.log(future/e)
    nodes,weights=np.polynomial.hermite.hermgauss(24)
    return expit(loc[:,None]+np.sqrt(2*v[:,None])*nodes)@weights/np.sqrt(np.pi)

def fit_predict(train,test,seed=42):
    beta=center(train)
    past=infer(train,beta); new=infer(test,beta)
    return dict(p=forecast(features(train,past),train['y'],features(test,new),
                           train['exposure'],test['exposure']),score=new[0])

def latent_sensitivity(prob, d):
    """Assume independent per-bird thinning d of a Poisson process of visits.
    This is a sensitivity scenario. It cannot estimate d from this benchmark.
    """
    d=np.asarray(d)
    if np.any((d<=0)|(d>1)): raise ValueError('d must be in (0,1]')
    p=np.asarray(prob).clip(0.,1.)
    with np.errstate(divide='ignore'):
        return -np.expm1(np.log1p(-p)/(d*d))
