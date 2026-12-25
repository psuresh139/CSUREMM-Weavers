"""Dynamic inner-product positions, pair residuals and a scheduled probability head."""
import numpy as np
import torch as t
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def _data(d):
    m = np.minimum(d["left"], d["right"]).astype(float)
    x = np.maximum(d["left"], d["right"]).astype(float)
    # Add half-counts to avoid infinite logits for a fully occupied history slice.
    offset = np.log((x+.5)/(d["bins"]-x+.5))
    overlap = d["overlap"].astype(float)
    shared = d["hits"] + d["ref"]
    if not ((shared <= overlap).all() and (overlap <= m).all() and
            (x <= d["bins"]).all() and (shared >= 0).all()):
        raise ValueError("Contradictory encounter counts")
    return m, offset, overlap, shared


def baselines(train):
    m, off, ov, shared = _data(train)
    def intercept(n, y, offset):
        # One-dimensional ridge fit with weak evidence damping for repeated bins.
        return brentq(lambda a: (((n*expit(offset+a)-y)/(1+.04*n)).sum()+a), -30,30)
    return intercept(m, ov, off), intercept(ov, shared, 0.)


def _ar(x, rho, sd):
    initial = x[:,0].square().sum()
    transitions = (x[:,1:]-rho*x[:,:-1]).square().sum()
    return (initial+transitions/(1-rho**2))/(2*sd*sd)


def infer(d, base, seed=42, steps=155):
    """All shared parameters frozen. Each graph's MAP fit uses only its own history."""
    m, off, ov, shared = _data(d)
    idx, jdx, graph = [t.tensor(d[k], dtype=t.long) for k in ('i','j','graph')]
    idx,jdx = t.minimum(idx,jdx),t.maximum(idx,jdx)
    nodes = int(max(idx.max(),jdx.max()))+1
    graphs = int(graph.max())+1
    n = m.shape[0]
    nt = m.shape[1]
    tensors = lambda *args: [t.tensor(a,dtype=t.float32) for a in args]
    weight1, counts1, weight2, counts2, offset = tensors(
        m/(1+.04*m), ov/(1+.04*m), ov/(1+.04*ov), shared/(1+.04*ov), off+base[0])
    # Seed each graph independently to remove dependence on test packing order.
    start = np.zeros((nodes,1,3), dtype=np.float32)
    for g in np.unique(d['graph']):
        a = d['graph']==g
        ids = np.union1d(d['i'][a],d['j'][a])
        start[ids] = np.random.default_rng(seed).normal(0,.24,(len(ids),1,3))
    z = t.tensor(start).expand(-1,nt,-1).clone().requires_grad_()
    u = t.zeros((n,nt),requires_grad=True)
    act = t.zeros(nodes,requires_grad=True)
    env = t.zeros((graphs,nt),requires_grad=True)
    opt = t.optim.Adam([z,u,act,env],lr=.07)
    def loss():
        geom=(z[idx]*z[jdx]).sum(-1)
        phi=geom+u+env[graph]+(act[idx]+act[jdx])[:,None]
        a,b = phi+offset, phi+float(base[1])
        nll = (weight1*t.nn.functional.softplus(a)-counts1*a+
               weight2*t.nn.functional.softplus(b)-counts2*b).sum()
        reg = (_ar(z,.87,.78)+_ar(u,.80,.78)+
               .5*(env/.5).square().sum()+.5*(act/.45).square().sum())
        return nll+reg
    values=[]
    for step in range(steps):
        if step==int(.75*steps):
            opt.param_groups[0]['lr']=.014
        opt.zero_grad()
        obj=loss()
        if step in [0, steps-11]:
            values.append(float(obj.detach()))
        obj.backward()
        opt.step()
    with t.no_grad():
        values.append(float(loss()))
        geom=(z[idx]*z[jdx]).sum(-1)
        movement=(z[:,1:]-z[:,:-1]).square().sum(-1).mean().sqrt()
        return dict(strength=(geom+u).numpy(),geometry=geom.numpy(),movement=float(movement),
                    node=(act[idx]+act[jdx]).numpy(),objectives=values)


def _features(d, state):
    # Endpoint-invariant covariates. Count the same activity only once per endpoint.
    total=lambda key: d[key].sum(1)
    h,r,l,k=map(total, ('hits','ref','left','right'))
    s=state["strength"]
    return np.column_stack([np.log1p(l)+np.log1p(k),
        np.abs(np.log1p(l)-np.log1p(k)), np.log1p(total('bins')),np.log1p(h),
        np.log1p(r),np.log1p(total('expected')),np.log1p(total('overlap')),
        np.log1p(d['hits'][:,-2:].sum(1)),s.mean(1),s[:,-1],
        state['geometry'][:,-1], state['node']])


def fit_predict(train, test, seed=42):
    old=t.get_num_threads()
    try:
        t.set_num_threads(1)
        with threadpool_limits(limits=1):
            b=baselines(train)
            trainfit=infer(train,b,seed)
            testfit=infer(test,b,seed)
            y=np.asarray(train['y'],float)
            scale=StandardScaler()
            x=scale.fit_transform(_features(train, trainfit))
            xt=scale.transform(_features(test,testfit))
            norm=max(1.,np.median(train["exposure"]))
            off=np.log(train['exposure']/norm)
            def objective(w):
                v=off+w[0]+x@w[1:]
                r=expit(v)-y
                return ((np.logaddexp(0,v)-y*v).sum()+5*w[1:]@w[1:]+.005*w[0]**2,
                        np.r_[r.sum()+.01*w[0],x.T@r+10*w[1:]])
            fit=minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B')
            if not fit.success: raise RuntimeError(fit.message)
            p=expit(np.log(test['exposure']/norm)+fit.x[0]+xt@fit.x[1:])
            return dict(p=p, score=testfit['strength'][:,-1].copy())
    finally:
        t.set_num_threads(old)
