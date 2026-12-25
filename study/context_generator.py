"""Conditional location choices with recency and time-of-day effects."""
import numpy as np
import pandas as pd
from study.generative import location_probabilities

def clock_context(times):
    # Source wall-clock; timezone conversion is deliberately not inferred.
    return np.searchsorted([10,14],pd.DatetimeIndex(times).hour,side='right')

def fit(train,birds,locations,tau=20.,half_life=None):
    if train.empty:raise ValueError('Empty training set')
    bi={b:i for i,b in enumerate(birds)};li={l:i for i,l in enumerate(locations)}
    b=train.individual.map(bi).to_numpy();l=train.location_id.map(li).to_numpy()
    c=clock_context(train.bin)
    age=(train.bin.max()-train.bin).dt.total_seconds().to_numpy()/86400
    w=np.ones(len(train)) if half_life is None else 2.**(-age/half_life)
    counts=np.zeros((len(birds),len(locations)));np.add.at(counts,(b,l),w)
    pop=counts.sum(axis=0)+1;pop/=pop.sum()
    base=counts+20*pop;base/=base.sum(axis=1,keepdims=True)
    cc=np.zeros((3,len(birds),len(locations)));np.add.at(cc,(c,b,l),w)
    # Unseen individuals use the contextual population, rather than an arbitrary ID.
    cp=cc.sum(axis=1)+20*pop;cp/=cp.sum(axis=1,keepdims=True)
    prior=np.broadcast_to(base,(3,*base.shape)).copy()
    prior[:,counts.sum(axis=1)==0,:]=cp[:,None,:]
    p=cc+tau*prior;p/=p.sum(axis=2,keepdims=True)
    return p

def conditional_probabilities(frame,p,birds,locations):
    bi={b:i for i,b in enumerate(birds)};li={l:i for i,l in enumerate(locations)}
    b=frame.individual.map(bi).to_numpy();l=frame.location_id.map(li).to_numpy()
    c=clock_context(frame.bin);prob=p[c,b].copy()
    available=np.zeros_like(prob,dtype=bool)
    for indices in frame.groupby('bin',sort=False).indices.values():
        available[np.ix_(indices,np.unique(l[indices]))]=True
    prob*=available;prob/=prob.sum(axis=1,keepdims=True)
    if not np.allclose(prob.sum(axis=1),1) or not np.isfinite(prob).all():raise RuntimeError('Invalid conditional probabilities')
    return prob,np.log(prob[np.arange(len(frame)),l]),available.sum(axis=1)

def synthetic_checks():
    records=[]
    # Independent new days, balanced contexts; test labels never enter fit.
    for effect in [False,True]:
        gains=[]
        for seed in range(20):
            rng=np.random.default_rng(seed);rows=[]
            for day in range(30):
                for bird in range(20):
                    for hour in [8,12,16]:
                        c=clock_context([pd.Timestamp('2020-01-01')+pd.Timedelta(hours=hour)])[0]
                        chance=([.9,.5,.1][c] if effect else .5)
                        rows.append((str(bird),'A' if rng.random()<chance else 'B',pd.Timestamp('2020-01-01')+pd.Timedelta(days=day,hours=hour)))
            m=pd.DataFrame(rows,columns=['individual','location_id','bin']);train=m[m.bin<pd.Timestamp('2020-01-21')];test=m[m.bin>=pd.Timestamp('2020-01-21')]
            birds=sorted(m.individual.unique());loc=['A','B'];p=fit(train,birds,loc,20,None)
            base=location_probabilities(train,birds,loc)
            b=pd.Categorical(test.individual,categories=birds).codes;l=pd.Categorical(test.location_id,categories=loc).codes
            gains.append(float(np.mean(np.log(p[clock_context(test.bin),b,l])-np.log(base[b,l]))))
        records.append(dict(context_effect=effect,mean_gain=float(np.mean(gains)),positive_runs=int(sum(x>0 for x in gains)),runs=20))
    passed=records[0]['mean_gain']<=.01 and records[1]['mean_gain']>.1 and records[1]['positive_runs']==20
    if not passed:raise RuntimeError('Synthetic context/no-context calibration failed')
    return dict(passed=passed,experiments=records)
