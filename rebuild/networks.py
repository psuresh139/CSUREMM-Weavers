"""Nest-specific gatherings, detection-conditional SRI, and colony projections."""
from itertools import combinations
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

SEED=42

def prepare(frame):
    d=frame.copy()
    d['timestamp']=pd.to_datetime(d.timestamp)
    d['minute']=d.timestamp.dt.floor('min')
    # Common observation precision prevents second-resolution repeat reads from
    # receiving 60 times the weight of the historical minute logs.
    d=d.drop_duplicates(['bird_id','location_id','minute'])
    d['bin']=d.timestamp.dt.floor('5min')
    d['session']=pd.to_datetime(d.behavioral_date)
    d['seconds']=(d.minute-d.session).dt.total_seconds()
    return d

def memberships(d,method):
    keys=['behavioral_date','location_id']
    fits=[]; parts=[]
    if method=='fixed5':
        m=d[['behavioral_date','location_id','bird_id','bin']].drop_duplicates().copy()
        m['event']=m.behavioral_date.astype(str)+'|'+m.location_id.astype(str)+'|'+m.bin.astype(str)
        return m[['behavioral_date','location_id','bird_id','event']],pd.DataFrame()
    for (date,loc),g in d.groupby(keys,sort=True):
        # Fit timing density to occupied bird-minutes, with reproducible bounded
        # fitting cost. Score BIC on the same sample for every candidate K.
        x=g.seconds.to_numpy(float); unique=np.unique(x)
        sample=np.sort(x)
        if len(sample)>2000:sample=sample[np.linspace(0,len(sample)-1,2000).astype(int)]
        best=None
        if len(unique)<2 or len(sample)<3:
            labels=np.zeros(len(g),int); k=1; bic=None
        else:
            with threadpool_limits(limits=1):
                for k0 in range(1,min(8,len(unique),len(sample)//3)+1):
                    model=GaussianMixture(k0,random_state=SEED,reg_covar=1.,n_init=1,max_iter=100)
                    model.fit(sample.reshape(-1,1)); b=model.bic(sample.reshape(-1,1))
                    if best is None or b<best[0]:best=(b,model)
                bic,model=best;k=model.n_components;labels=model.predict(x.reshape(-1,1))
        # Enforce contiguous gatherings; mixture components may otherwise bridge
        # gaps or interleave. No event crosses a >10-minute observation gap.
        intervals=[]
        for lab in np.unique(labels):
            idx=np.flatnonzero(labels==lab);order=idx[np.argsort(x[idx])]
            splits=np.split(order,np.flatnonzero(np.diff(x[order])>600)+1)
            intervals.extend(splits)
        intervals.sort(key=lambda z:x[z].min())
        for j,idx in enumerate(intervals):
            h=g.iloc[idx][['behavioral_date','location_id','bird_id']].drop_duplicates().copy()
            h['event']=f'{date}|{loc}|g{j}'
            parts.append(h)
        fits.append(dict(behavioral_date=date,location_id=loc,k=k,bic=bic,occupied_bird_minutes=len(x),fit_sample=len(sample),events=len(intervals)))
    cols=['behavioral_date','location_id','bird_id','event']
    return (pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=cols)),pd.DataFrame(fits)

def associations(m,min_events=3,min_days=2):
    support=m.groupby('bird_id').agg(events=('event','nunique'),days=('behavioral_date','nunique'))
    eligible=support.index[(support.events>=min_events)&(support.days>=min_days)]
    m=m[m.bird_id.isin(eligible)].drop_duplicates(['bird_id','event'])
    days={b:set(g.behavioral_date) for b,g in m.groupby('bird_id')}
    counts=m.groupby('bird_id').event.nunique().to_dict()
    shared=Counter();shared_days=defaultdict(set)
    for event,g in m.groupby('event',sort=False):
        birds=sorted(g.bird_id.unique()); day=g.behavioral_date.iloc[0]
        for pair in combinations(birds,2):shared[pair]+=1;shared_days[pair].add(day)
    rows=[]
    for (a,b),n in sorted(shared.items()):
        da,db=days[a],days[b];x=len(shared_days[a,b]);both=len(da&db)
        ya=len(da-db);yb=len(db-da);yab=both-x
        rows.append(dict(bird_a=a,bird_b=b,shared_events=n,shared_days=x,ya=ya,yb=yb,yab=yab,
                         weight=x/(x+ya+yb+yab),event_sri=n/(counts[a]+counts[b]-n),
                         fraction_a=n/counts[a],fraction_b=n/counts[b]))
    return pd.DataFrame(rows,columns=['bird_a','bird_b','shared_events','shared_days','ya','yb','yab','weight','event_sri','fraction_a','fraction_b']),support.loc[eligible].reset_index(),m

def metrics(graph):
    g=graph; nodes=sorted(g)
    if not nodes:return pd.DataFrame()
    btw=nx.betweenness_centrality(g,weight='distance');hop=nx.betweenness_centrality(g)
    close=nx.harmonic_centrality(g,distance='distance');clust=nx.clustering(g,weight='weight')
    core=nx.core_number(g) if g.number_of_edges() else dict.fromkeys(g,0)
    eigen={}
    for comp in nx.connected_components(g):
        sub=g.subgraph(comp)
        if len(comp)==1:eigen[next(iter(comp))]=0.
        else:
            try:eigen.update(nx.eigenvector_centrality(sub,weight='weight',max_iter=2000,tol=1e-9))
            except nx.PowerIterationFailedConvergence:eigen.update(dict.fromkeys(comp,np.nan))
    communities=list(nx.community.louvain_communities(g,weight='weight',seed=SEED)) if g.number_of_edges() else [{n} for n in nodes]
    cm={b:i for i,c in enumerate(sorted(communities,key=lambda x:min(x))) for b in c}
    rows=[]
    for b in nodes:
        attrs=g.nodes[b];home=attrs.get('home_colony'); strengths=defaultdict(float)
        for c,e in g[b].items():strengths[g.nodes[c].get('home_colony')]+=e['weight']
        s=g.degree(b,weight='weight'); internal=strengths.get(home,0)
        rows.append(dict(bird_id=b,degree=g.degree(b),strength=s,betweenness=btw[b],hop_betweenness=hop[b],
                         harmonic_closeness=close[b],clustering=clust[b],eigenvector=eigen[b],kcore=core[b],
                         community=cm[b],internal_strength=internal,external_strength=s-internal,
                         participation=1-sum((v/s)**2 for v in strengths.values()) if s else 0.,**attrs))
    return pd.DataFrame(rows)

def affiliations(d):
    q=d.drop_duplicates(['bird_id','colony','bin']).groupby(['bird_id','colony']).size().rename('occupied_bins').reset_index()
    q['fraction']=q.occupied_bins/q.groupby('bird_id').occupied_bins.transform('sum')
    q=q.sort_values(['bird_id','occupied_bins','colony'],ascending=[True,False,True])
    home=q.drop_duplicates('bird_id').set_index('bird_id').colony.to_dict()
    ties=q.groupby('bird_id').occupied_bins.apply(lambda s:sum(s==s.max())>1).to_dict()
    return q,home,ties

def colony_graph(q,cutoff=.05,threshold=3):
    g=nx.Graph();g.add_nodes_from(sorted(q.colony.unique()));shared=Counter()
    retained=q[(q.fraction>=cutoff)&(q.fraction<=1-cutoff)]
    for b,h in retained.groupby('bird_id'):
        for pair in combinations(sorted(h.colony),2):shared[pair]+=1
    for (a,b),n in shared.items():
        if n>=threshold:g.add_edge(a,b,weight=n,distance=1/n)
    rows=[dict(colony_a=a,colony_b=b,shared_birds=e['weight']) for a,b,e in g.edges(data=True)]
    comp=[]
    for i,c in enumerate(sorted(nx.connected_components(g),key=lambda x:(-len(x),min(x)))):
        for n in sorted(c):comp.append(dict(colony=n,component=i,component_size=len(c),supercolony=len(c)>=2))
    return g,pd.DataFrame(rows,columns=['colony_a','colony_b','shared_birds']),pd.DataFrame(comp)
