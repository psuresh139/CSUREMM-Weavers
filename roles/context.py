"""Soft weekly structural profiles with observation baselines and null checks.

NMF factors are candidate descriptions, not inferred behavioral duties.
"""
from itertools import combinations
from collections import defaultdict
import json
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.linear_model import Ridge
from sklearn.exceptions import ConvergenceWarning

FEATURES=['strength','clustering','participation','partner_turnover','location_entropy']
BASELINE=['log_bins','days','log_locations','covered_fraction']
SEEDS=[42,43,44]


def weekly_features(m):
    m=m.copy();m['week']=m.bin.dt.to_period('W-SUN').dt.start_time
    rows=[];previous={}
    for (col,week),h in m.groupby(['colony','week'],sort=True):
        events=h.groupby('event').individual.apply(lambda x:set(x))
        days=h.groupby('individual').behavioral_date.apply(set).to_dict()
        counts=h.groupby('individual').agg(n_bins=('event','nunique'),days=('behavioral_date','nunique'))
        good=set(counts.index[(counts.n_bins>=20)&(counts.days>=3)])
        if len(good)<10:continue
        pairs=defaultdict(set)
        eventday=h.drop_duplicates('event').set_index('event').behavioral_date.to_dict()
        for e,group in events.items():
            for pair in combinations(sorted(group&good),2):pairs[pair].add(eventday[e])
        g=nx.Graph();g.add_nodes_from(sorted(good))
        for (a,b),shared in pairs.items():
            g.add_edge(a,b,weight=len(shared)/len(days[a]|days[b]))
        communities=nx.community.louvain_communities(g,weight='weight',seed=42) if g.number_of_edges() else [{b} for b in good]
        community={b:i for i,s in enumerate(communities) for b in s}
        clustering=nx.clustering(g,weight='weight')
        for bird in sorted(good):
            z=h[h.individual==bird];partners=set(g[bird]);strength=g.degree(bird,weight='weight')
            groupstrength=defaultdict(float)
            for p,edge in g[bird].items():groupstrength[community[p]]+=edge['weight']
            participation=1-sum((s/strength)**2 for s in groupstrength.values()) if strength else 0
            old=previous.get((col,bird));turnover=np.nan
            if old and week-old[0]==pd.Timedelta(days=7):
                union=partners|old[1];turnover=1-len(partners&old[1])/len(union) if union else 0.
            previous[col,bird]=(week,partners)
            p=z.location_id.value_counts(normalize=True);entropy=float(-(p*np.log(p)).sum())
            rows.append(dict(colony=col,week=week,individual=bird,strength=strength/(len(g)-1),
                clustering=clustering[bird],participation=participation,partner_turnover=turnover,
                location_entropy=entropy,n_bins=len(z),days=z.behavioral_date.nunique(),
                n_locations=z.location_id.nunique(),covered_fraction=float(z.covered.mean()),
                graph_nodes=len(g),degree=len(partners)))
    return pd.DataFrame(rows)


def model(x,k,seed):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always',ConvergenceWarning)
        f=NMF(n_components=k,init='random',random_state=seed,max_iter=2000,tol=1e-5,
              solver='cd',alpha_W=0.,alpha_H=0.)
        w=f.fit_transform(x)
    converged=not any(issubclass(r.category,ConvergenceWarning) for r in recorded)
    return f,w,converged


def cosine_alignment(a,b):
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    b=b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
    similarities=a@b.T;i,j=linear_sum_assignment(-similarities)
    return float(similarities[i,j].min()),j


def split_weeks(d):
    d=d.copy();d['split']=''
    for _,idx in d.groupby(['year','plot','period','colony']).groups.items():
        weeks=sorted(d.loc[idx,'week'].unique());n=len(weeks)
        if n<6:d.loc[idx,'split']='insufficient';continue
        train_end=max(2,int(n*.5));val_end=max(train_end+1,int(n*.75))
        for i,week in enumerate(weeks):
            use=[j for j in idx if d.at[j,'week']==week]
            d.loc[use,'split']='train' if i<train_end else 'validation' if i<val_end else 'test'
    return d


def fit_roles(d,out,job=None,features=None):
    features=FEATURES if features is None else features
    out.mkdir(parents=True,exist_ok=True)
    d=split_weeks(d)
    d['log_bins']=np.log1p(d.n_bins);d['log_locations']=np.log1p(d.n_locations)
    # Unknown previous-week turnover is not zero; complete-case exclusion explicit.
    excluded=d[d[features].isna().any(axis=1)|(d.split=='insufficient')]
    excluded.to_csv(out/'profile_exclusions.csv',index=False)
    d=d[~d.index.isin(excluded.index)].copy().reset_index(drop=True)
    d.to_csv(out/'model_profiles.csv',index=False)
    counts=d.split.value_counts().to_dict()
    if min(counts.get(s,0) for s in ['train','validation','test'])<50:
        (out/'role_gate.json').write_text(json.dumps(dict(status='scientific_stop',reason='Too few complete profiles per blocked split',counts=counts),indent=2));return
    train=d.split=='train';val=d.split=='validation';test=d.split=='test'
    # Baseline fitted only on early weeks. Context indicators represent known
    # environmental strata, never bird identity. All context levels occur in train.
    context=d[['year','plot','period','colony']].astype(str).agg('|'.join,axis=1)
    dummy=pd.get_dummies(context,dtype=float)
    b=np.column_stack([d[BASELINE].to_numpy(float),dummy.to_numpy(float)])
    baseline=Ridge(alpha=10).fit(b[train],d.loc[train,features].to_numpy(float))
    predicted=baseline.predict(b);raw=d[features].to_numpy(float);residual=raw-predicted
    scale=np.std(residual[train],axis=0,ddof=1)
    active=scale>1e-6
    if active.sum()<2:
        (out/'role_gate.json').write_text(json.dumps(dict(status='scientific_stop',reason='Observation baseline leaves fewer than two variable features'),indent=2));return
    scale=np.maximum(scale,1e-6)
    # Positive translation permits nonnegative factorization of signed deviations.
    # The translation is shared with nulls; K1 can absorb the common offset.
    x=np.clip(residual/scale,-3,3)+3
    d[[f'residual_{f}' for f in features]]=residual
    d.to_csv(out/'residual_profiles.csv',index=False)
    candidates=[];models={}
    for k in range(1,5):
        fits=[]
        for seed in SEEDS:
            if job is not None: job.check(f'role NMF K{k} seed{seed}')
            f,w,converged=model(x[train],k,seed)
            validation=f.transform(x[val]);loss=float(np.mean((x[val]-validation@f.components_)**2))
            fits.append((loss,f,w,converged,seed))
        best=min(fits,key=lambda z:z[0]);loss,f,w,converged,seed=best
        stability=min(cosine_alignment(f.components_,z[1].components_)[0] for z in fits)
        candidates.append(dict(k=k,validation_mse=loss,seed_stability=stability,converged=all(z[3] for z in fits),seed=seed,
            compression=k<len(features)))
        models[k]=f
    c=pd.DataFrame(candidates);c.to_csv(out/'model_selection.csv',index=False)
    # A factor per observed feature is a saturated reconstruction, not evidence
    # of a latent description. Retain its diagnostic fit but forbid selecting it.
    valid=c[c.converged&(c.seed_stability>=.8)&c.compression]
    if valid.empty:
        (out/'role_gate.json').write_text(json.dumps(dict(status='scientific_stop',reason='No numerically converged stable NMF candidate',counts=counts),indent=2));return
    # Prefer simpler model unless extra factors achieve >=5% validation improvement.
    k=1;loss=float(c.loc[c.k==1,'validation_mse'].iloc[0])
    for r in valid.sort_values('k').itertuples():
        if r.validation_mse<loss*.95:k=int(r.k);loss=r.validation_mse
    f=models[k];weights=f.transform(x);testloss=float(np.mean((x[test]-weights[test]@f.components_)**2))
    one=models[1];one_loss=float(np.mean((x[test]-one.transform(x[test])@one.components_)**2))
    late,_,late_converged=model(x[test],k,42)
    temporal_alignment,order=cosine_alignment(f.components_,late.components_)
    # Independent feature shuffles preserve each context-week's marginal values;
    # they test multivariate coordination, not an animal-network causal null.
    null_rows=[]
    rng=np.random.default_rng(1742)
    groups=list(d.groupby(['year','plot','period','colony','week']).groups.values())
    for n in range(99):
        if job is not None: job.check(f'role feature-null {n+1}/99')
        shuffled=x.copy()
        for idx in groups:
            idx=np.asarray(list(idx))
            for j in range(x.shape[1]):shuffled[idx,j]=rng.permutation(x[idx,j])
        fn,_,cn=model(shuffled[train],k,42);f1,_,c1=model(shuffled[train],1,42)
        lk=float(np.mean((shuffled[test]-fn.transform(shuffled[test])@fn.components_)**2))
        l1=float(np.mean((shuffled[test]-f1.transform(shuffled[test])@f1.components_)**2))
        null_rows.append(dict(permutation=n,improvement=l1-lk,converged=cn and c1))
        pd.DataFrame(null_rows).to_csv(out/'feature_null.csv',index=False)
    improvement=one_loss-testloss;null=pd.DataFrame(null_rows)
    tail=(1+int((null.improvement>=improvement).sum()))/(len(null)+1)
    # Two regime tests: conservative Bonferroni control, including the exploratory
    # night branch. Model count was selected on separate validation weeks.
    supported=bool(k>1 and late_converged and temporal_alignment>=.8 and tail<=.025 and null.converged.all() and improvement>0)
    load=pd.DataFrame(f.components_,columns=features);load['factor']=range(k);load.to_csv(out/'loadings.csv',index=False)
    np.savez_compressed(out/'model_arrays.npz',components=f.components_,baseline_coef=baseline.coef_,
        baseline_intercept=baseline.intercept_,scale=scale,context_columns=np.asarray(dummy.columns,dtype=str),
        features=np.asarray(features),baseline_features=np.asarray(BASELINE))
    for i in range(k):d[f'factor_{i}']=weights[:,i]
    # Factor scale is arbitrary: use contribution-weighted soft membership.
    contribution=weights*f.components_.sum(axis=1)
    contribution/=np.maximum(contribution.sum(axis=1,keepdims=True),1e-12)
    for i in range(k):d[f'membership_{i}']=contribution[:,i]
    d.to_csv(out/'role_scores.csv',index=False)
    baseline_mse=np.mean((raw[test]-predicted[test])**2,axis=0)
    checks=[]
    for j,feature in enumerate(features):
        def correlation(a,b):
            return float(spearmanr(a,b).statistic) if np.std(a)>1e-10 and np.std(b)>1e-10 else None
        checks.append(dict(feature=feature,baseline_test_mse=float(baseline_mse[j]),
            residual_logbins_spearman=correlation(residual[test,j],d.loc[test,'log_bins']),
            residual_locations_spearman=correlation(residual[test,j],d.loc[test,'log_locations'])))
    pd.DataFrame(checks).to_csv(out/'observation_baseline_checks.csv',index=False)
    gate=dict(status='supported_exploratory_profiles' if supported else 'scientific_stop',
        reason='Requires stable late-week loadings and excess coordination over marginal feature null; no duties or discrete personality classes',
        profiles=len(d),individuals=d.individual.nunique(),counts=counts,selected_k=k,features=features,
        test_mse=testloss,one_factor_test_mse=one_loss,improvement=improvement,
        temporal_loading_alignment=temporal_alignment,late_fit_converged=late_converged,
        feature_null_tail=tail,feature_nulls=99,feature_null_all_converged=bool(null.converged.all()),
        residual_clip_fraction=float((np.abs(residual/scale)>3).mean()),
        effective_units='dependent individual-weeks; held-out weeks within colony-season, not independent RFID reads',
        transform='train-only Ridge observation/context baseline; residual/trainSD clipped +/-3 then translated +3',
        interpretation='candidate continuous structural descriptions; NMF is not a dynamic block model')
    (out/'role_gate.json').write_text(json.dumps(gate,indent=2))
