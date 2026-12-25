"""Daytime HMM transport to whole withheld years and plots.

Four states are assumed for this comparison. This is transportability testing,
not an untouched confirmatory state-count selection or a duty classifier.
"""
import json,time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from latent.categorical import encode,pack,fit,fb


def score(x,lengths,model):
    return fb(x,lengths,model['emission'],np.broadcast_to(model['a'],(len(x),4,4)),model['pi'])[0]

def stability(best,fits):
    values=[]
    for other in fits:
        cost=np.array([[jensenshannon(a,b,base=2) for b in other['emission']] for a in best['emission']])
        i,j=linear_sum_assignment(cost);values.append(float(cost[i,j].max()))
    return max(values)

def stationary_distribution(a):
    k=len(a)
    matrix=np.vstack([a.T-np.eye(k),np.ones(k)])
    p=np.linalg.lstsq(matrix,np.r_[np.zeros(k),1.],rcond=None)[0]
    if p.min() < -1e-8:raise ValueError('Invalid stationary distribution')
    p=np.maximum(p,0);p/=p.sum()
    if not np.allclose(p@a,p,atol=1e-8):raise ValueError('Stationarity check failed')
    return p

def exchangeable_score(x,alpha):
    """Ordered-sequence joint probability under stable latent category preference.

    No multinomial coefficient: each observed ordered sequence is scored, with
    preference integrated out. Test counts enter likelihood, not parameter fitting.
    """
    counts=np.array([np.bincount(row[row>=0],minlength=20) for row in x])
    n=counts.sum(axis=1);total=alpha.sum()
    return gammaln(total)-gammaln(total+n)+(gammaln(counts+alpha)-gammaln(alpha)).sum(axis=1)

def fit_exchangeable(x):
    frequency=np.bincount(x[x>=0],minlength=20)+1e-3;mean=frequency/frequency.sum()
    objective=lambda log_tau:-exchangeable_score(x,mean*np.exp(log_tau)).sum()
    result=minimize_scalar(objective,bounds=(np.log(.01),np.log(1000)),method='bounded')
    if not result.success:raise RuntimeError('Exchangeable baseline optimizer failed')
    return mean*np.exp(result.x)

def support_design(d):
    bins=np.log1p(d.n_bins.to_numpy(float));coverage=d.known_active_fraction.to_numpy(float)
    return np.column_stack([bins,bins**2,coverage,bins*coverage])

def rescore_marginal(out):
    """Recompute a baseline from existing fitted models without refitting."""
    dest=out/'hmm_transfer';folds=pd.read_csv(dest/'fold_scores.csv',dtype={'heldout':str})
    sequences=pd.read_csv(dest/'sequence_scores.csv',dtype={'heldout':str})
    d=pd.read_csv(out/'daily_profiles.csv');d=d[(d.period=='daytime')&(d.n_bins>=5)].copy();d['category']=encode(d)
    for r in folds.itertuples():
        value=int(r.heldout) if r.axis=='year' else r.heldout
        q=d[d[r.axis]==value];x,lengths,keys,_=pack(q)
        train=d[d[r.axis]!=value].copy()
        train=train[train.groupby(['individual','year','plot']).category.transform('size')>=10]
        tx,_,_,_=pack(train);alpha=fit_exchangeable(tx);exchangeable=exchangeable_score(x,alpha)
        scale=StandardScaler().fit(support_design(train))
        baseline=LogisticRegression(C=1.,max_iter=2000).fit(scale.transform(support_design(train)),train.category)
        if np.max(baseline.n_iter_)>=2000:raise RuntimeError('Observation-support baseline did not converge')
        np.savez_compressed(dest/f'{r.axis}_{r.heldout}_support_baseline.npz',
            mean=scale.mean_,scale=scale.scale_,coef=baseline.coef_,intercept=baseline.intercept_,
            classes=baseline.classes_,exchangeable_alpha=alpha)
        f=np.load(dest/f'{r.axis}_{r.heldout}_model.npz')
        marginal=stationary_distribution(f['transition'])@f['emission']
        mapping={key:i for i,key in enumerate(keys)}
        idx=sequences.index[(sequences.axis==r.axis)&(sequences.heldout==r.heldout)]
        for j in idx:
            row=sequences.loc[j];i=mapping[row.individual,int(row.year),row['plot']]
            observed=x[i][x[i]>=0]
            if len(observed)!=row.observed_days:raise ValueError('Cached transfer input mismatch')
            sequences.at[j,'stationary_marginal_ll']=float(np.log(marginal[observed]).sum())
            sequences.at[j,'exchangeable_preference_ll']=float(exchangeable[i])
            h=q[(q.individual==row.individual)&(q.year==row.year)&(q['plot']==row['plot'])].sort_values('behavioral_date')
            if len(h)!=len(observed):raise ValueError('Observation-support baseline sequence alignment failed')
            probability=np.full((len(h),20),1e-6)
            probability[:,baseline.classes_]=baseline.predict_proba(scale.transform(support_design(h)))
            probability/=probability.sum(axis=1,keepdims=True)
            sequences.at[j,'support_conditioned_iid_ll']=float(np.log(probability[np.arange(len(h)),h.category.to_numpy()]).sum())
        h=sequences.loc[idx];gain=float((h.hmm_ll-h.stationary_marginal_ll).sum()/h.observed_days.sum())
        mask=(folds.axis==r.axis)&(folds.heldout==r.heldout)
        folds.loc[mask,'gain_over_hmm_stationary_marginal']=gain
        persistent_gain=float((sequences.loc[idx,'hmm_ll']-sequences.loc[idx,'exchangeable_preference_ll']).sum()/h.observed_days.sum())
        folds.loc[mask,'exchangeable_prior_concentration']=float(alpha.sum())
        folds.loc[mask,'gain_over_exchangeable_preference']=persistent_gain
        b=sequences.loc[idx].copy();b['difference']=b.hmm_ll-b.exchangeable_preference_ll
        g=b.groupby('individual').agg(difference=('difference','sum'),days=('observed_days','sum'))
        rng=np.random.default_rng(1742);rep=[]
        for _ in range(1000):
            draw=g.iloc[rng.integers(0,len(g),len(g))]
            rep.append(float(draw.difference.sum()/draw.days.sum()))
        folds.loc[mask,'exchangeable_gain_block_lower']=float(np.quantile(rep,.025))
        folds.loc[mask,'exchangeable_gain_block_upper']=float(np.quantile(rep,.975))
        support_gain=float((sequences.loc[idx,'hmm_ll']-sequences.loc[idx,'support_conditioned_iid_ll']).sum()/h.observed_days.sum())
        folds.loc[mask,'gain_over_support_conditioned_iid']=support_gain
        folds.loc[mask,'supports_transfer']=bool(r.converged and r.max_aligned_emission_js<=.25 and r.gain_over_training_iid>0 and gain>0 and persistent_gain>0 and support_gain>0)
    folds.to_csv(dest/'fold_scores.csv',index=False);sequences.to_csv(dest/'sequence_scores.csv',index=False)
    gate=json.loads((dest/'transfer_gate.json').read_text());gate['folds']=folds.to_dict('records')
    gate['stationary_baseline']='Exact normalized solution of pA=p; recomputed from cached fitted models, no refitting'
    gate['exchangeable_baseline']='Train-only optimized Dirichlet concentration with training population category mean; stable latent sequence preference, no temporal-order dependence'
    gate['support_baseline']='Train-only ridge multinomial IID categories from log occupied bins, its square, documented active fraction and interaction; conditioning on observed activity can also remove behavioral variation, so this is a sensitivity rather than causal effort correction'
    gate['status']='transfer_supported_in_all_folds' if folds.supports_transfer.all() else 'context_dependence_or_fit_limits'
    (dest/'transfer_gate.json').write_text(json.dumps(gate,indent=2));return gate

def run(out):
    dest=out/'hmm_transfer';dest.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(out/'daily_profiles.csv');d=d[(d.period=='daytime')&(d.n_bins>=5)].copy()
    d['category']=encode(d);rows=[];sequence_scores=[]
    for axis in ['year','plot']:
        if d[axis].nunique() < 2:continue
        for value in sorted(d[axis].unique()):
            label=f'{axis}_{value}';print('HMM transfer',label,flush=True)
            train=d[d[axis]!=value];test=d[d[axis]==value]
            tx,tl,tkeys,_=pack(train);vx,vl,vkeys,_=pack(test)
            overlap=len({k[0] for k in tkeys}&{k[0] for k in vkeys})
            fits=[fit(tx,tl,4,s) for s in [42,43,44]]
            best=max(fits,key=lambda f:f['ll'].sum());ll=score(vx,vl,best)
            frequencies=np.bincount(tx[tx>=0],minlength=20)+1e-3;iid=frequencies/frequencies.sum()
            observed=(vx>=0).sum(axis=1);iid_ll=np.array([np.log(iid[z[z>=0]]).sum() for z in vx])
            # Difference isolates ordering information: an IID marginal of the
            # fitted HMM captures richer category mixtures without dynamics.
            stationary=stationary_distribution(best['a'])
            marginal=stationary@best['emission'];marginal/=marginal.sum()
            mixture_ll=np.array([np.log(marginal[z[z>=0]]).sum() for z in vx])
            population_gain=float((ll-iid_ll).sum()/observed.sum())
            ordering_gain=float((ll-mixture_ll).sum()/observed.sum())
            raw=[]
            for i,key in enumerate(vkeys):
                raw.append(dict(axis=axis,heldout=str(value),individual=key[0],year=key[1],plot=key[2],
                    observed_days=int(observed[i]),hmm_ll=float(ll[i]),iid_ll=float(iid_ll[i]),
                    stationary_marginal_ll=float(mixture_ll[i]),seen_identity_in_training=key[0] in {k[0] for k in tkeys}))
            # Resample individuals, keeping all their held-out sequences together;
            # time/site dependence beyond identity remains a limitation.
            sd=pd.DataFrame(raw);sd['gain_sum']=sd.hmm_ll-sd.iid_ll
            groups=sd.groupby('individual').agg(gain=('gain_sum','sum'),days=('observed_days','sum'))
            rng=np.random.default_rng(1742);bootstrap=[]
            for _ in range(1000):
                chosen=rng.integers(0,len(groups),len(groups));g=groups.iloc[chosen]
                bootstrap.append(float(g.gain.sum()/g.days.sum()))
            converged=all(f['converged'] and np.min(np.diff(f['trace']))>=-1e-3 for f in fits)
            agreement=stability(best,fits)
            row=dict(axis=axis,heldout=str(value),training_sequences=len(tkeys),test_sequences=len(vkeys),
                test_individuals=len(groups),identity_overlap=overlap,observed_test_days=int(observed.sum()),
                converged=converged,max_aligned_emission_js=agreement,
                gain_over_training_iid=population_gain,gain_over_hmm_stationary_marginal=ordering_gain,
                individual_block_lower=float(np.quantile(bootstrap,.025)),individual_block_upper=float(np.quantile(bootstrap,.975)),
                supports_transfer=bool(converged and agreement<=.25 and population_gain>0 and ordering_gain>0))
            rows.append(row);sequence_scores+=raw
            np.savez_compressed(dest/f'{label}_model.npz',emission=best['emission'],transition=best['a'],initial=best['pi'])
            pd.DataFrame(rows).to_csv(dest/'fold_scores.csv',index=False)
            pd.DataFrame(sequence_scores).to_csv(dest/'sequence_scores.csv',index=False)
    if not rows:raise ValueError('At least two years or plots are required')
    gate=dict(status='transfer_supported_in_all_folds' if all(r['supports_transfer'] for r in rows) else 'context_dependence_or_fit_limits',
        folds=rows,design='Leave-one-year-out and leave-one-plot-out; fixed exploratory K4; train-only category frequencies and parameters',
        limitations=['Known individuals may occur in training and test; overlap explicitly reported',
            'Individual-block intervals do not account for all shared site/time dependence',
            'The four-state count is assumed, not estimated on each fold',
            'Observed-use states, not behavioral duties; missing days retain elapsed time'])
    (dest/'transfer_gate.json').write_text(json.dumps(gate,indent=2));return rescore_marginal(out)
