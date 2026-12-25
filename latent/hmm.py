"""Full-covariance Gaussian HMM, masked calendar days, scaled EM.

Individual transitions use a two-stage empirical-Bayes shrinkage approximation,
not a jointly fitted random-effect HMM. Gates prevent interpreting unsupported
individual differences as stable traits.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from latent.profiles import write

FEATURES=['nest_entropy','n_partners','social_fraction']

def transform(d):
    return np.column_stack([np.log1p(d.nest_entropy),np.log1p(d.n_partners),np.log(np.clip(d.social_fraction,.02,.98)/np.clip(1-d.social_fraction,.02,.98))])

def emissions(x,means,covs):
    b,t,dim=x.shape;k=len(means);lp=np.zeros((b,t,k));observed=np.isfinite(x).all(axis=2)
    for j in range(k):
        delta=np.nan_to_num(x-means[j]);inv=np.linalg.inv(covs[j]);sign,ld=np.linalg.slogdet(covs[j])
        if sign<=0:raise ValueError('Nonpositive emission covariance')
        lp[:,:,j]=-.5*(dim*np.log(2*np.pi)+ld+np.einsum('bti,ij,btj->bt',delta,inv,delta))
    lp[~observed]=0
    return lp,observed

def fb(x,lengths,means,covs,a,pi):
    lp,observed=emissions(x,means,covs)
    return fb_log(lp,lengths,a,pi,observed)

def fb_log(lp,lengths,a,pi,observed):
    b,t,k=lp.shape
    # Row-wise offsets stabilize Gaussian likelihoods; masked emissions equal1.
    offset=lp.max(axis=2);e=np.exp(lp-offset[:,:,None]);alpha=np.zeros_like(e);scale=np.ones((b,t));alive=np.arange(t)[None,:]<lengths[:,None]
    alpha[:,0]=pi*e[:,0];scale[:,0]=alpha[:,0].sum(axis=1);alpha[:,0]/=scale[:,0,None]
    for s in range(1,t):
        alpha[:,s]=np.einsum('bi,bij->bj',alpha[:,s-1],a)*e[:,s];scale[:,s]=alpha[:,s].sum(axis=1);alpha[:,s]/=scale[:,s,None]
    beta=np.ones_like(alpha)
    for s in range(t-2,-1,-1):
        beta[:,s]=np.einsum('bij,bj->bi',a,e[:,s+1]*beta[:,s+1])/scale[:,s+1,None];beta[s+1>=lengths,s]=1
    gamma=alpha*beta;gamma/=gamma.sum(axis=2,keepdims=True);gamma[~alive]=0
    xi=np.zeros((b,max(t-1,0),k,k))
    for s in range(t-1):
        v=alpha[:,s,:,None]*a*(e[:,s+1]*beta[:,s+1])[:,None,:];v/=v.sum(axis=(1,2))[:,None,None];v[s+1>=lengths]=0;xi[:,s]=v
    ll=((np.log(scale)+offset)*alive).sum(axis=1)
    return ll,gamma,xi,observed&alive

def fit(x,lengths,k,seed,maxiter=200):
    observed=x[np.isfinite(x).all(axis=2)];km=KMeans(k,n_init=5,random_state=seed).fit(observed);means=km.cluster_centers_
    covs=np.array([np.cov(observed.T)+np.eye(x.shape[2])*.05 for _ in range(k)])
    a=np.full((k,k),.15/max(1,k-1));np.fill_diagonal(a,.85 if k>1 else 1);pi=np.full(k,1/k);trace=[]
    for iteration in range(maxiter):
        aa=np.broadcast_to(a,(len(x),k,k));ll,gamma,xi,mask=fb(x,lengths,means,covs,aa,pi);trace.append(float(ll.sum()))
        if iteration>2 and abs(trace[-1]-trace[-2])<1e-5*(1+abs(trace[-2])):break
        pi=gamma[:,0].sum(axis=0)+1e-6;pi/=pi.sum();a=xi.sum(axis=(0,1))+1e-5;a/=a.sum(axis=1,keepdims=True)
        for j in range(k):
            w=gamma[:,:,j][mask];total=w.sum();means[j]=(observed*w[:,None]).sum(axis=0)/total
            diff=observed-means[j];cov=np.einsum('ni,n,nj->ij',diff,w,diff)/total
            vals,vec=np.linalg.eigh(cov);covs[j]=(vec*np.maximum(vals,.01))@vec.T
    ll,gamma,xi,mask=fb(x,lengths,means,covs,np.broadcast_to(a,(len(x),k,k)),pi)
    return dict(means=means,covs=covs,a=a,pi=pi,trace=trace,ll=ll,gamma=gamma,xi=xi,mask=mask,converged=iteration<maxiter-1)

def pack(d):
    sequences=[];keys=[];dates=[];rows=[]
    for key,h in d.groupby(['individual','year','plot'],sort=True):
        h=h.sort_values('behavioral_date');start=pd.Timestamp(h.behavioral_date.iloc[0]);end=pd.Timestamp(h.behavioral_date.iloc[-1]);grid=pd.date_range(start,end,freq='D')
        if len(h)<10:continue
        x=np.full((len(grid),3),np.nan);idx=(pd.to_datetime(h.behavioral_date)-start).dt.days.to_numpy();x[idx]=h[['x0','x1','x2']].to_numpy();sequences.append(x);keys.append(key);dates.append(grid);rows.append(h)
    length=np.array([len(s) for s in sequences]);x=np.full((len(sequences),length.max(),3),np.nan)
    for i,s in enumerate(sequences):x[i,:len(s)]=s
    return x,length,keys,dates

def run_hmm(out):
    d=pd.read_csv(out/'daily_profiles.csv');d=d[d.n_bins>=5].copy();dest=out/'hmm';dest.mkdir(exist_ok=True);summaries=[];gates=[];assignments=[];tendencies=[];tendency_checks=[]
    for period,q in d.groupby('period'):
        print('HMM',period,flush=True)
        # Residualize measurable context/observation effects rather than allowing
        # states to simply encode plots, years, or logger coverage.
        context=pd.get_dummies(q.year.astype(str)+'_'+q['plot'],dtype=float)
        design=np.column_stack([context.to_numpy(),np.log1p(q.n_bins),q.known_active_fraction]);raw=transform(q)
        day=pd.to_datetime(q.behavioral_date);groups=q.groupby(['individual','year','plot']).behavioral_date
        first=pd.to_datetime(groups.transform('min'));last=pd.to_datetime(groups.transform('max'));cut=np.maximum(2,((last-first).dt.days.add(1)*.8).astype(int));train_rows=((day-first).dt.days<cut).to_numpy()
        coef=np.linalg.lstsq(design[train_rows],raw[train_rows],rcond=None)[0];resid=raw-design@coef;scale=resid[train_rows].std(axis=0);q[['x0','x1','x2']]=resid/scale
        baselines=q[train_rows].groupby('individual')[['x0','x1','x2']].mean()
        write(baselines.reset_index(),dest/f'{period}_individual_baselines.csv')
        # Do not subtract noisy individual sample means: this can manufacture
        # extra state clusters when training histories have different occupancy.
        # Baselines remain exported for external trait/state diagnostics.
        x,lengths,keys,dates=pack(q);train_lengths=np.maximum(2,(lengths*.8).astype(int));train=x.copy()
        for i,n in enumerate(train_lengths):train[i,n:]=np.nan
        candidates=[];nobs=int(np.isfinite(train).all(axis=2).sum())
        for k in [1,2,3,4]:
            fits=[fit(train,train_lengths,k,seed) for seed in [42,43,44]]
            best=max(fits,key=lambda f:f['ll'].sum());parameters=k*3+k*6+k*(k-1)+k-1
            full_ll,ga,xi,mask=fb(x,lengths,best['means'],best['covs'],np.broadcast_to(best['a'],(len(x),k,k)),best['pi'])
            test_ll=float((full_ll-best['ll']).sum())
            testmask=mask&~best['mask'];gm=GaussianMixture(k,n_init=3,reg_covar=.01,random_state=42).fit(train[best['mask']]);iid_test_ll=float(gm.score_samples(x[testmask]).sum())
            test_obs=int(mask.sum()-best['mask'].sum());occ=(best['gamma']*best['mask'][:,:,None]).sum(axis=(0,1));occ/=occ.sum()
            # Align alternate fits to quantify initialization stability, not
            # merely convergence to some numerical local optimum.
            stability=[]
            for other in fits:
                cost=((best['means'][:,None]-other['means'][None,:])**2).sum(axis=2);ii,jj=linear_sum_assignment(cost);mapping=np.zeros(k,int);mapping[jj]=ii
                labels=mapping[other['gamma'].argmax(axis=2)];ref=best['gamma'].argmax(axis=2);stability.append(float((labels[best['mask']]==ref[best['mask']]).mean()))
            separation=[]
            for s in range(k):
                for target in range(s+1,k):
                    delta=best['means'][s]-best['means'][target];pooled=(best['covs'][s]+best['covs'][target])/2
                    separation.append(float(np.sqrt(delta@np.linalg.inv(pooled)@delta)))
            min_separation=min(separation) if separation else None
            monotonic=bool(np.min(np.diff(best['trace']))>=-1e-3) if len(best['trace'])>1 else True
            row=dict(period=period,k=k,train_observed_days=nobs,test_observed_days=test_obs,train_ll=float(best['ll'].sum()),test_ll_per_observed_day=test_ll/test_obs,hmm_gain_over_iid_mixture=(test_ll-iid_test_ll)/test_obs,bic=-2*best['ll'].sum()+parameters*np.log(nobs),converged=best['converged'],monotonic=monotonic,min_state_fraction=float(occ.min()),min_seed_agreement=min(stability),min_mahalanobis_separation=min_separation,iterations=len(best['trace']))
            summaries.append(row);candidates.append((row,best))
        # Deliberately conservative model choice: smallest stable state model
        # within 10 BIC units of best; K1 remains a legitimate no-states result.
        valid=[(r,f) for r,f in candidates if r['converged'] and r['monotonic'] and r['min_state_fraction']>=.03 and r['min_seed_agreement']>=.8 and (r['k']==1 or r['min_mahalanobis_separation']>=2)]
        if not valid:gates.append(dict(period=period,passed=False,reason='No candidate passes convergence/support/stability'));continue
        minbic=min(r['bic'] for r,f in valid);row,model=min([(r,f) for r,f in valid if r['bic']<=minbic+10],key=lambda z:z[0]['k']);k=row['k']
        ll,gamma,xi,mask=fb(x,lengths,model['means'],model['covs'],np.broadcast_to(model['a'],(len(x),k,k)),model['pi'])
        np.savez(dest/f'{period}_model.npz',means=model['means'],covariances=model['covs'],transition=model['a'],initial=model['pi'],residualization_coef=coef,scale=scale,context_columns=context.columns.to_numpy(dtype=str))
        write(pd.DataFrame(model['means'],columns=FEATURES).assign(state=np.arange(k)),dest/f'{period}_state_means.csv');write(pd.DataFrame(model['a']),dest/f'{period}_transition.csv')
        for i,key in enumerate(keys):
            for j,date in enumerate(dates[i]):
                r=dict(individual=key[0],year=key[1],plot=key[2],period=period,date=date.strftime('%Y-%m-%d'),observed=bool(mask[i,j]),state=int(gamma[i,j].argmax()),confidence=float(gamma[i,j].max()))
                r.update({f'p_state_{s}':float(gamma[i,j,s]) for s in range(k)});assignments.append(r)
        changes=[]
        for i,key in enumerate(keys):
            labels=gamma[i].argmax(axis=1);confidence=gamma[i].max(axis=1)
            paired=mask[i,:-1]&mask[i,1:]&(confidence[:-1]>=.8)&(confidence[1:]>=.8)
            changes.append(dict(individual=key[0],year=key[1],plot=key[2],period=period,observed_adjacent_confident_pairs=int(paired.sum()),state_changes=int((paired&(labels[:-1]!=labels[1:])).sum())))
        write(pd.DataFrame(changes),dest/f'{period}_within_individual_changes.csv')
        transitioning=sum(r['state_changes']>0 for r in changes)
        temporal_supported=k>1 and row['hmm_gain_over_iid_mixture']>0 and transitioning>=max(10,int(.05*len(keys)))
        probability_check=bool(np.allclose(gamma.sum(axis=2)[np.arange(x.shape[1])[None,:]<lengths[:,None]],1))
        gates.append(dict(period=period,passed=probability_check,selected_k=k,selection='minimum stable K within 10 BIC of stable best',state_interpretation_supported=temporal_supported,sequences=len(keys),sequences_with_supported_changes=transitioning,**{n:row[n] for n in ['min_seed_agreement','min_state_fraction','test_ll_per_observed_day','hmm_gain_over_iid_mixture','min_mahalanobis_separation']}))
        # Stage4: fixed-population emission model, early-window individual
        # transition shrinkage, evaluated in final20% calendar days.
        if not temporal_supported:continue
        training=model['xi'];trainmask=model['mask'];pairmask=trainmask[:,:-1]&trainmask[:,1:]
        counts=(training*pairmask[:,:,None,None]).sum(axis=1)
        for tau in [10,30,100]:
            counts_by_id={}
            for i,key in enumerate(keys):counts_by_id.setdefault(key[0],np.zeros((k,k)));counts_by_id[key[0]]+=counts[i]
            ai=np.array([(counts_by_id[key[0]]+tau*model['a'])/(counts_by_id[key[0]].sum(axis=1,keepdims=True)+tau) for key in keys])
            lli,_,_,_=fb(x,lengths,model['means'],model['covs'],ai,model['pi']);lit,_,_,_=fb(train,train_lengths,model['means'],model['covs'],ai,model['pi'])
            gain=float(((lli-lit)-(ll-model['ll'])).sum())/row['test_observed_days']
            tendency_checks.append(dict(period=period,prior_transitions_per_row=tau,heldout_loglik_gain_per_observed_day=gain,supports_personalized_transitions=gain>0))
            if tau==30:
                for bird,count in counts_by_id.items():
                    posterior=count+tau*model['a'];rng=np.random.default_rng(42)
                    for s in range(k):
                        draws=rng.dirichlet(posterior[s],size=2000)
                        for target in range(k):tendencies.append(dict(individual=bird,period=period,from_state=s,to_state=target,expected_observed_transitions=float(count[s].sum()),posterior_mean=float(posterior[s,target]/posterior[s].sum()),lower=float(np.quantile(draws[:,target],.025)),upper=float(np.quantile(draws[:,target],.975)),adequate_support=count[s].sum()>=20,uncertainty='conditional Dirichlet approximation; excludes emission/parameter uncertainty'))
    write(pd.DataFrame(summaries),dest/'candidate_checks.csv');write(pd.DataFrame(assignments),dest/'state_posteriors.csv.gz');write(pd.DataFrame(tendencies),dest/'individual_transitions.csv');write(pd.DataFrame(tendency_checks),dest/'individual_transition_checks.csv')
    (out/'hmm_gate.json').write_text(json.dumps(dict(passed=all(g['passed'] for g in gates),regimes=gates),indent=2))
    (out/'individual_gate.json').write_text(json.dumps(dict(implemented=True,method='two-stage expected-count Dirichlet shrinkage approximation, not a jointly estimated random-effect HMM',checks=tendency_checks,interpretation='No stable individual transition tendency claimed without positive held-out gain and sufficient observed adjacent-day transitions.'),indent=2))
    if not all(g['passed'] for g in gates):raise RuntimeError('HMM gate failed')
