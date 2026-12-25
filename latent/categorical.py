"""Joint categorical observed-use HMM: structural zeros are explicit categories.

Shares the exhaustive-path-tested forward/backward kernel with Gaussian pilot.
No residual demeaning of structural zeros. Metadata/effort remain external checks.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from latent.hmm import fb_log
from latent.profiles import write

LABELS=[]
for spatial in ['single_nest','multiple_nests']:
    LABELS.append(spatial+'|no_observed_partner')
    for partners in ['one_partner','two_or_three_partners','four_plus_partners']:
        for co in ['low_co_fraction','medium_co_fraction','high_co_fraction']:LABELS.append(spatial+'|'+partners+'|'+co)


def encode(d,co_cutpoints=(1/3,2/3)):
    if not np.allclose(d.n_partners,np.floor(d.n_partners)):raise ValueError('Daily partner counts must be integers')
    if ((d.n_partners==0)!=(d.social_fraction==0)).any():raise ValueError('Inconsistent partner/co-detection observations')
    spatial=(d.nest_entropy.to_numpy()>1e-9).astype(int)
    partners=d.n_partners.to_numpy();co=d.social_fraction.to_numpy()
    breadth=np.where(partners<=1,0,np.where(partners<=3,1,2));level=np.where(co<=co_cutpoints[0],0,np.where(co<=co_cutpoints[1],1,2))
    return spatial*10+np.where(partners==0,0,1+breadth*3+level)


def pack(d):
    values=[];keys=[];dates=[]
    for key,h in d.groupby(['individual','year','plot'],sort=True):
        h=h.sort_values('behavioral_date')
        if len(h)<10:continue
        start=pd.Timestamp(h.behavioral_date.iloc[0]);end=pd.Timestamp(h.behavioral_date.iloc[-1]);grid=pd.date_range(start,end,freq='D');x=np.full(len(grid),-1,int)
        index=(pd.to_datetime(h.behavioral_date)-start).dt.days.to_numpy();x[index]=h.category.to_numpy();values.append(x);keys.append(key);dates.append(grid)
    lengths=np.array([len(v) for v in values]);x=np.full((len(values),lengths.max()),-1,int)
    for i,v in enumerate(values):x[i,:len(v)]=v
    return x,lengths,keys,dates


def fb(x,lengths,e,a,pi):
    mask=x>=0;lp=np.zeros((*x.shape,len(pi)));lp[mask]=np.log(e[:,x[mask]].T)
    return fb_log(lp,lengths,a,pi,mask)


def fit(x,lengths,k,seed,maxiter=300):
    rng=np.random.default_rng(seed);e=rng.dirichlet(np.full(20,.8),size=k);a=np.full((k,k),.15/max(1,k-1));np.fill_diagonal(a,.85 if k>1 else 1);pi=np.full(k,1/k);trace=[];mask=x>=0;onehot=np.eye(20)[x[mask]]
    for iteration in range(maxiter):
        ll,gamma,xi,obs=fb(x,lengths,e,np.broadcast_to(a,(len(x),k,k)),pi);trace.append(float(ll.sum()))
        if iteration>2 and abs(trace[-1]-trace[-2])<1e-6*(1+abs(trace[-2])):break
        e=gamma[obs].T@onehot+1e-3;e/=e.sum(axis=1,keepdims=True)
        pi=gamma[:,0].sum(axis=0)+1e-6;pi/=pi.sum();a=xi.sum(axis=(0,1))+1e-5;a/=a.sum(axis=1,keepdims=True)
    ll,gamma,xi,obs=fb(x,lengths,e,np.broadcast_to(a,(len(x),k,k)),pi)
    return dict(emission=e,a=a,pi=pi,ll=ll,gamma=gamma,xi=xi,mask=obs,trace=trace,converged=iteration<maxiter-1)


def run_hmm(out,co_cutpoints=(1/3,2/3),minimum_bins=5,ks=(1,2,3,4)):
    d=pd.read_csv(out/'daily_profiles.csv');d=d[d.n_bins>=minimum_bins].copy();d['category']=encode(d,co_cutpoints);dest=out/'hmm';dest.mkdir(exist_ok=True)
    rows=[];gates=[];posteriors=[];tendencies=[];tendency_checks=[];context=[]
    for period,q in d.groupby('period'):
        print('categorical HMM',period,flush=True)
        x,lengths,keys,dates=pack(q);train_lengths=np.maximum(2,(lengths*.8).astype(int));train=x.copy()
        for i,n in enumerate(train_lengths):train[i,n:]=-1
        nobs=int((train>=0).sum());test_obs=int((x>=0).sum()-nobs);candidates=[]
        counts=np.bincount(train[train>=0],minlength=20)+1e-3;iid=counts/counts.sum()
        testmask=(x>=0)&(train<0);iid_test_ll=float(np.log(iid[x[testmask]]).sum())
        for k in ks:
            fits=[fit(train,train_lengths,k,s) for s in [42,43,44]];best=max(fits,key=lambda f:f['ll'].sum())
            ll,gamma,xi,mask=fb(x,lengths,best['emission'],np.broadcast_to(best['a'],(len(x),k,k)),best['pi']);testll=float((ll-best['ll']).sum());occ=(best['gamma']*best['mask'][:,:,None]).sum(axis=(0,1));occ/=occ.sum()
            agreement=[]
            for alternate in fits:
                cost=np.array([[jensenshannon(a,b,base=2) for b in alternate['emission']] for a in best['emission']]);ii,jj=linear_sum_assignment(cost);mapping=np.zeros(k,int);mapping[jj]=ii
                agreement.append(float((mapping[alternate['gamma'].argmax(2)][best['mask']]==best['gamma'].argmax(2)[best['mask']]).mean()))
            separation=[jensenshannon(best['emission'][i],best['emission'][j],base=2) for i in range(k) for j in range(i+1,k)]
            parameters=k*19+k*(k-1)+k-1
            row=dict(period=period,k=k,train_observed_days=nobs,test_observed_days=test_obs,train_ll=float(best['ll'].sum()),test_ll_per_observed_day=testll/test_obs,hmm_gain_over_iid_baseline=(testll-iid_test_ll)/test_obs,bic=-2*best['ll'].sum()+parameters*np.log(nobs),converged=best['converged'],monotonic=bool(np.min(np.diff(best['trace']))>=-1e-3),min_state_fraction=float(occ.min()),min_seed_agreement=min(agreement),min_jensen_shannon_distance=float(min(separation)) if separation else None,iterations=len(best['trace']))
            rows.append(row);candidates.append((row,best))
        valid=[(r,f) for r,f in candidates if r['converged'] and r['monotonic'] and r['min_state_fraction']>=.03 and r['min_seed_agreement']>=.8 and (r['k']==1 or r['min_jensen_shannon_distance']>=.25)]
        if not valid:gates.append(dict(period=period,passed=False,reason='No stable supported candidate'));continue
        bestbic=min(r['bic'] for r,f in valid);row,model=min([(r,f) for r,f in valid if r['bic']<=bestbic+10],key=lambda z:z[0]['k']);k=row['k']
        ll,gamma,xi,mask=fb(x,lengths,model['emission'],np.broadcast_to(model['a'],(len(x),k,k)),model['pi'])
        np.savez(dest/f'{period}_model.npz',emission=model['emission'],transition=model['a'],initial=model['pi'],category_labels=np.array(LABELS));write(pd.DataFrame(model['emission'],columns=LABELS).assign(state=np.arange(k)),dest/f'{period}_emissions.csv');write(pd.DataFrame(model['a']),dest/f'{period}_transition.csv')
        changes=[]
        for i,key in enumerate(keys):
            for j,date in enumerate(dates[i]):
                r=dict(individual=key[0],year=key[1],plot=key[2],period=period,date=date.strftime('%Y-%m-%d'),observed=bool(mask[i,j]),state=int(gamma[i,j].argmax()),confidence=float(gamma[i,j].max()));r.update({f'p_state_{s}':float(gamma[i,j,s]) for s in range(k)});posteriors.append(r)
            labels=gamma[i].argmax(1);confidence=gamma[i].max(1);paired=mask[i,:-1]&mask[i,1:]&(confidence[:-1]>=.8)&(confidence[1:]>=.8)
            changes.append(dict(individual=key[0],year=key[1],plot=key[2],period=period,observed_adjacent_confident_pairs=int(paired.sum()),state_changes=int((paired&(labels[:-1]!=labels[1:])).sum())))
        write(pd.DataFrame(changes),dest/f'{period}_within_individual_changes.csv');changing=sum(h['state_changes']>0 for h in changes)
        temporal=k>1 and row['hmm_gain_over_iid_baseline']>0 and changing>=max(10,int(.05*len(keys)))
        gates.append(dict(period=period,passed=bool(np.allclose(gamma.sum(2)[np.arange(x.shape[1])[None,:]<lengths[:,None]],1)),family='joint categorical observed-use emissions',selected_k=k,state_interpretation_supported=temporal,sequences=len(keys),individuals=len({key[0] for key in keys}),sequences_with_supported_changes=changing,**{n:row[n] for n in ['min_seed_agreement','min_state_fraction','min_jensen_shannon_distance','hmm_gain_over_iid_baseline']}))
        # Context occupancy exposes environmental and effort confounding instead
        # of creating Gaussian spikes by demeaning structural zeros.
        for (year,plot),h in q.groupby(['year','plot']):
            records=[p for p in posteriors if p['period']==period and p['year']==year and p['plot']==plot and p['observed']]
            if records:
                for s in range(k):context.append(dict(period=period,year=year,plot=plot,state=s,observed_days=len(records),mean_state_probability=np.mean([p[f'p_state_{s}'] for p in records])))
        if not temporal:continue
        pairmask=model['mask'][:,:-1]&model['mask'][:,1:];counts_by_sequence=(model['xi']*pairmask[:,:,None,None]).sum(axis=1);counts_by_id={}
        for i,key in enumerate(keys):counts_by_id.setdefault(key[0],np.zeros((k,k)));counts_by_id[key[0]]+=counts_by_sequence[i]
        for tau in [10,30,100]:
            ai=np.array([(counts_by_id[key[0]]+tau*model['a'])/(counts_by_id[key[0]].sum(axis=1,keepdims=True)+tau) for key in keys])
            lli,_,_,_=fb(x,lengths,model['emission'],ai,model['pi']);lit,_,_,_=fb(train,train_lengths,model['emission'],ai,model['pi']);gain=float(((lli-lit)-(ll-model['ll'])).sum())/test_obs
            tendency_checks.append(dict(period=period,prior_transitions_per_row=tau,heldout_loglik_gain_per_observed_day=gain,supports_personalized_transitions=gain>0))
            if tau==30:
                for bird,count in counts_by_id.items():
                    posterior=count+tau*model['a'];rng=np.random.default_rng(42)
                    for s in range(k):
                        draws=rng.dirichlet(posterior[s],size=2000)
                        for target in range(k):tendencies.append(dict(individual=bird,period=period,from_state=s,to_state=target,expected_observed_transitions=float(count[s].sum()),posterior_mean=float(posterior[s,target]/posterior[s].sum()),lower=float(np.quantile(draws[:,target],.025)),upper=float(np.quantile(draws[:,target],.975)),adequate_support=count[s].sum()>=20,uncertainty='conditional Dirichlet approximation; excludes emission/parameter uncertainty'))
    write(pd.DataFrame(rows),dest/'candidate_checks.csv');write(pd.DataFrame(posteriors),dest/'state_posteriors.csv.gz');write(pd.DataFrame(tendencies),dest/'individual_transitions.csv');write(pd.DataFrame(tendency_checks),dest/'individual_transition_checks.csv');write(pd.DataFrame(context),dest/'context_occupancy.csv')
    regime_checks=[]
    for g in gates:
        checks=[c for c in tendency_checks if c['period']==g['period']]
        regime_checks.append(dict(period=g['period'],individual_model_fitted=bool(checks),robust_personalization_supported=bool(checks) and all(c['heldout_loglik_gain_per_observed_day']>0 for c in checks),reason='No temporal-state support' if not checks else 'Conditional gains must be positive across all shrinkage strengths; tiny gains remain weak evidence'))
    (out/'hmm_gate.json').write_text(json.dumps(dict(passed=all(g['passed'] for g in gates),regimes=gates),indent=2));(out/'individual_gate.json').write_text(json.dumps(dict(implemented=True,method='expected-count Dirichlet shrinkage approximation; not joint mixed HMM',regime_checks=regime_checks,checks=tendency_checks,interpretation='Only conditional evidence; sufficient observed transition support required; negative gains stop personalization claims'),indent=2))
    if not all(g['passed'] for g in gates):raise RuntimeError('Categorical HMM gate failed')
