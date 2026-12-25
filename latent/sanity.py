"""Empirical replication checks distinct from sampler convergence."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from latent.profiles import write
from latent.hmm import transform

def check_hierarchy(out):
    d=pd.read_csv(out/'weekly_profiles.csv');d=d[d.eligible].copy().sort_values(['individual','week','period'])
    context=pd.get_dummies(d.year.astype(str)+'_'+d['plot']+'_'+d.period,dtype=float)
    design=np.column_stack([context,np.log1p(d.n_bins),d.n_days,d.known_active_fraction]);raw=transform(d);resid=raw-design@np.linalg.lstsq(design,raw,rcond=None)[0]
    d[['spatial','partners','social']]=resid;# All day/night/plot rows from the same calendar week stay together.
    d['half']=d.groupby('individual').week.transform(lambda s:pd.factorize(s,sort=True)[0]%2)
    support=d.groupby('individual').week.nunique();eligible=support[support>=6].index;d=d[d.individual.isin(eligible)];rows=[]
    for trait in ['spatial','partners','social']:
        means=d.groupby(['individual','half'])[trait].mean().unstack().dropna();rho=spearmanr(means[0],means[1]).statistic
        byyear=d.groupby(['individual','year'])[trait].mean().reset_index();pairs=[]
        for bird,h in byyear.groupby('individual'):
            h=h.sort_values('year')
            if len(h)>1:pairs.append((h[trait].iloc[0],h[trait].iloc[-1]))
        yearrho=spearmanr(*np.array(pairs).T).statistic if len(pairs)>10 else None
        rows.append(dict(trait=trait,individuals=len(means),alternating_week_spearman=float(rho),cross_year_individuals=len(pairs),first_last_year_spearman=float(yearrho) if yearrho is not None else None,replication_positive=bool(rho>0 and yearrho is not None and yearrho>0)))
    write(pd.DataFrame(rows),out/'empirical_repeatability_checks.csv')
    ppc=pd.read_csv(out/'posterior_predictive_checks.csv');ppc['spread_supported']=(ppc.actual_sd>=ppc.sim_sd_low)&(ppc.actual_sd<=ppc.sim_sd_high)
    # Correlation is a descriptive replication check, not a significance test:
    # individuals share environmental/network dependencies.
    gate=dict(checks=rows,predictive_spread=ppc[['trait','spread_supported']].to_dict('records'),stop_claims=['No stable trait claim for dimensions lacking both within-season and cross-year replication','Posterior predictive mean/spread checks do not establish full distribution adequacy','Only supported local importance-prior checks are reported; broader priors and personality/causal claims remain unvalidated'])
    (out/'hierarchical_scientific_gate.json').write_text(json.dumps(gate,indent=2))
