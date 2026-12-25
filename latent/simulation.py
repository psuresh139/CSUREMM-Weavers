"""Reproducible synthetic inputs for stage-gate checks, never study data."""
from pathlib import Path
import numpy as np
import pandas as pd

def hmm_fixture(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(1);rows=[]
    for bird in range(20):
        for year in [2030,2031]:
            state=rng.integers(2)
            for day in range(50):
                if rng.random()<.08:state=1-state
                if rng.random()<.12:continue
                x=(-.6 if state==0 else .6)+rng.normal(0,.2,3)
                rows.append(dict(individual='sim:'+str(bird),year=year,plot='SIM',period='daytime',behavioral_date=(pd.Timestamp(f'{year}-04-01')+pd.Timedelta(days=day)).strftime('%Y-%m-%d'),n_bins=int(rng.integers(20,60)),known_active_fraction=rng.uniform(.8,1),nest_entropy=np.exp(x[0]),n_partners=np.exp(x[1]),social_fraction=1/(1+np.exp(-x[2])),true_state=state))
    pd.DataFrame(rows).to_csv(out/'daily_profiles.csv',index=False)
    return out

def hierarchical_fixture(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(7);rows=[]
    for bird in range(20):
        effect=rng.normal(0,.4,3)
        for year in [2030,2031]:
            for week in range(6):
                v=effect+rng.normal(0,.15,3)
                rows.append(dict(individual='sim:'+str(bird),year=year,plot='SIM',period='daytime',home_colony='SIM'+str(bird%3),week=(pd.Timestamp(f'{year}-04-01')+pd.Timedelta(weeks=week)).strftime('%Y-%m-%d'),n_bins=int(rng.integers(20,100)),n_days=int(rng.integers(3,7)),known_active_fraction=rng.uniform(.8,1),nest_entropy=np.exp(v[0]),n_partners=np.exp(v[1]),social_fraction=1/(1+np.exp(-v[2])),eligible=True))
    pd.DataFrame(rows).to_csv(out/'weekly_profiles.csv',index=False)
    return out


def categorical_fixture(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(9);rows=[]
    for bird in range(20):
        for year in [2030,2031]:
            state=rng.integers(2)
            for day in range(50):
                if rng.random()<.08:state=1-state
                if rng.random()<.12:continue
                if state==0:
                    spatial=rng.random()<.1;partners=0 if rng.random()<.15 else 1;social=0. if partners==0 else float(rng.beta(2,8))
                else:
                    spatial=rng.random()<.8;partners=int(rng.choice([3,5]));social=float(rng.beta(8,2))
                rows.append(dict(individual='sim:'+str(bird),year=year,plot='SIM',period='daytime',behavioral_date=(pd.Timestamp(f'{year}-04-01')+pd.Timedelta(days=day)).strftime('%Y-%m-%d'),n_bins=int(rng.integers(20,60)),known_active_fraction=rng.uniform(.8,1),nest_entropy=float(rng.uniform(.2,1)) if spatial else 0.,n_partners=partners,social_fraction=social,true_state=state))
    pd.DataFrame(rows).to_csv(out/'daily_profiles.csv',index=False);return out
