"""Whole-network no-role controls, not merely independent feature matrices."""
import json
import numpy as np
import pandas as pd
from roles.context import weekly_features,fit_roles


def no_role_network(seed=42, location_preference=False, heterogeneous_detection=False):
    rng=np.random.default_rng(seed);rows=[];birds=[f'sim:{i}' for i in range(30)]
    # Independent choices, no recruitment, subgroup, anchor or social-role term.
    # Location preference/detection are nuisances intentionally allowed to persist.
    preference=rng.dirichlet(np.ones(4)*.6,size=len(birds))
    detection=rng.uniform(.45,.95,len(birds)) if heterogeneous_detection else np.repeat(.8,len(birds))
    origin=pd.Timestamp('2032-04-04 08:00')
    for week in range(12):
        for day in range(5):
            for minute in range(0,60,5):
                t=origin+pd.Timedelta(weeks=week,days=day,minutes=minute)
                for i,bird in enumerate(birds):
                    if rng.random()>detection[i]:continue
                    loc=str(rng.choice(4,p=preference[i])) if location_preference else str(rng.integers(4))
                    rows.append(dict(individual=bird,location_id=loc,colony='SIM',
                        behavioral_date=t.strftime('%Y-%m-%d'),bin=t,event=f'{t}|{loc}',
                        start=t,end=t+pd.Timedelta(minutes=5),covered=True))
    return pd.DataFrame(rows)


def calibrate_roles(out,job=None,features=None):
    out.mkdir(parents=True,exist_ok=True);checks=[]
    scenarios=[('independent',False,False),('location_and_detection',True,True)]
    for name,location,detection in scenarios:
        if job is not None: job.check('whole-network role control '+name)
        m=no_role_network(1742,location,detection);profiles=weekly_features(m)
        profiles['year']=2032;profiles['plot']='SIM';profiles['period']='daytime'
        base=out/name;base.mkdir(exist_ok=True);profiles.to_csv(base/'weekly_features.csv',index=False)
        fit_roles(profiles,base,job,features)
        gate=json.loads((base/'role_gate.json').read_text())
        checks.append(dict(scenario=name,spurious_role_support=gate['status']=='supported_exploratory_profiles',
            selected_k=gate.get('selected_k'),feature_null_tail=gate.get('feature_null_tail'),
            temporal_alignment=gate.get('temporal_loading_alignment')))
    passed=not any(c['spurious_role_support'] for c in checks)
    result=dict(status='minimal_controls_passed' if passed else 'scientific_stop',
        checks=checks,interpretation='Two fixed no-role controls are a falsification screen, not full frequentist type-I calibration; failure withholds role labels.')
    (out/'calibration_gate.json').write_text(json.dumps(result,indent=2))
    return result
