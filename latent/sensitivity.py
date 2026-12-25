"""Observation-category and candidate-boundary sensitivity checks."""
from pathlib import Path
import json,shutil
import pandas as pd
from latent.categorical import run_hmm
from latent.profiles import write

def sensitivity(out):
    variants=[('cuts_25_75',(.25,.75),5,(1,2,3,4)),('cuts_40_60',(.4,.6),5,(1,2,3,4)),('boundary_k5',(1/3,2/3),5,(1,2,3,4,5))];rows=[]
    for name,cuts,bins,ks in variants:
        dest=out/'sensitivity'/name;dest.mkdir(parents=True,exist_ok=True);shutil.copy2(out/'daily_profiles.csv',dest/'daily_profiles.csv')
        print('sensitivity',name,flush=True);run_hmm(dest,co_cutpoints=cuts,minimum_bins=bins,ks=ks)
        gate=json.loads((dest/'hmm_gate.json').read_text())
        for g in gate['regimes']:rows.append(dict(variant=name,period=g['period'],selected_k=g['selected_k'],temporal_supported=g['state_interpretation_supported'],seed_agreement=g['min_seed_agreement'],iid_gain=g['hmm_gain_over_iid_baseline']))
    write(pd.DataFrame(rows),out/'hmm_sensitivity.csv')
