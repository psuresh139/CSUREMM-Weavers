"""Recover unfiltered prediction inputs for an already-built graph release."""
from pathlib import Path
import pandas as pd
from dataset.reader import connect,DEFAULT_DATABASE
from rebuild.networks import prepare,memberships
from rebuild.run import csv,ROOT

def export(out=ROOT/'workspace'/'rebuild_v2',database=DEFAULT_DATABASE):
    contexts=pd.read_csv(out/'contexts.csv')
    for c in contexts.itertuples():
        base=out/'networks'/str(c.year)/c.plot/c.period
        if all((base/m/'all_memberships.csv.gz').exists() for m in ['fixed5','gmm']):continue
        with connect(database) as db:
            raw=pd.read_sql_query('SELECT bird_id,location_id,timestamp,behavioral_date,colony FROM canonical_detections WHERE timestamp>=? AND timestamp<? AND plot=? AND period=?',db,params=[f'{c.year}-01-01',f'{c.year+1}-01-01',c.plot,c.period])
        d=prepare(raw)
        for method in ['fixed5','gmm']:
            p=base/method/'all_memberships.csv.gz'
            if not p.exists():
                m,_=memberships(d,method);csv(m,p)
        print('prediction inputs',c.year,c.plot,c.period,flush=True)
if __name__=='__main__':export()
