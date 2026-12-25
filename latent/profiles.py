from pathlib import Path
import json
import numpy as np
import pandas as pd

from rebuild.networks import prepare



def write(df,p):
    p.parent.mkdir(parents=True,exist_ok=True);df.to_csv(p,index=False)

def build(out,detections,bird_table,effort):
    """Summarize data frames by individual and day, then by calendar week."""
    out.mkdir(parents=True,exist_ok=True)
    contexts=detections[['year','plot','period']].drop_duplicates()
    birds=bird_table.set_index('bird_id')
    if not birds.index.is_unique:raise ValueError('Duplicate tag')
    identity={b:('uid:'+str(r.canonical_uid) if pd.notna(r.canonical_uid) else 'ring:'+b) for b,r in birds.iterrows()}
    intervals={};issues=[]
    for r in effort.itertuples():
        for start,end in [(r.am_start,r.am_stop_final),(r.pm_start_final_adj,r.pm_stop)]:
            a=pd.to_datetime(start,errors='coerce');b=pd.to_datetime(end,errors='coerce')
            if pd.notna(a) and pd.notna(b) and a<b and (b-a).total_seconds()<=12*3600:
                intervals.setdefault((r.location_id,r.date),set()).add((a,b))
            else:issues.append(dict(location_id=r.location_id,date=r.date,start=start,end=end))
    write(pd.DataFrame(issues),out/'effort_interval_issues.csv')
    rows=[];counts=[]
    for c in contexts.itertuples():
        print('profiles',c.year,c.plot,c.period,flush=True)
        d=detections[(detections.year==c.year)&(detections['plot']==c.plot)&(detections.period==c.period)].copy()
        d=prepare(d);d=d.drop_duplicates(['bird_id','location_id','bin'])
        d['date']=d.bin.dt.strftime('%Y-%m-%d');d['known_active']=False
        for (loc,day),idx in d.groupby(['location_id','date']).groups.items():
            mask=np.zeros(len(idx),bool);times=d.loc[idx,'bin']
            # Require the whole five-minute bin to lie in a documented interval.
            for a,b in intervals.get((loc,day),[]):mask|=((times>=a)&(times+pd.Timedelta(minutes=5)<=b)).to_numpy()
            d.loc[idx,'known_active']=mask
        d['partners']=[set() for _ in range(len(d))]
        d['ring_partners']=[set() for _ in range(len(d))]
        for _,idx in d.groupby(['location_id','bin']).groups.items():
            present=set(d.loc[idx,'bird_id']);individuals={identity[b] for b in present}
            for j in idx:
                d.at[j,'partners']=individuals-{identity[d.at[j,'bird_id']]}
                d.at[j,'ring_partners']=present-{d.at[j,'bird_id']}
        counts.append(dict(year=c.year,plot=c.plot,period=c.period,occupied_bird_nest_bins=len(d),known_active_fraction=float(d.known_active.mean())))
        for (bird,day),h in d.groupby(['bird_id','behavioral_date']):
            meta=birds.loc[bird];uid=meta.canonical_uid
            individual='uid:'+str(uid) if pd.notna(uid) else 'ring:'+bird
            n=h.location_id.value_counts();p=n/n.sum();entropy=float(-(p*np.log(p)).sum())
            partners=set().union(*h.partners);social=sum(bool(s) for s in h.partners)
            countscol=h.colony.value_counts();home=countscol.index[0]
            rows.append(dict(bird_id=bird,individual=individual,identity_verified=pd.notna(uid),sex=meta.sex,year=c.year,plot=c.plot,period=c.period,behavioral_date=day,n_bins=len(h),n_nests=len(n),nest_entropy=entropy,n_partners=len(partners),social_bins=social,social_fraction=social/len(h),known_active_bins=int(h.known_active.sum()),known_active_fraction=float(h.known_active.mean()),home_colony=home,partners='|'.join(sorted(partners)),ring_partners='|'.join(sorted(set().union(*h.ring_partners)))))
    daily=pd.DataFrame(rows)
    # Multiple ring IDs for one individual on one date/context must be resolved
    # explicitly; never create duplicate random-effect observations silently.
    duplicate=daily.duplicated(['individual','year','plot','period','behavioral_date'],keep=False)
    write(daily[duplicate],out/'identity_collisions.csv');daily=daily[~duplicate].copy()
    daily['ring_partner_count']=daily.ring_partners.map(lambda s:len(s.split('|')) if s else 0)
    sensitive=daily[daily.ring_partner_count!=daily.n_partners]
    write(sensitive[['individual','year','plot','period','behavioral_date','ring_partner_count','n_partners','ring_partners']],out/'partner_identity_sensitivity.csv')
    daily['day']=pd.to_datetime(daily.behavioral_date);daily['week']=daily.day.dt.to_period('W-SUN').dt.start_time.dt.strftime('%Y-%m-%d')
    weekly=[]
    for keys,h in daily.groupby(['individual','year','plot','period','week']):
        individual,year,plot,period,week=keys
        # Weekly means give days equal weight instead of privileging heavily
        # recorded days; observation support remains explicit covariates.
        weekly.append(dict(individual=individual,year=year,plot=plot,period=period,week=week,sex=h.sex.dropna().iloc[0] if h.sex.notna().any() else None,n_days=len(h),n_bins=int(h.n_bins.sum()),known_active_fraction=h.known_active_bins.sum()/h.n_bins.sum(),nest_entropy=h.nest_entropy.mean(),n_partners=h.n_partners.mean(),social_fraction=h.social_fraction.mean(),home_colony=h.home_colony.mode().iloc[0],identity_verified=bool(h.identity_verified.all())))
    weekly=pd.DataFrame(weekly);weekly['eligible']=(weekly.n_days>=3)&(weekly.n_bins>=20)
    write(daily.drop(columns=['day']),out/'daily_profiles.csv');write(weekly,out/'weekly_profiles.csv');write(pd.DataFrame(counts),out/'effort_coverage.csv')
    checks={'nonempty':len(daily)>0,'unique_individual_day':not daily.duplicated(['individual','year','plot','period','behavioral_date']).any(),'bounded_social_fraction':daily.social_fraction.between(0,1).all(),'known_effort_not_exceed_bins':(daily.known_active_bins<=daily.n_bins).all(),'nonnegative_entropy':(daily.nest_entropy>=-1e-10).all(),'eligible_weeks':int(weekly.eligible.sum())>=100}
    report=dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},daily_profiles=len(daily),weekly_profiles=len(weekly),eligible_weeks=int(weekly.eligible.sum()),individuals=daily.individual.nunique(),identity_collision_rows=int(duplicate.sum()),partner_identity_sensitive_days=len(sensitive),partner_definition='verified UID when available, unresolved ring ID otherwise; duplicate partner tags reconciled',known_effort_fraction=float(daily.known_active_bins.sum()/daily.n_bins.sum()),interpretation='Conditional on detected nest use; unknown uptime never becomes absence. Effort coverage is conservative, not a complete detection model.')
    (out/'profile_gate.json').write_text(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('Profile integrity gate failed')
