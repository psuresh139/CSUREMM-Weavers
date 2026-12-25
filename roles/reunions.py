"""Evidence chains for observed separation and subsequent regrouping.

These are location-conditional observations, never full-flock fission or leadership.
"""
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
from roles.events import episodes


def find_reunions(m, lookback=60, collapse=True, check=None):
    evidence = []
    opportunities = []
    diagnostics = []
    for (col,day), h in m.groupby(['colony','behavioral_date']):
        if check is not None:check(f'reunion {col} {day} lookback={lookback}')
        h = h.copy()
        loccounts = h.groupby(['individual','bin']).location_id.nunique()
        ambiguous = set(loccounts[loccounts>1].index)
        # Excluding simultaneous multi-location observations prevents a bird's
        # transit/read repetition from manufacturing separation evidence.
        h = h[[ (r.individual,r.bin) not in ambiguous for r in h.itertuples() ]]
        available = {}
        shared_history = defaultdict(list)
        separated = defaultdict(list)
        by_time = {}
        for t,z in h.groupby('bin',sort=True):
            valid = z[z.covered]
            available[t] = set(valid.individual)
            places = valid.groupby('location_id').individual.apply(set).to_dict()
            by_time[t] = places
            for loc,members in places.items():
                for pair in combinations(sorted(members),2):
                    shared_history[pair].append((t,loc))
            # Two birds positively observed at distinct covered locations in the
            # same bin. Both may still belong to a larger unobserved group.
            for (la,a),(lb,b) in combinations(places.items(),2):
                for x in a:
                    for y in b:
                        if x != y:
                            pair=tuple(sorted((x,y)))
                            location_a,location_b=(la,lb) if pair[0]==x else (lb,la)
                            separated[pair].append((t,location_a,location_b))
        eps = episodes(h)
        if not collapse:
            eps = [dict(episode=event,events=[event],start=z.start.min(),end=z.end.max(),
                        members=tuple(sorted(z.individual.unique())),covered=bool(z.covered.all()),
                        location_id=z.location_id.iloc[0],colony=col,behavioral_date=day)
                   for event,z in h.groupby('event')]
        daily_birds = set(h.individual)
        episode_count = 0
        for e in eps:
            if len(e['members']) < 3 or not e['covered']:
                continue
            t = e['start']; lower = t-pd.Timedelta(minutes=lookback)
            proofs = []
            for pair in combinations(e['members'],2):
                seps = [(s,la,lb) for s,la,lb in separated.get(pair,[]) if lower<=s<t]
                for s,la,lb in reversed(seps):
                    earlier = [(a,l) for a,l in shared_history.get(pair,[]) if lower<=a<s]
                    if earlier:
                        a,l = earlier[-1]
                        proofs.append((pair,a,l,s,la,lb))
                        break
            if not proofs:
                continue
            episode_count += 1
            for pair,a,l,s,la,lb in proofs:
                evidence.append(dict(colony=col,behavioral_date=day,episode=e['episode'],
                    reunion_time=t,reunion_location=e['location_id'],bird_a=pair[0],bird_b=pair[1],
                    prior_shared_time=a,prior_shared_location=l,separation_time=s,
                    separation_location_a=la,separation_location_b=lb,group_size=len(e['members'])))
            # Focal-independent opportunities require >=3 OTHER members. Remove
            # the focal from the group AND from separation proofs.
            riskset = available.get(t,set())
            for focal in sorted(riskset):
                others = set(e['members'])-{focal}
                independent = [p for p in proofs if focal not in p[0]]
                if len(others)<3 or not independent:
                    continue
                opportunities.append(dict(colony=col,behavioral_date=day,episode=e['episode'],
                    reunion_time=t,reunion_location=e['location_id'],individual=focal,
                    participated=focal in e['members'],other_members=len(others),
                    riskset_size=len(riskset),daily_observed_birds=len(daily_birds),
                    riskset_coverage=len(riskset)/len(daily_birds) if daily_birds else 0))
        diagnostics.append(dict(colony=col,behavioral_date=day,observed_birds=len(daily_birds),
            ambiguous_individual_bins=len(ambiguous),reunion_episodes=episode_count,
            covered_bins=len(available),positive_available_bird_bins=sum(map(len,available.values()))))
    evidence = pd.DataFrame(evidence,columns=['colony','behavioral_date','episode','reunion_time',
        'reunion_location','bird_a','bird_b','prior_shared_time','prior_shared_location',
        'separation_time','separation_location_a','separation_location_b','group_size'])
    opportunities = pd.DataFrame(opportunities,columns=['colony','behavioral_date','episode',
        'reunion_time','reunion_location','individual','participated','other_members',
        'riskset_size','daily_observed_birds','riskset_coverage'])
    if len(opportunities):
        # One opportunity per focal, simultaneous target time and member set may
        # appear at one location only after multi-location exclusions.
        opportunities = opportunities.drop_duplicates(['colony','episode','individual'])
    return evidence, opportunities, pd.DataFrame(diagnostics)


def support(opportunities):
    cols = ['colony','individual','opportunities','days','participations','available_fraction','eligible']
    if opportunities.empty:
        return pd.DataFrame(columns=cols)
    s = opportunities.groupby(['colony','individual']).agg(opportunities=('episode','nunique'),
        days=('behavioral_date','nunique'),participations=('participated','sum'),
        available_fraction=('riskset_coverage','mean')).reset_index()
    # A conservative operational coverage gate explicitly exposes dominant
    # unavailability. It is not a calibrated detection-probability threshold.
    s['eligible'] = (s.opportunities>=20)&(s.days>=5)&(s.available_fraction>=.5)
    return s[cols]
