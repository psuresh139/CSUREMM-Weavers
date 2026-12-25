"""UID-resolved observed gatherings with conservative logger coverage."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from rebuild.networks import prepare




def active_intervals(effort):
    intervals = {}
    invalid = []
    for r in effort.itertuples():
        for start, end in [(r.am_start, r.am_stop_final), (r.pm_start_final_adj, r.pm_stop)]:
            a, b = pd.to_datetime(start, errors='coerce'), pd.to_datetime(end, errors='coerce')
            if pd.notna(a) and pd.notna(b) and a < b and b-a <= pd.Timedelta(hours=12):
                intervals.setdefault((r.location_id, r.date), set()).add((a, b))
            else:
                invalid.append(dict(location_id=r.location_id, date=r.date, start=start, end=end))
    return intervals, pd.DataFrame(invalid)


def cover_bins(d, intervals):
    covered = pd.Series(False, index=d.index)
    for (loc, date), indices in d.groupby(['location_id', 'date']).groups.items():
        t = d.loc[indices, 'bin']
        for a, b in intervals.get((loc, date), []):
            covered.loc[indices] |= (t >= a) & (t+pd.Timedelta(minutes=5) <= b)
    return covered


def resolve(raw, birds, intervals):
    d = prepare(raw)
    identity = birds.set_index('bird_id').apply(lambda r: 'uid:'+str(r.canonical_uid)
        if pd.notna(r.canonical_uid) else 'ring:'+r.name, axis=1)
    d['individual'] = d.bird_id.map(identity)
    if d.individual.isna().any():
        raise ValueError('Unmapped bird identity')
    actor_keys = ['individual', 'behavioral_date']
    counts = d.groupby(actor_keys).bird_id.nunique()
    collisions = counts[counts > 1].rename('ring_count').reset_index()
    if len(collisions):
        excluded = d.merge(collisions[actor_keys], on=actor_keys, how='inner')
        marked = d.merge(collisions[actor_keys].assign(collision=True), on=actor_keys, how='left')
        d = marked[marked.collision.isna()].drop(columns='collision').copy()
    else:
        excluded = d.iloc[:0].copy()
    d['date'] = d.bin.dt.strftime('%Y-%m-%d')
    d['covered'] = cover_bins(d, intervals)
    d = d.drop_duplicates(['individual', 'location_id', 'bin']).copy()
    return d, excluded, collisions


def fixed_members(d):
    m = d[['individual', 'bird_id', 'location_id', 'colony', 'behavioral_date', 'bin', 'covered']].copy()
    m['event'] = m.behavioral_date.astype(str)+'|'+m.location_id.astype(str)+'|'+m.bin.astype(str)
    m['start'] = m.bin
    m['end'] = m.bin+pd.Timedelta(minutes=5)
    return m


def event_table(m):
    return m.groupby('event', sort=False).agg(location_id=('location_id','first'),
        colony=('colony','first'), behavioral_date=('behavioral_date','first'),
        start=('start','min'), end=('end','max'), covered=('covered','all'),
        size=('individual','nunique')).reset_index()


def episodes(m):
    """Collapse adjacent identical sets at one location, without bridging gaps."""
    table = event_table(m)
    groups = m.groupby('event').individual.apply(lambda s: tuple(sorted(set(s))))
    table['members'] = table.event.map(groups)
    rows = []
    for _, h in table.groupby(['behavioral_date','location_id']):
        previous = None
        for r in h.sort_values('start').itertuples():
            if previous is not None and r.start == previous['end'] and r.members == previous['members']:
                previous['end'] = r.end
                previous['events'].append(r.event)
                previous['covered'] &= bool(r.covered)
            else:
                previous = dict(episode=r.event, events=[r.event], start=r.start,end=r.end,
                    members=r.members,covered=bool(r.covered),colony=r.colony,
                    location_id=r.location_id,behavioral_date=r.behavioral_date)
                rows.append(previous)
    return rows
