"""Conditional location-choice generator: no social attraction or role term.

Observed test attendance and positively observed active locations are conditioned
on, never inferred. This pilot asks what location preferences alone reproduce.
"""
from itertools import combinations
from collections import defaultdict
import json
import numpy as np
import pandas as pd
import networkx as nx


def statistics(m):
    events=m.groupby(['bin','location_id']).individual.apply(set)
    days=m.groupby('individual').behavioral_date.apply(set).to_dict();pairs=defaultdict(set)
    social=0;sizes=[]
    for (t,loc),group in events.items():
        sizes.append(len(group))
        if len(group)>1:social+=len(group)
        for pair in combinations(sorted(group),2):pairs[pair].add(t.strftime('%Y-%m-%d'))
    g=nx.Graph();g.add_nodes_from(days)
    for (a,b),dates in pairs.items():g.add_edge(a,b,weight=len(dates)/len(days[a]|days[b]))
    return dict(codetected_fraction=social/len(m),mean_gathering_size=float(np.mean(sizes)),
        maximum_gathering_size=max(sizes),observed_dyads=len(pairs),
        dyads_on_two_or_more_days=sum(len(v)>=2 for v in pairs.values()),
        mean_weighted_clustering=nx.average_clustering(g,weight='weight'),
        mean_degree=float(np.mean([v for _,v in g.degree()])))

def location_probabilities(train,birds,locations,shrinkage=20.):
    counts=train.groupby(['individual','location_id']).size().unstack(fill_value=0)
    counts=counts.reindex(index=birds,columns=locations,fill_value=0).fillna(0).to_numpy(float)
    population=train.location_id.value_counts().reindex(locations,fill_value=0).to_numpy(float)+1.
    population/=population.sum()
    p=counts+shrinkage*population[None,:];p/=p.sum(axis=1,keepdims=True)
    return p
