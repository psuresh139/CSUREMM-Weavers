"""Chronological, shared-candidate benchmarks; no random edge holdout."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import average_precision_score,roc_auc_score,mean_absolute_error,r2_score,brier_score_loss
import torch
from torch import nn


SEEDS=[42,43,44]

def graph(m,nodes):
    g=nx.Graph();g.add_nodes_from(nodes)
    days=m.groupby('bird_id').behavioral_date.nunique().to_dict();shared={}
    for event,h in m.groupby('event',sort=False):
        for a,b in combinations(sorted(set(h.bird_id)&set(nodes)),2):shared.setdefault((a,b),set()).add(h.behavioral_date.iloc[0])
    daysets={b:set(h.behavioral_date) for b,h in m.groupby('bird_id')}
    for (a,b),s in shared.items():g.add_edge(a,b,weight=len(s)/len(daysets[a]|daysets[b]))
    return g,days

def target_pairs(history,future,nodes):
    # Detection-conditional target: each endpoint must actually be detected in
    # the target window. Detector absences are not labeled as social negatives.
    active=set(history.bird_id)&set(future.bird_id)&set(nodes)
    pairs=list(combinations(sorted(active),2));positive=set()
    for ev,h in future.groupby('event',sort=False):positive.update(combinations(sorted(set(h.bird_id)&active),2))
    return pairs,np.array([p in positive for p in pairs],dtype=int)

def features(g,days,pairs):
    neigh={n:set(g[n]) for n in g};degree=dict(g.degree());strength=dict(g.degree(weight='weight'));clustering=nx.clustering(g,weight='weight')
    x=[]
    for a,b in pairs:
        common=neigh[a]&neigh[b];union=neigh[a]|neigh[b]
        x.append([g[a][b]['weight'] if g.has_edge(a,b) else 0,len(common),len(common)/len(union) if union else 0,
                  sum(1/np.log(degree[c]) for c in common if degree[c]>1),degree[a]*degree[b],min(degree[a],degree[b]),max(degree[a],degree[b]),min(strength[a],strength[b]),max(strength[a],strength[b]),min(days.get(a,0),days.get(b,0)),max(days.get(a,0),days.get(b,0)),clustering[a]+clustering[b]])
    return np.array(x,float)

def node_features(g,days,nodes):
    c=nx.clustering(g,weight='weight')
    return np.array([[g.degree(n),g.degree(n,weight='weight'),days.get(n,0),c[n],1.] for n in nodes],np.float32)

def adjacency(g,nodes):
    a=nx.to_numpy_array(g,nodelist=nodes,weight='weight',dtype=np.float32)+np.eye(len(nodes),dtype=np.float32)
    inv=1/np.sqrt(a.sum(1));return torch.tensor(inv[:,None]*a*inv[None,:])

class GCN(nn.Module):
    def __init__(self,dim=5):
        super().__init__();self.one=nn.Linear(dim,32);self.two=nn.Linear(32,16);self.pair=nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x,a,pairs):
        h=torch.relu(self.one(a@x));h=self.two(a@h)
        u,v=h[pairs[:,0]],h[pairs[:,1]]
        return self.pair(torch.cat([u*v,torch.abs(u-v)],dim=1)).flatten()

def gcn_scores(g0,g1,days0,days1,nodes,p0,p1,y,seed):
    torch.set_num_threads(1);torch.manual_seed(seed)
    scaler=StandardScaler();x0=torch.tensor(scaler.fit_transform(node_features(g0,days0,nodes)),dtype=torch.float32)
    x1=torch.tensor(scaler.transform(node_features(g1,days1,nodes)),dtype=torch.float32)
    index={n:i for i,n in enumerate(nodes)}
    pairs0=torch.tensor([[index[a],index[b]] for a,b in p0]);pairs1=torch.tensor([[index[a],index[b]] for a,b in p1])
    a0=adjacency(g0,nodes);a1=adjacency(g1,nodes);model=GCN();opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=1e-3)
    label=torch.tensor(y,dtype=torch.float32);lossfn=nn.BCEWithLogitsLoss()
    # Fixed epoch budget selected before inspecting any test label.
    for epoch in range(100):
        model.train();opt.zero_grad();loss=lossfn(model(x0,a0,pairs0),label);loss.backward();opt.step()
    model.eval()
    with torch.no_grad():scores=torch.sigmoid(model(x1,a1,pairs1)).numpy()
    return scores,model,scaler
