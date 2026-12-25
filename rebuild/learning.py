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
from rebuild.run import csv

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

def link_benchmark(out):
    rows=[];coverage=[];predictions=[]
    for path in sorted((out/'networks').glob('*/*/*/*/all_memberships.csv.gz')):
        method=path.parent.name;period=path.parents[1].name;plot=path.parents[2].name;year=int(path.parents[3].name)
        print(f'learning {year} {plot} {period} {method}',flush=True)
        m=pd.read_csv(path,dtype={'bird_id':str,'event':str,'behavioral_date':str})
        dates=sorted(m.behavioral_date.unique());n=len(dates);i=int(n*.6);j=int(n*.8)
        if i<3 or j<=i or j>=n:continue
        early=m[m.behavioral_date.isin(dates[:i])];middle=m[m.behavioral_date.isin(dates[i:j])];late=m[m.behavioral_date.isin(dates[j:])]
        # Identity universe fixed using the early window only; report newcomer loss.
        nodes=sorted(early.bird_id.unique());history=pd.concat([early,middle]);g0,d0=graph(early,nodes);g1,d1=graph(history,nodes)
        p0,y0=target_pairs(early,middle,nodes);p1,y1=target_pairs(history,late,nodes)
        coverage.append(dict(year=year,plot=plot,period=period,method=method,train_end=dates[i-1],validation_end=dates[j-1],test_start=dates[j],train_nodes=len(nodes),test_observed_birds=late.bird_id.nunique(),test_new_birds=len(set(late.bird_id)-set(nodes)),train_pairs=len(y0),train_positive=int(y0.sum()),test_pairs=len(y1),test_positive=int(y1.sum())))
        if len(y0)<20 or len(y1)<20 or len(np.unique(y0))<2 or len(np.unique(y1))<2:continue
        x0=features(g0,d0,p0);x1=features(g1,d1,p1)
        models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)), 'random_forest':RandomForestClassifier(n_estimators=150,min_samples_leaf=5,max_depth=8,n_jobs=1,random_state=42),'neural_mlp':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),max_iter=300,alpha=.1,random_state=42))}
        scores={'prevalence':np.full(len(y1),y0.mean()),'previous_sri':x1[:,0],'common_neighbors':x1[:,1],'adamic_adar':x1[:,3]}
        for name,model in models.items():model.fit(x0,y0);scores[name]=model.predict_proba(x1)[:,1]
        for seed in SEEDS:
            pred,model,scaler=gcn_scores(g0,g1,d0,d1,nodes,p0,p1,y0,seed)
            scores[f'gcn_seed_{seed}']=pred
            checkpoint=out/'learning'/'checkpoints'/f'{year}_{plot}_{period}_{method}_{seed}.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(state_dict=model.state_dict(),nodes=nodes,scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),train_end=dates[i-1],supervised_target_end=dates[j-1],seed=seed),checkpoint)
        for name,pred in scores.items():
            row=dict(year=year,plot=plot,period=period,method=method,model=name,pairs=len(y1),positives=int(y1.sum()),prevalence=float(y1.mean()),average_precision=average_precision_score(y1,pred),roc_auc=roc_auc_score(y1,pred))
            if name not in ['previous_sri','common_neighbors','adamic_adar']:row['brier']=brier_score_loss(y1,pred)
            k=max(1,int(y1.sum()));top=np.argsort(-pred,kind='stable')[:k];row['precision_at_positive_count']=float(y1[top].mean());rows.append(row)
            predictions.append(pd.DataFrame(dict(year=year,plot=plot,period=period,method=method,model=name,bird_a=[p[0] for p in p1],bird_b=[p[1] for p in p1],label=y1,score=pred)))
        csv(pd.DataFrame(rows),out/'learning'/'link_scores.csv')
    csv(pd.DataFrame(coverage),out/'learning'/'split_coverage.csv')
    if predictions:csv(pd.concat(predictions,ignore_index=True),out/'learning'/'link_predictions.csv.gz')
    if rows:
        r=pd.DataFrame(rows);csv(r.groupby(['method','model']).agg(contexts=('average_precision','size'),mean_ap=('average_precision','mean'),median_ap=('average_precision','median'),mean_auc=('roc_auc','mean'),mean_prevalence=('prevalence','mean')).reset_index(),out/'learning'/'link_model_summary.csv')

def roles(out):
    d=pd.read_csv(out/'bird_metrics.csv');keys=['bird_id','plot','period','method'];features_cols=['degree','strength','betweenness','clustering','participation','events','days']
    nextyear=d[keys+['year','degree']].rename(columns={'degree':'next_degree'});nextyear.year-=1
    z=d.merge(nextyear,on=keys+['year']);csv(z,out/'learning'/'annual_transitions.csv')
    result=[];preds=[]
    for method,q in z.groupby('method'):
        last=q.year.max()
        train=q[q.year<last-1];val=q[q.year==last-1];test=q[q.year==last]
        if len(train)<20 or len(test)<5:continue
        # Degree scale differs between networks. Predict normalized degree with
        # exposure features, and show persistence on the same scale.
        # Here raw degree is deliberately retained as an easily audited target.
        models={'train_mean':DummyRegressor(), 'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)), 'random_forest':RandomForestRegressor(n_estimators=200,min_samples_leaf=5,max_depth=6,random_state=42,n_jobs=1),'neural_mlp':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),alpha=1,max_iter=1000,random_state=42))}
        fit=pd.concat([train,val]);x=fit[features_cols].fillna(0);xt=test[features_cols].fillna(0);y=fit.next_degree;yt=test.next_degree
        scores={'persistence':test.degree.to_numpy()}
        for name,model in models.items():model.fit(x,y);scores[name]=model.predict(xt)
        for name,pred in scores.items():
            result.append(dict(method=method,model=name,train_rows=len(fit),test_rows=len(test),train_target_year_max=fit.year.max()+1,test_target_year=last+1,mae=mean_absolute_error(yt,pred),r2=r2_score(yt,pred)))
            p=test[keys+['year','next_degree']].copy();p['model']=name;p['prediction']=pred;preds.append(p)
    csv(pd.DataFrame(result),out/'learning'/'role_scores.csv')
    if preds:csv(pd.concat(preds),out/'learning'/'role_predictions.csv')

def run_learning(out):
    out=Path(out);(out/'learning').mkdir(exist_ok=True)
    expected=2*len(pd.read_csv(out/'contexts.csv'))
    actual=len(list((out/'networks').glob('*/*/*/*/all_memberships.csv.gz')))
    if actual!=expected:raise RuntimeError(f'Unfiltered prediction inputs incomplete: {actual}/{expected}; export memberships before learning.')
    link_benchmark(out);roles(out)
    (out/'learning'/'protocol.json').write_text(json.dumps(dict(task='predict any same-nest association in held-out late-season observed window',split='whole behavioral days 60/20/20; early-history features predict middle labels; trained models evaluated with early+middle history against final20%',candidates='all unordered pairs of early-observed birds with both endpoints detected in target window',new_birds='excluded from model universe and explicitly counted',graph_neural='two graph-convolution layers, symmetric pair decoder, 100 epochs, 3 fixed seeds',annual_task='next-year degree; last observed transition for test, earlier transitions for training',limitations=['detection-conditional negatives, not verified lack of contact','all methods share candidates; future labels never used in graph features','sensor effort and spatial habitat can confound associations','fixed hyperparameters, no test-based tuning','rings retained as identities; UID continuity requires separate sensitivity study']),indent=2))
