import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
from scipy.stats import spearmanr
def precision(y,x):
 k=y.sum()
 threshold=np.sort(x)[-k]
 higher=x>threshold;ties=x==threshold
 return (y[higher].sum()+(k-higher.sum())*y[ties].mean())/k
def read(name):
 return {p.stem.split('_')[1]:dict(np.load(p)) for p in sorted(Path('runs').glob(name+'_*_42.npz'))}
def recover():
 data=np.load('synthetic_test.npz')
 truth=data['truth'];rows=[];rate=[];baselines=[]
 for model,out in read('synthetic').items():
  score=out['score']
  th=np.quantile(score[data['case']!='null'],.9)
  for g in np.unique(data['graph']):
   keep=data['graph']==g
   y=truth[keep];x=score[keep];case=data['case'][keep][0]
   if y.sum():
    rows.append([case,g,model,y.mean(),ap(y,x),auc(y,x),precision(y,x)])
   else:rate.append([model,g,th,(x>th).mean()])
   if 'p' in out:
    z=data['y'][keep];p=out['p'][keep]
    baselines.append([model,case,g,z.mean(),p.mean(),np.mean((p-z)**2),ap(z,p) if z.sum() else np.nan])
 pd.DataFrame(rate,columns='model graph threshold null_fraction'.split()).to_csv('null.csv',index=False)
 pd.DataFrame(baselines,columns='model case graph observed predicted brier ap'.split()).to_csv('sim_forward.csv',index=False)
 d=pd.DataFrame(rows,columns='case graph model density AP AUC precision'.split())
 d.to_csv('recovery.csv',index=False)
 print(d.pivot_table(index='model',columns='case',values='AP').round(3))
 print(d.groupby('model')[['AP','AUC','precision']].mean().round(3))
 out=[]
 for case in ['all',*sorted(d.case.unique())]:
  sub=d if case=='all' else d[d.case==case]
  table=sub.pivot(index='graph',columns='model',values='AP')
  rng=np.random.default_rng(411)
  arr=table.to_numpy()
  ids=np.stack([rng.choice(np.flatnonzero(table.index%5==k),size=(2000,12)) for k in np.unique(table.index%5)],axis=1).reshape(2000,-1)
  means=arr[ids].mean(1)
  for j,m in enumerate(table.columns):
   diff=means[:,j]-means[:,table.columns.get_loc('count')]
   out.append([case,m,arr[:,j].mean(),*np.quantile(means[:,j],[.025,.975]),*np.quantile(diff,[.025,.975])])
 pd.DataFrame(out,columns='case model AP lo hi gain_vs_count_lo gain_vs_count_hi'.split()).to_csv('intervals.csv',index=False)
