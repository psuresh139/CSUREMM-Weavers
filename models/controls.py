import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def features(d):
 a,b,h,r,o,e,n=[d[k].sum(1) for k in ['left','right','hits','ref','overlap','expected','bins']]
 return np.log1p(np.column_stack([a+b,abs(a-b),n,d['exposure'],o,e,h,r]))
def predict(train,test):
 s=StandardScaler().fit(features(train))
 x=s.transform(features(test));z=s.transform(features(train))
 f=LogisticRegression(C=.1).fit(z,train['y'])
 rate=train['y'].mean()
 return {'rate':dict(p=np.full(len(x),rate),score=np.zeros(len(x))),
 'ridge':dict(p=f.predict_proba(x)[:,1],score=x[:,6:]@f.coef_[0,6:]),
 'count':dict(score=(test['hits']+test['ref']).sum(1)),
 'excess':dict(score=(test['hits']-test['expected']).sum(1))}
