"""Synthetic directional identifiability. Standalone for accelerator execution."""
import os,json,time,math
import torch as t
from torch import nn
from torch.nn import functional as F
device=os.getenv('DEVICE','cuda')
t.set_default_device(device);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=True
N=6
i,j=t.where(~t.eye(N,dtype=t.bool));E=len(i)
lookup=t.zeros(N,N,dtype=t.long);lookup[i,j]=t.arange(E)
rev=lookup[j,i]
src=((i[:,None]==i)&(j[:,None]!=j)).float()/(N-2)
dst=((j[:,None]==j)&(i[:,None]!=i)).float()/(N-2)
def r(*s):return t.rand(s)
def generate(B,T,world):
 shape=(B,2,T,N);one=(B,2,T,1)
 idx=t.randint(E,(B,));lead=F.one_hot(i[idx],N).bool()[:,None,None,:]
 follower=F.one_hot(j[idx],N).bool()[:,None,None,:]
 # Group and subgroup shocks, plus stable individual response latencies
 rate=.035+.2*r(B,1,1,N)
 common=r(*one)<(.1+.25*r(B,1,1,1))
 group=t.rand(B,N).argsort(1)[:,None,None,:]<(2 if world=='shift' else 3)
 sub=t.where(group,r(*one)<.065,r(*one)<.065)
 seen=(r(*shape)<rate)|(common&(r(*shape)<.55))|sub
 primary=t.randint(1,9,(B,2,1,1))
 home=t.where(r(B,2,1,N)<.6,primary,t.randint(1,9,(B,2,1,N)))
 site=t.where(r(*shape)<.77,home,t.randint(1,9,shape))
 site=t.where(common,t.randint(1,9,one),site)
 site=t.where(sub,t.where(group,primary,1+primary%8),site)
 lag=38*r(B,1,1,N)
 sec=t.where(common|sub,180*r(*one)+lag+20*r(*shape),240*r(*shape))
 baseline=site*seen
 planned=(lead*baseline).sum(-1,keepdim=True)
 time0=(lead*sec).sum(-1,keepdim=True)
 q=.15+.60*r(B,1,1,1)
 if world=='weak':q[:]=.15
 respond=(r(*one)<q)&(planned>0)
 # Independent assignment. Same masks and noisy readings for both potential worlds.
 p={'observe':0.,'rare':.05}.get(world,.28)
 z=r(*shape)<p
 blocked=(z&lead).any(-1,keepdim=True)
 late=time0+3+35*r(*one)
 delay=r(*shape)*(55 if world=='jitter' else 8)
 up=r(B,2,T,9)<(.48 if world=='loss' else .89)
 read=r(*shape)<(.65+.33*r(B,1,1,N))
 contam=r(*one)<.5
 def arm(causal):
  # "invalid": shared schedule also cancels exactly when leader blocked.
  cancel=blocked if causal or world=='invalid' else (blocked&contam if world=='spill' else t.zeros_like(blocked))
  if world=='sham':cancel=t.zeros_like(blocked)
  use=respond&~cancel&follower
  x=t.where(use,planned,baseline)
  y=x*(up.gather(-1,x)&read&~z)
  return y,t.where(use,late,sec)+delay
 return arm(False),arm(True),z,idx
def features(y,sec,z):
 B,S,T,N=y.shape
 x=y>0
 # Risk of the candidate follower visiting an entrance when not blocked
 # according to the independent assignment on the prospective leader.
 Z=z.float();R=1-Z;U=x.float()
 def cross(a,b):return (a.transpose(-2,-1)@b)[:,:,i,j]
 n1=cross(Z,R);n0=cross(R,R);m1=cross(Z,U);m0=cross(R,U)
 p=(m1+m0+1)/(n1+n0+2)
 rd=(m0+.5)/(n0+1)-(m1+.5)/(n1+1)
 score=rd/t.sqrt(p*(1-p)*(1/(n0+1)+1/(n1+1)))
 score=t.where((n1>0)&(n0>0),score,0.)
 a=y[:,:,:,i];b=y[:,:,:,j];same=(a==b)&(a>0)
 diff=sec[:,:,:,j]-sec[:,:,:,i]
 h=same.sum(2).float()
 fwd=(same&(diff>0)&(diff<=40)).sum(2).float()
 revs=(same&(diff<0)&(diff>=-40)).sum(2).float()
 total=U.sum(2)
 vals=[m0/(1+n0),m1/(1+n1),rd,score,(fwd-revs)/(h+2),fwd/(h+2),h/(m0+2)]
 vals.extend(t.log1p(k) for k in [n1,n0,m1,m0,total[:,:,i],total[:,:,j],h,fwd,revs,cross(U,U)])
 feat=t.stack(vals,-1)
 return t.cat([feat.mean(1),(feat[:,0]-feat[:,1]).abs()],-1),score.mean(1)
def draw(B,T,world):
 left,right,z,idx=generate(B,T,world)
 y=t.cat([left[0],right[0]]);s=t.cat([left[1],right[1]])
 if world in ['sham','observe','invalid']:
  assert t.equal(left[0],right[0]) and t.equal(left[1],right[1])
 X,v=features(y,s,t.cat([z,z]))
 return X,v,idx
class Candidate(nn.Module):
 def __init__(self,graph):
  super().__init__();self.graph=graph
  self.encoder=nn.Sequential(nn.Linear(34,48),nn.SiLU())
  self.score=nn.Sequential(nn.Linear(48*(4 if graph else 1),48),nn.SiLU(),nn.Linear(48,1))
 def forward(self,x):
  h=self.encoder(x)
  if self.graph:h=t.cat([h,h[:,rev],src@h,dst@h],-1)
  return self.score(h).squeeze(-1)
def labeled(X,idx):
 return X[t.arange(2*len(idx)),idx.repeat(2)]
def run(seed,steps,B,tests,depths):
 t.manual_seed(seed)
 models=[Candidate(False),Candidate(True)]
 oracle=nn.Sequential(nn.Linear(34,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))
 opt=t.optim.AdamW([p for m in models+[oracle] for p in m.parameters()],lr=.003,weight_decay=.002)
 sample=t.cat([draw(B,T,w)[0] for T in depths for w in ['standard','weak','loss']])
 mu=sample.mean((0,1));sd=sample.std((0,1)).clamp(min=.06)
 y=t.cat([t.zeros(B),t.ones(B)])
 train=['standard','weak','standard','loss','jitter','rare','standard']
 for k in range(steps):
  X,_,idx=draw(B,depths[k%len(depths)],train[k%len(train)])
  X=(X-mu)/sd
  target=t.cat([t.full_like(idx,E),idx])
  loss=sum(F.cross_entropy(F.pad(net(X),(0,1)),target) for net in models)
  loss+=F.binary_cross_entropy_with_logits(oracle(labeled(X,idx)).flatten(),y)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if k==steps*3//4:opt.param_groups[0]['lr']=.0006
 @t.no_grad()
 def collect(T,w):
  r=[]
  for k in range(tests):
   X,v,idx=draw(B,T,w);x=(X-mu)/sd
   vals=[v]+[F.pad(m(x),(0,1)).log_softmax(-1)[:,:-1] for m in models]
   scores=t.stack(vals)
   top=scores.amax(-1)
   ties=(scores==top.unsqueeze(-1)).float()
   true=idx.repeat(2)
   hit=ties[:,t.arange(2*B),true]/ties.sum(-1)
   back=ties[:,t.arange(2*B),rev[true]]/ties.sum(-1)
   known=oracle(labeled(x,idx)).flatten()
   full=t.cat([top,known[None]])
   r.append(t.stack([full,F.pad(hit,(0,0,0,1),value=1.),F.pad(back,(0,0,0,1))]).view(3,4,2,B))
  return t.cat(r,dim=-1)
 result={}
 for T in depths:
  for world in ['standard','observe','sham','weak','rare','shift','jitter','loss','spill','invalid']:
   calibration=collect(T,world)[0,:,0]
   rank=math.ceil(.95*(calibration.shape[1]+1))
   cut=calibration.kthvalue(rank,dim=1).values[:,None]
   if world=='standard':standard=cut
   s,hit,back=collect(T,world)
   if world in ['observe','sham','invalid']:assert t.allclose(s[:,0],s[:,1],atol=1e-4,rtol=1e-5)
   neg=(s[:,0]>cut).float();pos=(s[:,1]>cut).float()
   naming=pos*hit[:,1]
   fpr=neg.mean(1);tpr=pos.mean(1)
   raw0=(s[:,0]>standard).float();raw1=(s[:,1]>standard).float()
   auc=[]
   for x in s:
    a=x[0].sort().values;b=x[1].contiguous()
    auc.append((t.searchsorted(a,b,right=True)+t.searchsorted(a,b)).float().mean()/(2*len(a)))
   result[f'{T}/{world}']=t.stack([fpr,tpr,naming.mean(1),(pos*back[:,1]).mean(1),hit[:,1].mean(1),t.stack(auc),raw0.mean(1),raw1.mean(1),(raw1*hit[:,1]).mean(1),cut.flatten()],1).cpu().tolist()
 return result
def log(**kw):print(json.dumps(kw,allow_nan=False),flush=True)
if __name__=='__main__':
 start=time.monotonic()
 steps=int(os.getenv('STEPS','50'));B=int(os.getenv('BATCH','128'));tests=int(os.getenv('TESTS','1'))
 budget=int(os.getenv('SECONDS_BUDGET','0'))
 depth=[int(k) for k in os.getenv('DEPTHS','24,72,216').split(',')]
 seed=int(os.getenv('SEED_START','5400'))
 log(device=t.cuda.get_device_name() if device=='cuda' else 'cpu',steps=steps,batch=B,tests=tests,depth=depth,budget=budget,seed=seed)
 while True:
  before=time.monotonic()
  res=run(seed,steps,B,tests,depth)
  elapsed=time.monotonic()-start;cost=time.monotonic()-before
  log(seed=seed,elapsed=elapsed,cost=cost,metrics=res)
  seed+=1
  if elapsed+cost>budget:break
