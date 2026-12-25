"""Standalone, synthetic only. No inputs apart from environment settings."""
import os,time,json,math
import torch as t
from torch import nn
from torch.nn import functional as F
device=os.getenv('DEVICE','cuda')
t.set_num_threads(1)
t.set_default_device(device)
t.backends.cuda.matmul.allow_tf32=True
N=6
I,J=t.triu_indices(N,N,1)
E=len(I)
adj=((I[:,None]==I)|(J[:,None]==J)|(I[:,None]==J)|(J[:,None]==I)).float()-t.eye(E)
adj/=adj.sum(1,keepdim=True)
assert E==15
def log(**kw):print(json.dumps(kw,allow_nan=False),flush=True)
def r(*s):return t.rand(s)
def generate(B,T,world='train',signal=None):
 # Each sequence has shape [family, season, occasion, member].
 active=(r(B)<.65)
 if world in ['plain0','triad0','size0']:active[:]=False
 if world in ['transient','switch']:active[:]=True
 idx=t.randint(E,(B,))
 target=F.one_hot(idx,E).float()*active[:,None]
 member=t.arange(N)
 reverse=r(B)<.5
 lead=t.where(reverse,I[idx],J[idx])
 follow=t.where(reverse,J[idx],I[idx])
 first=member==lead[:,None]
 second=member==follow[:,None]
 # Independent contexts and individual rates, stable and changing components.
 shape=(B,2,T,N)
 a=.03+.19*r(B,1,1,N)
 a=a*(.75+.5*r(B,2,1,N))
 fam=(r(B,2,T,1)<(.08+.32*r(B,1,1,1)))
 common=.22+.55*r(B,1,1,1)
 if world=='strong_family':common[:]=.95
 participate=(r(*shape)<a)|(fam&(r(*shape)<common))
 # Eight observed locations. Offsite/missing is zero.
 primary=t.randint(1,9,(B,2,1,1))
 home=t.where(r(B,2,1,N)<.65,primary,t.randint(1,9,(B,2,1,N)))
 site=t.where(r(*shape)<.72,home,t.randint(1,9,shape))
 shared=t.where(r(B,2,T,1)<.60,primary,t.randint(1,9,(B,2,T,1)))
 site=t.where(fam&(r(*shape)<.88),shared,site)
 if world in ['subfamily','triad0','size0','size','switch']:
  # Unobserved stable preference subgroup. Triads have a private food source.
  subgroup=t.rand(B,N).argsort(1)<(2 if world in ['size0','size'] else 3)
  cohort=t.where(subgroup[:,None,None,:],r(B,2,T,1)<.095,r(B,2,T,1)<.095)
  participate=participate|cohort
  site=t.where(cohort,t.where(subgroup[:,None,None,:],primary,1+primary%8),site)
 x=site*participate
 leader=(x*first[:,None,None,:]).sum(-1,keepdim=True)
 q=.12+.55*r(B,1,1,1)
 if signal is not None:q[:]=signal
 copy=(r(B,2,T,1)<q)&(leader>0)&active[:,None,None,None]
 follower=second[:,None,None,:]
 if world in ['transient','switch']:
  nxt=(follow+1)%N
  nxt=t.where(nxt==lead,(nxt+1)%N,nxt)
  follower=t.cat((follower,(member==nxt[:,None])[:,None,None,:]),1)
 x=t.where(copy&follower,leader,x)
 # Optional withdrawal of individuals. Dropout and detection are shared within a site.
 available=r(B,2,1,N)>.045
 if world=='attrition':available[:,1:]=r(B,1,1,N)>.35
 up=.77+.22*r(B,1,1,1)
 if world=='outage':up[:]=.48
 siteok=r(B,2,T,9)<up
 det=.65+.33*r(B,1,1,N)
 y=x*(siteok.gather(-1,x)&available&(r(*shape)<det))
 if world in ['transient','switch']:target.zero_()
 return y,target
def features(y):
 B,S,T,N=y.shape
 a=y[:,:,:,I];b=y[:,:,:,J]
 same=(a==b)&(a>0);both=(a>0)&(b>0)
 h=same.sum(2).float();o=both.sum(2).float()
 occ=t.zeros(B,S,T,9).scatter_add_(3,y,t.ones_like(y,dtype=t.float32))
 peers=occ.gather(-1,a)
 alone=(same&(peers==2)).sum(2)
 triad=(same&(peers==3)).sum(2)
 use=t.zeros(B,S,N,9).scatter_add_(3,y.transpose(2,3),t.ones_like(y.transpose(2,3),dtype=t.float32))[:,:,:,1:]
 n=use.sum(-1)
 u=n[:,:,I];v=n[:,:,J]
 A=use[:,:,I];D=use[:,:,J]
 chance=(A*D).sum(-1)/T
 dist=t.zeros(B,S,E,9).scatter_add_(3,a.transpose(2,3),same.transpose(2,3).float())[:,:,:,1:]
 sites=(dist>0).sum(-1)
 extra=h-dist.amax(-1)
 def log(x):return t.log1p(x.float())
 sri=h/(u+v-o).clamp(min=1)
 vals=[log(h),log(o),log(u+v),log((u-v).abs()),sri,log(chance),log(alone),log(triad),log(sites),log(extra),h/(o+2),alone/(h+2),(h-chance)/t.sqrt(1+chance)]
 V=t.stack(vals,-1)
 # Season order invariance, edge-label permutation invariance
 X=t.cat([V.mean(1),(V[:,0]-V[:,1]).abs(),log(h.sum(1))[:,:,None],log(t.full((B,E,1),T))],-1)
 return X,h.sum(1),sri.mean(1)
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  self.first=nn.Linear(28,1 if kind=='linear' else 48)
  if kind!='linear':
   self.second=nn.Sequential(nn.Linear(48 if kind=='mlp' else 96,48),nn.SiLU(),nn.Linear(48,1))
  if kind=='triangle':
   self.tri=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,48))
 def forward(self,x):
  a=self.first(x)
  if self.kind=='linear':return a.squeeze(-1)
  a=F.silu(a)
  if self.kind=='gnn':a=t.cat([a,adj@a],-1)
  if self.kind=='triangle':
   b,c=a[:,ik,:],a[:,jk,:]
   msg=self.tri(t.cat([b+c,(b-c).abs()],-1)).mean(2)
   a=t.cat([a,msg],-1)
  return self.second(a).squeeze(-1)
def draw(B,T,world='train',signal=None):
 y,L=generate(B,T,world,signal)
 return (*features(y),L)
index=t.zeros((N,N),dtype=t.long)
index[I,J]=index[J,I]=t.arange(E)
allk=t.arange(N).expand(E,-1)
k=allk[(allk!=I[:,None])&(allk!=J[:,None])].reshape(E,-1)
ik,jk=index[I[:,None],k],index[J[:,None],k]
def logits(x):return F.pad(x,(0,1))
def target(l):return t.cat([l,1-l.sum(1,keepdim=True)],1)
def run(seed,steps,B,tests,depths):
 t.manual_seed(seed)
 nets=[Net(x) for x in ['linear','mlp','gnn','triangle']]
 opt=t.optim.AdamW([p for f in nets for p in f.parameters()],lr=.003,weight_decay=.002)
 train=['ordinary','ordinary','subfamily','transient','strong_family','outage','subfamily','attrition','ordinary']
 examples=t.cat([draw(B,T,w)[0] for T in depths for w in ['ordinary','subfamily']])
 mu=examples.mean((0,1));sd=examples.std((0,1)).clamp(min=.1)
 for j in range(steps):
  X,H,S,L=draw(B,depths[j%len(depths)],train[j%len(train)])
  X=(X-mu)/sd
  loss=sum(F.cross_entropy(logits(f(X)),target(L)) for f in nets)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if j==steps*3//4:opt.param_groups[0]['lr']=.0006
 res={}
 @t.no_grad()
 def sample(T,w,q):
  draws=[]
  for j in range(tests):
   x,h,s,l=draw(B,T,w,q)
   scores=t.stack([s]+[f((x-mu)/sd) for f in nets])
   draws.append((scores,l))
  v=t.cat([a for a,b in draws],1);y=t.cat([b for a,b in draws])
  p=logits(v).log_softmax(-1)
  values=t.cat([v[:1],p[1:,:,:-1]])
  best=values.amax(-1)
  tie=(values==best.unsqueeze(-1)).float()
  hit=(tie*y).sum(-1)/tie.sum(-1)
  label=y.sum(1)
  logloss=-(target(y)*p).sum(-1).mean(1);logloss[0]=0
  return best,hit,label,logloss
 for T in depths:
  limits=[]
  for w in ['plain0','triad0','transient']:
   best,*_=sample(T,w,None)
   rank=math.ceil(.95*(best.size(1)+1))
   limits.append(best.kthvalue(rank,dim=1).values)
  limit=t.stack(limits).amax(0)[:,None]
  for w in ['plain0','triad0','transient','size0','switch','ordinary','subfamily','size','strong_family','outage','attrition']:
   for q in ([.12,.25,.45,.65] if w in ['ordinary','subfamily'] else [None]):
    best,hit,label,loss=sample(T,w,q)
    yes=(best>limit).float()
    pos=label.sum().clamp(min=1)
    false=(yes*(1-label)).sum(1)/(1-label).sum().clamp(min=1)
    rank=hit.sum(1)/pos
    power=(hit*yes).sum(1)/pos
    wrong=((label-hit)*yes).sum(1)/pos
    res[f'{T}/{w}/{q}']=t.stack([rank,power,wrong,false,loss,limit.squeeze(1),label.mean().expand_as(loss)],-1)
 return {k:v.cpu().tolist() for k,v in res.items()}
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
