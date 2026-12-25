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
 if world in ['plain0','triad0','size0','strong0','wander0','roam2null','drift0']:active[:]=False
 if world in ['transient','switch','smallswitch','fading','roamswitch']:active[:]=True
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
 if world in ['subfamily','triad0','size0','size','switch','smallswitch','strong0','wander0','stronggroup','roam2null','drift0','roam3','roam2','roamswitch']:
  # Unobserved stable preference subgroup. Triads have a private food source.
  subgroup=t.rand(B,N).argsort(1)<(2 if world in ['size0','size','smallswitch','roam2','roam2null'] else 3)
  assign=subgroup[:,None,None,:]
  if world=='drift0':
   assign=t.cat([assign,(t.rand(B,N).argsort(1)<3)[:,None,None,:]],1)
  mass=.17 if world in ["strong0","stronggroup"] else .095
  cohort=t.where(assign,r(B,2,T,1)<mass,r(B,2,T,1)<mass)
  participate=participate|cohort
  site=t.where(cohort,t.where(assign,primary,1+primary%8),site)
  if world in ['wander0','roam2','roam3','roam2null','roamswitch','drift0']:
   pulse=t.randint(1,9,(B,2,T,1))
   site=t.where(cohort,t.where(assign,pulse,1+pulse%8),site)
 x=site*participate
 leader=(x*first[:,None,None,:]).sum(-1,keepdim=True)
 q=.12+.55*r(B,1,1,1)
 if signal is not None:q[:]=signal
 copy=(r(B,2,T,1)<q)&(leader>0)&active[:,None,None,None]
 follower=second[:,None,None,:]
 if world in ['transient','switch','smallswitch','fading','roamswitch']:
  nxt=(follow+1)%N
  nxt=t.where(nxt==lead,(nxt+1)%N,nxt)
  follower=t.cat((follower,(member==nxt[:,None])[:,None,None,:]),1)
 if world=='fading':copy[:,1:]=False
 x=t.where(copy&follower,leader,x)
 # Optional withdrawal of individuals. Dropout and detection are shared within a site.
 available=r(B,2,1,N)>.045
 if world=='attrition':available[:,1:]=r(B,1,1,N)>.35
 up=.77+.22*r(B,1,1,1)
 if world=='outage':up[:]=.48
 siteok=r(B,2,T,9)<up
 det=.65+.33*r(B,1,1,N)
 y=x*(siteok.gather(-1,x)&available&(r(*shape)<det))
 if world in ['transient','switch','smallswitch','fading','roamswitch']:target.zero_()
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
 win=sri[:,0].amax(1,keepdim=True)
 screen=((sri[:,0]==win)&(win>=.40)&(h[:,0]>=3)).any(1)
 return X,screen
index=t.zeros((N,N),dtype=t.long)
index[I,J]=index[J,I]=t.arange(E)
allk=t.arange(N).expand(E,-1)
k=allk[(allk!=I[:,None])&(allk!=J[:,None])].reshape(E,-1)
ik,jk=index[I[:,None],k],index[J[:,None],k]
def logits(x):return F.pad(x,(0,1))
def target(l):return t.cat([l,1-l.sum(1,keepdim=True)],1)
neighbors=t.where(adj>0)[1].reshape(E,-1)
class Equal(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  self.enc=nn.Sequential(nn.Linear(28,48),nn.SiLU())
  self.msg=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,48))
  self.head=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
 def forward(self,x):
  a=self.enc(x)
  if self.kind=='triangle':
   b,c=a[:,ik],a[:,jk]
   v=t.cat([b+c,(b-c).abs()],-1)
  elif self.kind=='neighbor':
   b=a.unsqueeze(2);c=a[:,neighbors]
   v=t.cat([b+c,(b-c).abs()],-1)
  elif self.kind=='global':
   b=(a.sum(1,keepdim=True)-a)/(E-1)
   v=t.cat([a,b],-1).unsqueeze(2)
  else:v=t.cat([a,a.square()],-1).unsqueeze(2)
  msg=self.msg(v).mean(2)
  return self.head(t.cat([a,msg],-1)).squeeze(-1)
def draw(B,T,w,q=None):
 y,l=generate(B,T,w,q)
 x,s=features(y)
 return x,s,l
def run(seed,steps,B,tests,depths):
 t.manual_seed(seed)
 nets=[Equal(n) for n in ['dyad','global','neighbor','triangle']]
 assert len(set(sum(p.numel() for p in net.parameters()) for net in nets))==1
 opt=t.optim.AdamW([p for net in nets for p in net.parameters()],lr=.003,weight_decay=.002)
 train=['ordinary','ordinary','subfamily','size','subfamily','size','transient','switch','smallswitch','outage','attrition','roam2','roam3','roamswitch','roam2','roam3','roamswitch']
 ex=t.cat([draw(B,T,w)[0] for T in depths for w in ['ordinary','subfamily','size']])
 mu=ex.mean((0,1));sd=ex.std((0,1)).clamp(min=.1)
 for j in range(steps):
  x,_,l=draw(B,depths[j%len(depths)],train[j%len(train)])
  x=(x-mu)/sd
  loss=sum(F.cross_entropy(logits(net(x)),target(l)) for net in nets)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if j==steps*3//4:opt.param_groups[0]['lr']=.0006
 @t.no_grad()
 def sample(T,w,q=None):
  out=[]
  for k in range(tests):
   x,s,l=draw(B,T,w,q)
   x=(x-mu)/sd
   prob=t.stack([logits(net(x)).log_softmax(-1) for net in nets])
   score=prob[:,:,:E]
   best=score.amax(2);tie=score==best[:,:,None]
   hit=(tie*l).sum(2)/tie.sum(2)
   nll=-(prob*target(l)).sum(2)
   out.append(t.stack([best,hit,l.sum(1).expand_as(best),s.float().expand_as(best),nll]))
  return t.cat(out,-1)
 def cut(best):
  n=best.size(1);k=math.ceil(.95*(n+1))
  if k>n:return t.zeros(best.size(0))
  return best.kthvalue(k,dim=1).values
 nulls=['plain0','triad0','transient','size0','switch','smallswitch','wander0','roam2null','roamswitch']
 result={}
 for T in [216]:
  lim=[];cond=[];size=[]
  for w in nulls:
   v=sample(T,w);mask=v[3,0].bool()
   lim.append(cut(v[0]));cond.append(cut(v[0][:,mask]));size.append(mask.sum())
  minsize=t.stack(size).min()
  for w in nulls+['strong0','fading','drift0','ordinary','size','subfamily','stronggroup','roam2','roam3']:
   for q in ([.25,.45] if w in ['ordinary','size','subfamily','stronggroup','roam2','roam3'] else [None]):
    v=sample(T,w,q)
    for how,threshold in [('original',lim[:6]),('extended',lim),('transport',lim),('selected',cond)]:
     z=v[:,:,v[3,0].bool()] if how in ['transport','selected'] else v
     best,hit,y,s,nll=z
     call=(best>t.stack(threshold).amax(0)[:,None]).float()
     pos=y.sum(1);neg=(1-y).sum(1)
     vals=[pos,neg,(hit*call).sum(1),((y-hit)*call).sum(1),((1-y)*call).sum(1),hit.sum(1),nll.sum(1),minsize.expand_as(pos)]
     result[f'{T}/{w}/{q}/{how}']=t.stack(vals,dim=-1)
     if w=='ordinary':
      # The same scores and calls. Under this alternative causal account
      # a shared latent event prescribed both visits, so all responses are null.
      result[f'{T}/mimic/{q}/{how}']=t.stack([pos*0,pos,pos*0,pos*0,(y*call).sum(1),pos*0,pos*0,minsize.expand_as(pos)],dim=-1)
 return {k:v.cpu().tolist() for k,v in result.items()}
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
