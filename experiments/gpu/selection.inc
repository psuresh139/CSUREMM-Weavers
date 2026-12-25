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
 train=['ordinary','ordinary','subfamily','size','subfamily','size','transient','switch','smallswitch','outage','attrition']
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
 nulls=['plain0','triad0','transient','size0','switch','smallswitch']
 result={}
 for T in depths:
  lim=[];cond=[];size=[]
  for w in nulls:
   v=sample(T,w);mask=v[3,0].bool()
   lim.append(cut(v[0]));cond.append(cut(v[0][:,mask]));size.append(mask.sum())
  minsize=t.stack(size).min()
  for w in nulls+['strong0','wander0','fading','ordinary','size','subfamily','stronggroup']:
   for q in ([.25,.45] if w in ['ordinary','size','subfamily','stronggroup'] else [None]):
    v=sample(T,w,q)
    for how,threshold in [('original',lim[:3]),('extended',lim),('transport',lim),('selected',cond)]:
     z=v[:,:,v[3,0].bool()] if how in ['transport','selected'] else v
     best,hit,y,s,nll=z
     call=(best>t.stack(threshold).amax(0)[:,None]).float()
     pos=y.sum(1);neg=(1-y).sum(1)
     vals=[pos,neg,(hit*call).sum(1),((y-hit)*call).sum(1),((1-y)*call).sum(1),hit.sum(1),nll.sum(1),minsize.expand_as(pos)]
     result[f'{T}/{w}/{q}/{how}']=t.stack(vals,dim=-1)
 return {k:v.cpu().tolist() for k,v in result.items()}
