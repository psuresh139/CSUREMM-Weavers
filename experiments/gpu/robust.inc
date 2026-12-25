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
