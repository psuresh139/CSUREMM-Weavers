import torch as t
from torch import nn
class Pair(nn.Module):
 def __init__(self,nf,pf,graph):
  super().__init__()
  self.graph=graph
  self.enc=nn.Linear(nf*2,16)
  self.head=nn.Sequential(nn.Linear(pf+(32 if graph else 0),24),nn.ReLU(),nn.Linear(24,1))
 def forward(self,x,A,p,i,j):
  if self.graph:
   z=self.enc(t.cat([x,A@x],-1)).relu()
   p=t.cat([p,z[i]*z[j],(z[i]-z[j]).abs()],-1)
  return self.head(p).flatten()
if __name__=='__main__':
 import time,json
 t.set_num_threads(1);t.manual_seed(17)
 for dev in ['cpu']+(['cuda'] if t.cuda.is_available() else []):
  for n,m in [(256,2000),(2048,32000)]:
   net=Pair(4,10,True).to(dev)
   x=t.randn(n,4,device=dev);A=t.rand(n,n,device=dev);A=(A>.98).float();A/=A.sum(1,keepdim=True).clamp_min(1)
   p=t.randn(m,10,device=dev);i,j=t.randint(n,(2,m),device=dev)
   y=(p[:,0]+t.randn(m,device=dev)>1).float()
   opt=t.optim.Adam(net.parameters(),lr=.01)
   def step():
    opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(net(x,A,p,i,j),y)
    loss.backward();opt.step();return loss.detach()
   for _ in range(10):start=step()
   start=float(start);times=[]
   for repeat in range(3):
    tick=time.perf_counter()
    for _ in range(60):end=step()
    end=float(end);times.append((time.perf_counter()-tick)*1000/60)
   print(json.dumps(dict(device=dev,hardware=t.cuda.get_device_name() if dev=='cuda' else '1 thread',torch=t.__version__,nodes=n,pairs=m,ms=times,loss=[start,end])))
