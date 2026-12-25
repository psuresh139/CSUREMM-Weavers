from pathlib import Path
p=Path(__file__).resolve().parent
orig=(p/'experiment.py').read_text()
src=orig.split('@t.no_grad()')[0]
src=src.replace("if world=='null':active[:]=False","if world in ['plain0','triad0','size0']:active[:]=False\n if world in ['transient','switch']:active[:]=True")
src=src.replace('first=member==I[idx,None]\n second=member==J[idx,None]', '''reverse=r(B)<.5
 lead=t.where(reverse,I[idx],J[idx])
 follow=t.where(reverse,J[idx],I[idx])
 first=member==lead[:,None]
 second=member==follow[:,None]''')
src=src.replace("['subfamily','null','overlap']","['subfamily','triad0','size0','size','switch']").replace('argsort(1)<3',"argsort(1)<(2 if world in ['size0','size'] else 3)")
src=src.replace("if world=='transient':\n  follower=t.cat((follower,second.roll(1,-1)[:,None,None,:]),1)", """if world in ['transient','switch']:
  nxt=(follow+1)%N
  nxt=t.where(nxt==lead,(nxt+1)%N,nxt)
  follower=t.cat((follower,(member==nxt[:,None])[:,None,None,:]),1)""")
src=src.replace("if world=='transient':target","if world in ['transient','switch']:target")
src=src.replace("if kind=='mlp' else 96","if kind=='mlp' else 96")
src=src.replace("def forward(self,x):",""" if kind=='triangle':
   self.tri=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,48))
 def forward(self,x):""")
src=src.replace("return self.second(a).squeeze(-1)","""if self.kind=='triangle':
   b,c=a[:,ik,:],a[:,jk,:]
   msg=self.tri(t.cat([b+c,(b-c).abs()],-1)).mean(2)
   a=t.cat([a,msg],-1)
  return self.second(a).squeeze(-1)""")
src+=orig[orig.index('def draw('):orig.index('def run(')]
src+=(p/'robust.inc').read_text()
src+=orig[orig.index("if __name__=="):]
(p/'v2.py').write_text(src)
