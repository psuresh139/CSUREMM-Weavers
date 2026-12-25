from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'v4.py').read_text()
s=s.replace("'strong0','wander0']","'strong0','wander0','roam2null','drift0']")
s=s.replace("'strong0','wander0','stronggroup']","'strong0','wander0','stronggroup','roam2null','drift0','roam3','roam2','roamswitch']")
s=s.replace("'transient','switch','smallswitch','fading']","'transient','switch','smallswitch','fading','roamswitch']")
s=s.replace("['size0','size','smallswitch']","['size0','size','smallswitch','roam2','roam2null']")
s=s.replace('subgroup[:,None,None,:]','assign')
s=s.replace('  mass=.17','''  assign=subgroup[:,None,None,:]
  if world=='drift0':
   assign=t.cat([assign,(t.rand(B,N).argsort(1)<3)[:,None,None,:]],1)
  mass=.17''')
s=s.replace("if world=='wander0':","if world in ['wander0','roam2','roam3','roam2null','roamswitch','drift0']:")
s=s.replace("'smallswitch','outage','attrition']","'smallswitch','outage','attrition','roam2','roam3','roamswitch','roam2','roam3','roamswitch']")
s=s.replace("'size0','switch','smallswitch']","'size0','switch','smallswitch','wander0','roam2null','roamswitch']")
s=s.replace("for T in depths:\n  lim=", "for T in [216]:\n  lim=")
s=s.replace("nulls+['strong0','wander0','fading','ordinary','size','subfamily','stronggroup']", "nulls+['strong0','fading','drift0','ordinary','size','subfamily','stronggroup','roam2','roam3']")
s=s.replace("['ordinary','size','subfamily','stronggroup']", "['ordinary','size','subfamily','stronggroup','roam2','roam3']")
s=s.replace("('original',lim[:3])","('original',lim[:6])")
s=s.replace("     result[f'{T}/{w}/{q}/{how}']=t.stack(vals,dim=-1)","""     result[f'{T}/{w}/{q}/{how}']=t.stack(vals,dim=-1)
     if w=='ordinary':
      # The same scores and calls. Under this alternative causal account
      # a shared latent event prescribed both visits, so all responses are null.
      result[f'{T}/mimic/{q}/{how}']=t.stack([pos*0,pos,pos*0,pos*0,(y*call).sum(1),pos*0,pos*0,minsize.expand_as(pos)],dim=-1)""")
(p/'v5.py').write_text(s)
