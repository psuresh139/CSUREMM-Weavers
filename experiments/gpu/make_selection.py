from pathlib import Path
p=Path(__file__).resolve().parent
orig=(p/'v2.py').read_text()
src=orig[:orig.index('class Net')]
src=src.replace("'plain0','triad0','size0'","'plain0','triad0','size0','strong0','wander0'")
src=src.replace("'transient','switch'","'transient','switch','smallswitch','fading'")
src=src.replace("'size','switch'","'size','switch','smallswitch','strong0','wander0','stronggroup'")
src=src.replace("'size0','size'","'size0','size','smallswitch'")
src=src.replace('  cohort=t.where','  mass=.17 if world in ["strong0","stronggroup"] else .095\n  cohort=t.where').replace('<.095','<mass')
src=src.replace(' x=site*participate','''  if world=='wander0':
   pulse=t.randint(1,9,(B,2,T,1))
   site=t.where(cohort,t.where(subgroup[:,None,None,:],pulse,1+pulse%8),site)
 x=site*participate''')
src=src.replace(' x=t.where(copy&follower,leader,x)',""" if world=='fading':copy[:,1:]=False
 x=t.where(copy&follower,leader,x)""")
src=src.replace(' return X,h.sum(1),sri.mean(1)',""" win=sri[:,0].amax(1,keepdim=True)
 screen=((sri[:,0]==win)&(win>=.40)&(h[:,0]>=3)).any(1)
 return X,screen""")
src=src.replace("'size','smallswitch','switch','smallswitch'","'size','switch','smallswitch'")
src+=orig[orig.index('index=t.zeros'):orig.index('def run(seed')]
src+=(p/'selection.inc').read_text()
src+=orig[orig.index('if __name__=='):]
(p/'v4.py').write_text(src)
