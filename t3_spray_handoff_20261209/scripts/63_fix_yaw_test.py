import numpy as np
import ik2
from importlib import util
sp=util.spec_from_file_location("g","scripts/52_generate_wide.py"); g=util.module_from_spec(sp); sp.loader.exec_module(g)
D=0.43; TH=np.radians(30.0); YC=-0.25
z=1.015; pz=0.752; y0,y1=0.12,-0.62
names=["wy","wr","wp","sp","sr","sy","ep","ey","wpr","wrr"]
for ky in (0.5,0.8,1.2,1.6):
    lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-np.radians(10); hi[1:3]=np.radians(10)
    lo[3:]+=0.01; hi[3:]-=0.01; hi[4]=0.30
    seed=np.array([0,0,0,-1.5,0.1,0,-0.3,0,0.3,0.])
    errs=[]; dqs=[]; qs=[]; marg=[]
    for y in np.linspace(y0,y1,300):
        yaw=ky*(y-YC)
        lo[0]=hi[0]=yaw
        a,th=g.wall_axis(y,z,TH); p=np.array([1.0,y,z])-a*D
        q,e,ae=ik2.solve(p,pz,g.TOOL,seed,axis_t=a,roll_ref=(0,0,1),q_ref=seed,lo=lo,hi=hi,iters=150,w_roll=0.05,w_null=0.0)
        errs.append(e); dqs.append(np.abs(q-seed).max()); qs.append(q); marg.append(ik2.margin(q,lo,hi)); seed=q
    qs=np.array(qs); dqs=np.array(dqs); k=int(np.argmax(dqs)); j=int(np.argmax(np.abs(qs[k+1]-qs[k])))
    print(f"ky{ky}: err {max(errs)*1000:7.2f}mm maxstep {dqs.max():.4f} ({dqs.max()*50:5.2f} rad/s) at {names[j]} "
          f"wrr {qs[:,9].min():+.2f}..{qs[:,9].max():+.2f} margin {min(marg):+.3f}")
