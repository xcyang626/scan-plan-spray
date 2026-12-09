import numpy as np
import ik2
from importlib import util
sp=util.spec_from_file_location("g","scripts/52_generate_wide.py"); g=util.module_from_spec(sp); sp.loader.exec_module(g)
D=0.43; TH=np.radians(30.0)
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-np.radians(10); hi[1:3]=np.radians(10)
lo[3:]+=0.01; hi[3:]-=0.01; hi[4]=0.30
z=1.015; pz=0.752; y0,y1=0.12,-0.62
for wroll in (0.03,0.15,0.4,1.0):
    seed=np.array([0,0,0,-1.5,0.1,0,-0.3,0,0.3,0.])
    errs=[]; dqs=[]; wrr=[]; qs=[]
    for y in np.linspace(y0,y1,300):
        a,th=g.wall_axis(y,z,TH); p=np.array([1.0,y,z])-a*D
        q,e,ae=ik2.solve(p,pz,g.TOOL,seed,axis_t=a,roll_ref=(0,0,1),q_ref=seed,lo=lo,hi=hi,iters=120,w_roll=wroll,w_null=0.0)
        errs.append(e); dqs.append(np.abs(q-seed).max()); wrr.append(q[9]); qs.append(q); seed=q
    print(f"w_roll {wroll}: err {max(errs)*1000:.2f}mm maxstep {max(dqs):.4f} ({max(dqs)*50:.2f} rad/s) wrr {min(wrr):+.2f}..{max(wrr):+.2f}")
