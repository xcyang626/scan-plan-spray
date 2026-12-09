import numpy as np
import ik2
from importlib import util
sp=util.spec_from_file_location("g","scripts/52_generate_wide.py"); g=util.module_from_spec(sp); sp.loader.exec_module(g)
D=0.43; TH=np.radians(30.0)
z=1.015; pz=0.752; y0,y1=0.12,-0.62
for wrr_fix in (None,0.0,0.2,-0.2,0.4):
    lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-np.radians(10); hi[1:3]=np.radians(10)
    lo[3:]+=0.01; hi[3:]-=0.01; hi[4]=0.30
    if wrr_fix is not None: lo[9]=hi[9]=wrr_fix
    seed=np.array([0,0,0,-1.5,0.1,0,-0.3,0,0.3,0. if wrr_fix is None else wrr_fix])
    errs=[]; dqs=[]; yaw=[]; marg=[]
    for y in np.linspace(y0,y1,300):
        a,th=g.wall_axis(y,z,TH); p=np.array([1.0,y,z])-a*D
        q,e,ae=ik2.solve(p,pz,g.TOOL,seed,axis_t=a,roll_ref=None,q_ref=seed,lo=lo,hi=hi,iters=150,w_roll=0.0,w_null=0.0)
        errs.append(e); dqs.append(np.abs(q-seed).max()); yaw.append(q[0]); marg.append(ik2.margin(q,lo,hi)); seed=q
    print(f"wrr_fix {wrr_fix}: err {max(errs)*1000:7.2f}mm maxstep {max(dqs):.4f} ({max(dqs)*50:5.2f} rad/s) yaw {min(yaw):+.2f}..{max(yaw):+.2f} margin {min(marg):+.3f}")
