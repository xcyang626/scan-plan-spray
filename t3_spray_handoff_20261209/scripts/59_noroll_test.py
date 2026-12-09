import numpy as np
import ik2
from importlib import util
sp=util.spec_from_file_location("g","scripts/52_generate_wide.py"); g=util.module_from_spec(sp); sp.loader.exec_module(g)
D=0.43; TH=np.radians(30.0)
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-np.radians(10); hi[1:3]=np.radians(10)
lo[3:]+=0.01; hi[3:]-=0.01; hi[4]=0.30
z=1.015; pz=0.752; y0,y1=0.12,-0.62
for wn in (0.0,0.02,0.08):
    seed=np.array([0,0,0,-1.5,0.1,0,-0.3,0,0.3,0.])
    errs=[]; dqs=[]; wrr=[]; lat=[]; marg=[]
    for y in np.linspace(y0,y1,300):
        a,th=g.wall_axis(y,z,TH); p=np.array([1.0,y,z])-a*D
        q,e,ae=ik2.solve(p,pz,g.TOOL,seed,axis_t=a,roll_ref=None,q_ref=seed,lo=lo,hi=hi,iters=150,w_roll=0.0,w_null=wn)
        errs.append(e); dqs.append(np.abs(q-seed).max()); wrr.append(q[9]); marg.append(ik2.margin(q,lo,hi))
        lat.append(ik2.fk_jac(q,pz,g.TOOL)[2]); seed=q
    lat=np.array(lat)
    print(f"no-roll w_null {wn}: err {max(errs)*1000:6.2f}mm maxstep {max(dqs):.4f} ({max(dqs)*50:5.2f} rad/s) "
          f"wrr {min(wrr):+.2f}..{max(wrr):+.2f} lat_z {lat[:,2].min():+.2f}..{lat[:,2].max():+.2f} margin {min(marg):+.3f}")
