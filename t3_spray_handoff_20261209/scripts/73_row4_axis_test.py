import numpy as np
from importlib import util
sp=util.spec_from_file_location("g","scripts/52_generate_wide.py"); g=util.module_from_spec(sp); sp.loader.exec_module(g)
import ik2
D=0.43; z=1.10; pz=0.771; n=575
for mode,thdeg in (("radial",20.0),("linear18",18.0),("linear20",20.0)):
    if mode=="radial":
        TH=np.radians(thdeg)
        def axis(y):
            uy,uz=y-g.Y_C,z-g.Z_C; r=np.hypot(uy,uz)
            if r<1e-9: return np.array([1.,0,0])
            th=TH*min(1,r/0.08); uy,uz=uy/r,uz/r
            return np.array([np.cos(th),np.sin(th)*uy,np.sin(th)*uz])
    else:
        th=np.radians(thdeg); K=np.tan(th)/0.37
        def axis(y):
            a=np.array([1.,K*(y-g.Y_C),K*(z-g.Z_C)]); return a/np.linalg.norm(a)
    seed=np.array([0,0,0,-1.5,0.1,0,-0.3,0,0.3,0.])
    qs=[]; errs=[]
    for y in np.linspace(0.12,-0.62,n):
        a=axis(y); p=np.array([1.0,y,z])-a*D
        q,e,ae=ik2.solve(p,pz,g.TOOL,seed,axis_t=a,roll_ref=(0,0,1),q_ref=seed,lo=g.ik2.LO if False else None,hi=None,iters=80,w_roll=0.05,w_null=0.0)
        qs.append(q); errs.append(e); seed=q
    qs=np.array(qs); d2=np.abs(np.diff(qs,2,axis=0)).max()*2500; d1=np.abs(np.diff(qs,axis=0)).max()*50
    k=int(np.argmax(np.abs(np.diff(qs,2,axis=0)).max(1))); j=int(np.argmax(np.abs(qs[min(k+2,len(qs)-1)]-2*qs[min(k+1,len(qs)-1)]+qs[k])))
    print(f"{mode}: err {max(errs)*1000:.2f}mm d2max {d2:.2f} d1max {d1:.3f} at joint{j} wrr {qs[:,9].min():+.2f}..{qs[:,9].max():+.2f}")
