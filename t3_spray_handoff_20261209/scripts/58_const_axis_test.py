import numpy as np
import ik2
D=0.43
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-np.radians(10); hi[1:3]=np.radians(10)
lo[3:]+=0.01; hi[3:]-=0.01; hi[4]=0.30
TOOL=np.array([0.,-0.075,-0.1162])
z=1.015; pz=0.752; y0,y1=0.12,-0.62
axes={"down30":(30,0,-1),"downright30":(30,-0.5,-0.866),"down20":(20,0,-1),"downright20":(20,-0.5,-0.866)}
for name,(deg,uy,uz) in axes.items():
    th=np.radians(deg); n=np.hypot(uy,uz); a=np.array([np.cos(th),np.sin(th)*uy/n,np.sin(th)*uz/n])
    seed=np.array([0,0,0,-1.5,0.1,0,-0.3,0,0.3,0.])
    errs=[]; dqs=[]; wrr=[]; marg=[]
    for y in np.linspace(y0,y1,300):
        p=np.array([1.0,y,z])-a*D
        q,e,ae=ik2.solve(p,pz,TOOL,seed,axis_t=a,roll_ref=(0,0,1),q_ref=seed,lo=lo,hi=hi,iters=150,w_roll=0.05,w_null=0.0)
        errs.append(e); dqs.append(np.abs(q-seed).max()); wrr.append(q[9]); marg.append(ik2.margin(q,lo,hi)); seed=q
    print(f"{name}: err {max(errs)*1000:6.2f}mm maxstep {max(dqs):.4f} ({max(dqs)*50:5.2f} rad/s) wrr {min(wrr):+.2f}..{max(wrr):+.2f} margin {min(marg):+.3f}")
