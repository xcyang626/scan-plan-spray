import numpy as np
import ik2
D=0.43; TH=np.radians(30.0); YC,ZC=-0.25,1.10
TOOL=np.array([0.,-0.075,-0.1162])
lo=ik2.LO.copy(); hi=ik2.HI.copy()
lo[1:3]=-np.radians(10); hi[1:3]=np.radians(10)
lo[0]=max(lo[0],-np.radians(60)); hi[0]=min(hi[0],np.radians(60))
hi[4]=min(hi[4],0.30)
zs=np.linspace(0.76,1.44,9)
for i,z in enumerate(zs):
    y0,y1=(-0.62,0.12) if i%2==0 else (0.12,-0.62)
    seed=np.array([0,0,0,-1.5,0.1,0,-0.3,0,0.3,0.])
    errs=[]; angs=[]; marg=[]; pzs=[]
    for y in np.linspace(y0,y1,20):
        uy,uz=y-YC,z-ZC; n=np.hypot(uy,uz)
        th=TH if n>0.05 else 0.0
        uy,uz=(uy/n,uz/n) if n>1e-6 else (0,0)
        a=np.array([np.cos(th),np.sin(th)*uy,np.sin(th)*uz])
        p=np.array([1.0,y,z])-a*D
        # stand height heuristic
        pz=float(np.clip(0.848-(1.44-z)/(1.44-0.76)*(0.848-0.695),0.695,0.85))
        q,e,ae=ik2.solve(p,pz,TOOL,seed,axis_t=a,roll_ref=(0,0,1),q_ref=seed,lo=lo,hi=hi,iters=150,w_roll=0.03,w_null=0.0)
        seed=q; errs.append(e); angs.append(ae); marg.append(ik2.margin(q,lo,hi)); pzs.append(pz)
    print(f"row{i} z{z:.3f} y{y0:+.2f}->{y1:+.2f} pz{pzs[0]:.3f}: err {max(errs)*1000:6.2f}mm ang {max(angs):5.2f} margin {min(marg):+.3f}")
