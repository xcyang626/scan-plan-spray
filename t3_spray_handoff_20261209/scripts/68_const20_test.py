import numpy as np
import ik2
D=0.43; TH=np.radians(20.0); YC,ZC=-0.25,1.10
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-np.radians(10); hi[1:3]=np.radians(10)
lo[3:]+=0.01; hi[3:]-=0.01; hi[4]=0.30
TOOL=np.array([0.,-0.075,-0.1162])
for z in (1.185,1.10,1.015):
    pz=0.848-(1.44-z)/0.68*(0.848-0.695)
    for mode in ("ramp","const"):
        seed=np.array([0,0,0,-1.5,0.1,0,-0.3,0,0.3,0.])
        errs=[]; dqs=[]; qs=[]
        for y in np.linspace(0.12,-0.62,300):
            uy,uz=y-YC,z-ZC; r=np.hypot(uy,uz)
            if r<1e-9: uy,uz=0,-1
            else: uy,uz=uy/r,uz/r
            th=TH*min(1,r/0.08) if mode=="ramp" else TH
            a=np.array([np.cos(th),np.sin(th)*uy,np.sin(th)*uz])
            p=np.array([1.0,y,z])-a*D
            q,e,ae=ik2.solve(p,pz,TOOL,seed,axis_t=a,roll_ref=(0,0,1),q_ref=seed,lo=lo,hi=hi,iters=150,w_roll=0.05,w_null=0.0)
            errs.append(e); dqs.append(np.abs(q-seed).max()); qs.append(q); seed=q
        qs=np.array(qs); dqs=np.array(dqs); k=int(np.argmax(dqs)); j=int(np.argmax(np.abs(qs[k+1]-qs[k])))
        print(f"z{z} {mode}: err {max(errs)*1000:6.2f}mm maxstep {dqs.max():.4f} ({dqs.max()*50:5.2f} rad/s) at joint{j} wrr {qs[:,9].min():+.2f}..{qs[:,9].max():+.2f}")
