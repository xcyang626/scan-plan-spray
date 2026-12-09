import numpy as np, time
import ik

tool=np.array([0.,-0.075,-0.1162])
# tighten waist roll/pitch for safety, like the v2 task (roll/pitch +-10 deg = 0.1745)
for rp in (0.436, 0.25, 0.1745):
    lo=ik.LO.copy(); hi=ik.HI.copy(); lo[1]=-rp; hi[1]=rp; lo[2]=-rp; hi[2]=rp
    ik.LO, ik.HI = lo, hi
    for pz,z,y0,y1 in [(0.848,1.40,-0.52,0.045),(0.695,0.80,-0.52,0.045)]:
        q=np.array([0,0,0,-1.5,0,0,-0.3,0,0.4,0.]); out=[]; margins=[]; errs=[]
        t0=time.time()
        for y in np.linspace(y0,y1,16):
            b=ik.solve(np.array([0.57,y,z]),pz,tool,seed=q,axis_t=(1,0,0),n_seeds=3,reg=0.05)
            q=b[1]; out.append(q); margins.append(ik.margin(q)); errs.append(b[2]*1000)
        out=np.array(out); dq=np.abs(np.diff(out,axis=0))
        print(f"rp±{rp:.3f} pz{pz:.3f} z{z:.2f}: err {max(errs):5.1f}mm margin {min(margins):+.3f} maxdq {dq.max():.3f} "
              f"yaw {out[:,0].min():+.2f}..{out[:,0].max():+.2f} roll {out[:,1].min():+.2f}..{out[:,1].max():+.2f} "
              f"pitch {out[:,2].min():+.2f}..{out[:,2].max():+.2f} t{time.time()-t0:.0f}s")
        if max(errs)>5: print("   FAIL q0",np.round(out[0],2),"q-1",np.round(out[-1],2))
