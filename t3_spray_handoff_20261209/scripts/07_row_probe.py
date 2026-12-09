import numpy as np, os, time
import ik

tool=np.array([0.,-0.075,-0.1162])  # airbrush
seed=np.array([0.0,0.0,0.0,-1.5,0.0,0.0,-0.3,0.0,0.4,0.0])
for pz,z,y0,y1 in [(0.848,1.40,-0.52,0.045),(0.695,0.80,-0.52,0.045),(0.775,1.10,-0.52,0.045)]:
    q=seed.copy(); out=[]; margins=[]; errs=[]
    t0=time.time()
    for y in np.linspace(y0,y1,20):
        b=ik.solve(np.array([0.57,y,z]),pz,tool,seed=q,axis_t=(1,0,0),n_seeds=2,reg=0.05)
        q=b[1]; out.append(q); margins.append(ik.margin(q)); errs.append(b[2]*1000)
    out=np.array(out)
    dq=np.abs(np.diff(out,axis=0))
    print(f"pz{pz:.3f} z{z:.2f}: max err {max(errs):.2f}mm margin min {min(margins):+.3f} "
          f"max dq/step(5.7cm) {dq.max():.3f} rad; q0 yaw {out[0,0]:+.2f}->{out[-1,0]:+.2f} "
          f"elbow {out[:,6].min():+.2f}..{out[:,6].max():+.2f} shoulder_pitch {out[:,3].min():+.2f}..{out[:,3].max():+.2f} t{time.time()-t0:.0f}s")
    print("  q first",np.round(out[0],2)); print("  q last ",np.round(out[-1],2))
