import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162])
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745; hi[4]=0.25
a,b=922,1336
z=1.316; pz=0.836; x=0.595; n=350
yy=np.linspace(-0.14,-0.49,n)
src_idx=np.linspace(a,b,n).astype(int)
for wref in (0.0,0.05,0.15):
    out=[]; errs=[]; prev=None
    for k,y in enumerate(yy):
        seed=q[src_idx[k]].copy() if prev is None else prev
        qk,e,ae=ik2.solve(np.array([x,y,z]),pz,tool,seed,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=q[src_idx[k]],lo=lo,hi=hi,iters=100,w_roll=0.05,w_null=0.0,w_ref=wref)
        out.append(qk); errs.append(e); prev=qk
    out=np.array(out); dd=np.abs(np.diff(out,axis=0)).max(1); k=int(np.argmax(dd))
    print(f"wref{wref}: maxstep {dd.max():.4f} ({dd.max()*50:.2f} rad/s) at {k} y{yy[k]:+.3f}; err {max(errs)*1000:.2f}mm; "
          f"q-src max {np.abs(out-q[src_idx]).max():.3f}; sr {out[:,4].min():+.2f}..{out[:,4].max():+.2f}")
