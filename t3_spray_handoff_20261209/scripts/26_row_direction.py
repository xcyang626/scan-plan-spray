import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162])
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745; hi[4]=0.25
a,b=922,1336
ys=np.array([ik2.fk_jac(q[k],ph[k],tool)[0][1] for k in range(a,b+1)]); qs=q[a:b+1]
o=np.argsort(ys); ys=ys[o]; qs=qs[o]; _,ui=np.unique(ys,return_index=True); ys=ys[ui]; qs=qs[ui]
z=1.316; pz=0.836; x=0.595
for direction in ("hi2lo","lo2hi"):
    yy=np.linspace(-0.14,-0.49,350) if direction=="hi2lo" else np.linspace(-0.49,-0.14,350)
    seed=q[a].copy() if direction=="hi2lo" else q[b].copy()
    for wref in (0.0,0.2,0.5):
        out=[]; errs=[]; seed0=seed.copy()
        for y in yy:
            qref=np.array([np.interp(y,ys,qs[:,j]) for j in range(10)])
            qk,e,ae=ik2.solve(np.array([x,y,z]),pz,tool,seed,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=qref,lo=lo,hi=hi,iters=150,w_roll=0.05,w_null=0.0,w_ref=wref)
            out.append(qk); errs.append(e); seed=qk
        out=np.array(out); dd=np.abs(np.diff(out,axis=0)).max(1)
        k=int(np.argmax(dd))
        print(f"{direction} wref{wref}: maxstep {dd.max():.4f} at {k} (y{yy[k]:+.3f}) err {max(errs)*1000:.2f}mm "
              f"firststep {np.abs(out[0]-seed0).max():.3f} sr {out[:,4].min():+.2f}..{out[:,4].max():+.2f}")
