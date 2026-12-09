import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162])
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745; hi[4]=0.25
# deployed row1
a,b=922,1336
ys=np.array([ik2.fk_jac(q[k],ph[k],tool)[0][1] for k in range(a,b+1)])
qs=q[a:b+1]
o=np.argsort(ys); ys=ys[o]; qs=qs[o]
# unique y
_,ui=np.unique(ys,return_index=True); ys=ys[ui]; qs=qs[ui]
z=1.316; pz=0.836; x=0.595
yy=np.linspace(-0.49,-0.14,60)
for wref in (0.0,0.1,0.3,0.6):
    seed=qs[0].copy(); errs=[]; dqs=[]; qout=[]
    for y in yy:
        qref=np.array([np.interp(y,ys,qs[:,j]) for j in range(10)])
        qk,e,ae=ik2.solve(np.array([x,y,z]),pz,tool,seed,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=qref,lo=lo,hi=hi,iters=150,w_roll=0.05,w_null=0.0,w_ref=wref)
        errs.append(e); qout.append(qk); dqs.append(np.abs(qk-seed).max()); seed=qk
    qout=np.array(qout)
    print(f"wref {wref}: err max {max(errs)*1000:.2f}mm  max step {max(dqs):.4f} rad ({max(dqs)*50:.2f} rad/s)  "
          f"q range wy {qout[:,0].min():+.2f}..{qout[:,0].max():+.2f} sr {qout[:,4].min():+.2f}..{qout[:,4].max():+.2f} wpr {qout[:,8].min():+.2f}..{qout[:,8].max():+.2f}")
