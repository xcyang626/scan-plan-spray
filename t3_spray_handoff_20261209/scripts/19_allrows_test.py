import numpy as np, os, time
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162])
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745
lo[3:]+=0.0; hi[3:]-=0.0
mids=[593,1129,1616,2170,2650,3157,3652]
pzs=[0.848,0.836,0.798,0.771,0.745,0.707,0.695]
zs=[1.390-(1.390-0.965)/6*i for i in range(7)]
t0=time.time()
for i in range(7):
    qq=q[mids[i]].copy(); errs=[]; angs=[]; marg=[]; lats=[]
    for y in np.linspace(-0.49,-0.145,10):
        qq,e,ae=ik2.solve(np.array([0.57,y,zs[i]]),pzs[i],tool,qq,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=q[mids[i]],lo=lo,hi=hi,iters=150,w_null=0.0,w_roll=0.0)
        errs.append(e); angs.append(ae); marg.append(ik2.margin(qq,lo,hi)); lats.append(ik2.fk_jac(qq,pzs[i],tool)[2])
    lats=np.array(lats)
    print(f"row{i} z{zs[i]:.3f}: err {max(errs)*1000:5.2f}mm ang {max(angs):4.2f} margin {min(marg):+.3f} "
          f"lat x {lats[:,0].min():+.2f}..{lats[:,0].max():+.2f} y {lats[:,1].min():+.2f}..{lats[:,1].max():+.2f} z {lats[:,2].min():+.2f}..{lats[:,2].max():+.2f}")
print("time",time.time()-t0)
