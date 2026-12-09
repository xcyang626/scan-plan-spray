import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162])
names=["wy","wr","wp","sp","sr","sy","ep","ey","wpr","wrr"]
target=np.array([0.57,-0.29,1.177]); pz=0.771; seed=q[2170].copy()
for rp in (0.436,0.1745):
    for roll in (None,(0,0,1)):
        lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-rp; hi[1:3]=rp
        qq,e,ae=ik2.solve(target,pz,tool,seed,axis_t=(1,0,0),roll_ref=roll,q_ref=seed,lo=lo,hi=hi,iters=200,w_null=0.0)
        m=np.minimum(qq-lo,hi-qq)
        print(f"rp{rp} roll{roll}: err {e*1000:.2f}mm ang {ae:.2f} | q {np.round(qq,3)} | margin {m.min():+.3f} at {names[int(np.argmin(m))]}")
        print("   seed nozzle",np.round(ik2.fk_jac(seed,pz,tool)[0],3),"target",target)
