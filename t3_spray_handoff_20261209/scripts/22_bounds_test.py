import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols])
tool=np.array([0.,-0.075,-0.1162]); names=["wy","wr","wp","sp","sr","sy","ep","ey","wpr","wrr"]
mids=[593,1129,1616,2170,2650,3157,3652]
pzs=[0.848,0.836,0.798,0.771,0.745,0.707,0.695]
zs=[1.390-(1.390-0.965)/6*i for i in range(7)]
for rp,sr_hi in [(0.1745,0.30),(0.10,0.30),(0.1745,0.25),(0.262,0.30)]:
    lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-rp; hi[1:3]=rp; hi[4]=sr_hi
    print(f"== rp±{rp:.3f} sr_hi {sr_hi}")
    for i in range(7):
        qq=q[mids[i]].copy(); errs=[]; marg=[]; lats=[]
        for y in np.linspace(-0.49,-0.145,10):
            qq,e,ae=ik2.solve(np.array([0.60,y,zs[i]]),pzs[i],tool,qq,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=q[mids[i]],lo=lo,hi=hi,iters=200,w_null=0.0,w_roll=0.05)
            errs.append(e); marg.append(ik2.margin(qq,lo,hi)); lats.append(ik2.fk_jac(qq,pzs[i],tool)[2])
        lats=np.array(lats)
        print(f" row{i}: err {max(errs)*1000:5.2f}mm margin {min(marg):+.3f} sr {qq[4]:+.2f} wp {qq[2]:+.2f} lat_z {lats[:,2].min():+.2f}")
