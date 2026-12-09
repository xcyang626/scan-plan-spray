import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols])
tool=np.array([0.,-0.075,-0.1162]); names=["wy","wr","wp","sp","sr","sy","ep","ey","wpr","wrr"]
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745
mids=[593,1129,1616,2170,2650,3157,3652]
pzs=[0.848,0.836,0.798,0.771,0.745,0.707,0.695]
zs=[1.390-(1.390-0.965)/6*i for i in range(7)]
for i in range(7):
    qq=q[mids[i]].copy(); ms=[]
    for y in np.linspace(-0.49,-0.145,10):
        qq,e,ae=ik2.solve(np.array([0.60,y,zs[i]]),pzs[i],tool,qq,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=q[mids[i]],lo=lo,hi=hi,iters=200,w_null=0.0,w_roll=0.05)
        ms.append(np.minimum(qq-lo,hi-qq))
    ms=np.array(ms); k=np.unravel_index(np.argmin(ms),ms.shape)
    print(f"row{i}: min margin {ms.min():+.3f} at {names[k[1]]} | q range wy {qq[0]:+.2f} wr {qq[1]:+.2f} wp {qq[2]:+.2f} sp {qq[3]:+.2f} sr {qq[4]:+.2f} sy {qq[5]:+.2f} ep {qq[6]:+.2f} ey {qq[7]:+.2f} wpr {qq[8]:+.2f} wrr {qq[9]:+.2f}")
