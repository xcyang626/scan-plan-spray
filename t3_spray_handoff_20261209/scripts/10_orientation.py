import numpy as np, os, tiangong3_kinematics as T3
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]; t=d["time_s"]
tool=np.array([0.,-0.075,-0.1162])
wins=[(385,802),(922,1336),(1380,1853),(1965,2376),(2412,2888),(2929,3385),(3423,3881)]
for i,(a,b) in enumerate(wins):
    mid=(a+b)//2
    p,R=T3.fk_end(T3.WAIST+T3.ARM_R,q[mid],pelvis_z=ph[mid])
    print(f"row{i} t{t[mid]:.1f} pz {ph[a:b+1].mean():.3f} | wrist x axis {np.round(R[:,0],2)} y {np.round(R[:,1],2)} z {np.round(R[:,2],2)}")
print("pz at row mids:",[round(float(ph[(a+b)//2]),3) for a,b in wins])
# exact airbrush row start/end y
for i,(a,b) in enumerate(wins):
    P=np.array([T3.fk_end(T3.WAIST+T3.ARM_R,q[k],pelvis_z=ph[k])[0]+T3.fk_end(T3.WAIST+T3.ARM_R,q[k],pelvis_z=ph[k])[1]@tool for k in range(a,b+1)])
    print(f"row{i}: y {P[0,1]:+.3f}->{P[-1,1]:+.3f} z {P[0,2]:.3f}->{P[-1,2]:.3f} x {P[:,0].mean():.3f} t {t[a]:.2f}-{t[b]:.2f}")
