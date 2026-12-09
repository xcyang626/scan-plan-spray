import numpy as np, os, tiangong3_kinematics as T3
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]; t=d["time_s"]
offs={"urdf":np.array(T3.NOZZLE_OFFSET),
      "oldgun":np.array([-0.075,0.0,-0.1162]),
      "airbrush":np.array([0.0,-0.075,-0.1162])}
wins=[(385,802),(922,1336),(1380,1853),(1965,2376),(2412,2888),(2929,3385),(3423,3881)]
for name,o in offs.items():
    P=np.zeros((len(q),3)); A=np.zeros((len(q),3))
    for i in range(len(q)):
        p,R=T3.fk_end(T3.WAIST+T3.ARM_R,q[i],pelvis_z=ph[i]); P[i]=p+R@o; A[i]=R@np.array(T3.NOZZLE_AXIS)
    print(f"== {name} offset {o}")
    print(f"  y {P[:,1].min():+.3f}..{P[:,1].max():+.3f} span {np.ptp(P[:,1]):.3f}; z {P[:,2].min():.3f}..{P[:,2].max():.3f} span {np.ptp(P[:,2]):.3f}; x {P[:,0].min():.3f}..{P[:,0].max():.3f}")
    zs=[]
    for a,b in wins:
        s=slice(a,b+1); c=np.polyfit(P[s,1],P[s,2],1)
        zs.append(np.median(P[s,2]))
        print(f"   row z {np.median(P[s,2]):.3f} (range {P[s,2].min():.3f}..{P[s,2].max():.3f}) ylen {np.ptp(P[s,1]):.3f} slope {c[0]*1000:+.0f}mm/m x {P[s,0].mean():.3f} ang {np.degrees(np.arccos(np.clip(A[s,0],-1,1))).mean():.1f}")
    print("   row pitch:",np.round(np.diff(zs),3))
