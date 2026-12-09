import numpy as np, os, glob, json, tiangong3_kinematics as T3
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
root=os.environ['ROOT']
o=np.array([-0.075,0.0,-0.1162])
for csv in sorted(glob.glob(root+'/*deploy_2026*/tiangong3_joint_trajectory_10.csv')):
    d=np.genfromtxt(csv,delimiter=',',names=True); q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]; t=d["time_s"]
    P=np.zeros((len(q),3))
    for i in range(len(q)):
        p,R=T3.fk_end(T3.WAIST+T3.ARM_R,q[i],pelvis_z=ph[i]); P[i]=p+R@o
    v=np.linalg.norm(np.gradient(P,t,axis=0),axis=1)
    # passes: |vy|>1cm/s contiguous
    mv=np.abs(np.gradient(P[:,1],t))>0.005
    edges=np.flatnonzero(np.diff(mv.astype(int))!=0)+1; segs=np.split(np.arange(len(q)),edges)
    segs=[s for s in segs if len(s)>100 and mv[s[0]]]
    zs=[float(np.median(P[s,2])) for s in segs]; yl=[float(np.ptp(P[s,1])) for s in segs]
    print(os.path.basename(os.path.dirname(csv)))
    print(f"  T={t[-1]:.0f}s N={len(q)} passes={len(segs)} z {P[:,2].min():.3f}..{P[:,2].max():.3f} span {np.ptp(P[:,2]):.3f} | y span {np.ptp(P[:,1]):.3f} | x {P[:,0].min():.3f}..{P[:,0].max():.3f}")
    print(f"  pass z={np.round(zs,3)} pitch={np.round(np.diff(zs),3)} ylen={np.round(yl,3)}")
