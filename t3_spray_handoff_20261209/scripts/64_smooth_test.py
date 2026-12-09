import numpy as np
from scipy.signal import savgol_filter
import ik2
COLS=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
TOOL=np.array([0.,-0.075,-0.1162])
d=np.genfromtxt("out/ik_wide_v1/tiangong3_joint_trajectory_10.csv",delimiter=',',names=True)
q=np.column_stack([d[c] for c in COLS]); pz=d['stand_height_target_m']; t=d['time_s']
z=np.load("out/ik_wide_v1/wide_plan.npz"); n_ap=int(z['spray_slice'][0]); n_sp=int(z['spray_slice'][1]-z['spray_slice'][0])
ph=z['phase']; wall=z['wall']; axis=z['axis']
tgt=wall-axis*0.43
for win in (7,11,15,21):
    qs=q.copy()
    qs[n_ap:n_ap+n_sp]=savgol_filter(q[n_ap:n_ap+n_sp],win,3,axis=0,mode="interp")
    dq=np.diff(qs,axis=0); d2=np.diff(qs,2,axis=0)
    vmax=np.abs(dq).max()*50; amax=np.abs(d2).max()*50**2
    P=np.zeros((len(qs),3)); A=np.zeros((len(qs),3))
    for k in range(n_ap,n_ap+n_sp):
        p,a,_,_,_,_=ik2.fk_jac(qs[k],pz[k],TOOL); P[k]=p; A[k]=a
    m=ph>=0
    ep=np.linalg.norm(P[n_ap:n_ap+n_sp][m]-tgt[m],axis=1)
    ea=np.degrees(np.arccos(np.clip(np.sum(A[n_ap:n_ap+n_sp][m]*axis[m],1),-1,1)))
    print(f"win{win}: vmax {vmax:.3f} amax {amax:.2f} row err {ep.max()*1000:.2f}mm axis {ea.max():.2f}deg")
