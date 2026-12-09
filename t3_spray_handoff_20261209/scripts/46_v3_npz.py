import numpy as np
import ik2
COLS=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
TOOL=np.array([0.,-0.075,-0.1162])
d=np.genfromtxt("out/ik_T70_v3/tiangong3_joint_trajectory_10.csv",delimiter=',',names=True)
q=np.column_stack([d[c] for c in COLS]); pz=d['stand_height_target_m']; t=d['time_s']
n_ap=385; n_sp=3501
z_rows=np.linspace(1.385,0.970,7)
ph=np.full(n_sp,-1,int); tid=np.full(n_sp,-1,int)
P=np.zeros((len(q),3)); A=np.zeros((len(q),3))
for k in range(len(q)):
    p,a,_,_,_,_=ik2.fk_jac(q[k],pz[k],TOOL); P[k]=p; A[k]=a
sp=P[n_ap:n_ap+n_sp]
for i in range(7):
    m=np.abs(sp[:,2]-z_rows[i])<0.0005
    ph[m]=i
# turn id: between row i end and row i+1 start
for i in range(6):
    a1=np.flatnonzero(ph==i)[-1]; b1=np.flatnonzero(ph==i+1)[0]
    tid[a1+1:b1]=i
np.savez("out/ik_T70_v3/ik_plan_v3.npz",t=t,q=q,pz=pz,P=P,A=A,phase=ph,turn_id=tid,spray_slice=np.array([n_ap,n_ap+n_sp]))
print("phases",[(i,int((ph==i).sum())) for i in range(7)],"turns",[(i,int(((ph==-1)&(tid==i)).sum())) for i in range(6)])
