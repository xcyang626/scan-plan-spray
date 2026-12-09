import numpy as np, json
from scipy.signal import savgol_filter
import ik2
COLS=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
TOOL=np.array([-0.075,0.,-0.1162]); D=0.43
d=np.genfromtxt("out/ik_wide_og_hold/tiangong3_joint_trajectory_10.csv",delimiter=',',names=True)
q=np.column_stack([d[c] for c in COLS]); pz=d['stand_height_target_m']
z=np.load("out/ik_wide_og_v1/wide_plan.npz")
wall=z['wall']; axp=z['axis']; ph=z['phase']
n0=[int((ph==i).sum()) for i in range(9)]
rows=[np.flatnonzero(ph==i) for i in range(9)]
tim=json.load(open("out/ik_wide_og_v2/timing.json"))
n1=[int(round(T*50))+1 for T in tim['row_times_s']]
n_sp=sum(n1)+400
print("held spray",n_sp,"52 spray",len(ph))
spray0=100+385
# build target
tgt=np.zeros((n_sp,3)); tax=np.zeros((n_sp,3)); isrow=np.zeros(n_sp,bool); idx=0
for i in range(9):
    for j in range(n1[i]):
        u=j/(n1[i]-1); k=int(round(u*(n0[i]-1)))
        aa=axp[rows[i][k]]; tgt[idx]=wall[rows[i][k]]-aa*D; tax[idx]=aa; isrow[idx]=True; idx+=1
    if i<8: idx+=50
print("target built",idx,"rows",isrow.sum())
for win in (0,7,11,15,21):
    qs=q.copy()
    if win>=5: qs=savgol_filter(q,win,3,axis=0,mode="interp")
    d2=np.diff(qs,2,axis=0); amax=float(np.abs(d2).max()*2500); vmax=float(np.abs(np.diff(qs,axis=0)).max()*50)
    P=np.zeros((n_sp,3)); A=np.zeros((n_sp,3))
    for k in range(n_sp):
        p,a,_,_,_,_=ik2.fk_jac(qs[spray0+k],pz[spray0+k],TOOL); P[k]=p; A[k]=a
    err=np.linalg.norm(P-tgt,axis=1)*1000
    ang=np.degrees(np.arccos(np.clip(np.sum(A*tax,1),-1,1)))
    print(f"win{win:2d}: amax {amax:6.2f} vmax {vmax:.3f} rowerr max {err[isrow].max():.2f}mm mean {err[isrow].mean():.3f} axis {ang[isrow].max():.2f}deg")
