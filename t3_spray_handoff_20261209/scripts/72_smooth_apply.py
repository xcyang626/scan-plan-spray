# -*- coding: utf-8 -*-
"""Light zero-phase smoothing of the final held CSV + row/path verification."""
import argparse, json
import numpy as np
from scipy.signal import savgol_filter
import ik2
COLS=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
TOOL=np.array([-0.075,0.,-0.14]); D=0.43
ap=argparse.ArgumentParser()
ap.add_argument("--csv",required=True); ap.add_argument("--npz",required=True)
ap.add_argument("--timing",required=True); ap.add_argument("--out",required=True)
ap.add_argument("--window",type=int,default=7); ap.add_argument("--poly",type=int,default=3)
ap.add_argument("--start-frames",type=int,default=100); ap.add_argument("--ap-frames",type=int,default=385)
a=ap.parse_args()
d=np.genfromtxt(a.csv,delimiter=',',names=True)
q=np.column_stack([d[c] for c in COLS]); pz=d['stand_height_target_m']; t=d['time_s']
qs=q.copy()
if a.window>=5:
    qs=savgol_filter(q,a.window,a.poly,axis=0,mode="interp")
d2=np.abs(np.diff(qs,2,axis=0)).max()*2500; vmax=np.abs(np.diff(qs,axis=0)).max()*50
# verify rows against the 52 target
z=np.load(a.npz); wall=z['wall']; axp=z['axis']; ph=z['phase']
ROWS=int(ph.max())+1
turn_n=int((ph==-1).sum()//(ROWS-1)) if ROWS>1 else 0
n0=[int((ph==i).sum()) for i in range(ROWS)]; rows=[np.flatnonzero(ph==i) for i in range(ROWS)]
tim=json.load(open(a.timing)); n1=[int(round(T*50))+1 for T in tim['row_times_s']]
assert len(n1)==ROWS, (len(n1),ROWS)
n_sp=sum(n1)+(ROWS-1)*turn_n; spray0=a.start_frames+a.ap_frames
errs=[]; angs=[]
for i in range(ROWS):
    base=spray0+sum(n1[:i])+turn_n*i
    for j in range(n1[i]):
        u=j/(n1[i]-1); k=int(round(u*(n0[i]-1)))
        aa=axp[rows[i][k]]; pn=wall[rows[i][k]]-aa*D
        kk=base+j; p,ax,_,_,_,_=ik2.fk_jac(qs[kk],pz[kk],TOOL)
        errs.append(np.linalg.norm(p-pn)); angs.append(np.degrees(np.arccos(np.clip(ax@aa,-1,1))))
print(f"window {a.window}: amax {d2:.2f} rad/s2 vmax {vmax:.3f} rad/s rowerr max {max(errs)*1000:.2f}mm mean {np.mean(errs)*1000:.3f} axis max {max(angs):.2f}deg")
with open(a.out,"w",encoding="utf-8",newline="") as f:
    f.write("time_s,stand_height_target_m,"+",".join(COLS)+"\n")
    for k in range(len(qs)):
        f.write(f"{t[k]:.6f},{pz[k]:.6f},"+",".join(f"{v:.6f}" for v in qs[k])+"\n")
print("out",a.out)
