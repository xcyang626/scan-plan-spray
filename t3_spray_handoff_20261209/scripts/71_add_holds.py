# -*- coding: utf-8 -*-
"""Add explicit start settle / pre-retract / end holds to a wide CSV."""
import argparse, json, os
import numpy as np
COLS=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
RATE=50.0
ap=argparse.ArgumentParser()
ap.add_argument("--csv",required=True); ap.add_argument("--timing",required=True)
ap.add_argument("--out-dir",required=True)
ap.add_argument("--start-hold",type=float,default=2.0)
ap.add_argument("--pre-hold",type=float,default=1.0)
ap.add_argument("--end-hold",type=float,default=8.0)
ap.add_argument("--fold-stand",type=float,default=0.85,
                help="stand height of the folded hold pose (0.99 = standing start)")
ap.add_argument("--match-velocity",action="store_true",
                help="rebuild approach/retract with Hermite end/start velocity "
                     "matching the first/last spray row (no start speed step)")
ap.add_argument("--match-frac",type=float,default=1.0,
                help="fraction of the row velocity matched at the junctions")
a=ap.parse_args()
d=np.genfromtxt(a.csv,delimiter=',',names=True)
q=np.column_stack([d[c] for c in COLS]); pz=d['stand_height_target_m']
tim=json.load(open(a.timing))
n_ap=385; n_sp=int(round(tim['spray_s']*RATE))+1; n_retr=365
q_ap=q[:n_ap]; pz_ap=pz[:n_ap]
q_sp=q[n_ap:n_ap+n_sp]; pz_sp=pz[n_ap:n_ap+n_sp]
q_retr=q[n_ap+n_sp:n_ap+n_sp+n_retr]; pz_retr=pz[n_ap+n_sp:n_ap+n_sp+n_retr]
fold=np.array([0,0,0,0.35,-0.18,0,-0.87,0,0,0.])
if a.match_velocity:
    def ss(x):
        x=np.clip(x,0.,1.); return 10*x**3-15*x**4+6*x**5
    # approach: fold -> q_sp[0] with end velocity = first row's velocity
    T=n_ap/RATE
    m1=(q_sp[1]-q_sp[0])*RATE*a.match_frac*T
    for k in range(n_ap):
        u=(k+0.5)/n_ap
        B0=1-10*u**3+15*u**4-6*u**5
        B1=10*u**3-15*u**4+6*u**5
        Bm=-4*u**3+7*u**4-3*u**5
        q_ap[k]=fold*B0 + q_sp[0]*B1 + m1*Bm
        pz_ap[k]=a.fold_stand+(pz_sp[0]-a.fold_stand)*ss(u)
    # retract: q_sp[-1] -> fold with start velocity = last row's velocity
    T=n_retr/RATE
    m0=(q_sp[-1]-q_sp[-2])*RATE*a.match_frac*T
    for k in range(n_retr):
        u=(k+0.5)/n_retr
        B0=1-10*u**3+15*u**4-6*u**5
        B1=10*u**3-15*u**4+6*u**5
        Bm0=u-6*u**3+8*u**4-3*u**5
        q_retr[k]=q_sp[-1]*B0 + fold*B1 + m0*Bm0
        pz_retr[k]=pz_sp[-1]+(a.fold_stand-pz_sp[-1])*ss(u)
    over=max(np.abs(q_ap-fold).max(),np.abs(q_ap).max())
    print(f"[match] approach/retract velocity-matched frac {a.match_frac}; "
          f"max |q_ap| {np.abs(q_ap).max():.3f} rad")
ns=int(round(a.start_hold*RATE)); npre=int(round(a.pre_hold*RATE)); ne=int(round(a.end_hold*RATE))
qs=np.tile(fold,(ns,1)); pzs=np.full(ns,a.fold_stand)
qpre=np.tile(q_sp[-1],(npre,1)); pzpre=np.full(npre,pz_sp[-1])
qe=np.tile(fold,(ne,1)); pze=np.full(ne,a.fold_stand)
q_out=np.vstack([qs,q_ap,q_sp,qpre,q_retr,qe]); pz_out=np.concatenate([pzs,pz_ap,pz_sp,pzpre,pz_retr,pze])
t_out=np.arange(len(q_out))/RATE
os.makedirs(a.out_dir,exist_ok=True)
csv=os.path.join(a.out_dir,"tiangong3_joint_trajectory_10.csv")
with open(csv,"w",encoding="utf-8",newline="") as f:
    f.write("time_s,stand_height_target_m,"+",".join(COLS)+"\n")
    for k in range(len(q_out)):
        f.write(f"{t_out[k]:.6f},{pz_out[k]:.6f},"+",".join(f"{v:.6f}" for v in q_out[k])+"\n")
on=(ns+n_ap)/RATE; off=on+(n_sp-1)/RATE
rep=dict(tim); rep.update(frames=len(q_out),duration_s=float(t_out[-1]),
    spray_window_s=[on,off],spray_s=(n_sp-1)/RATE,
    start_hold_s=a.start_hold,pre_retract_hold_s=a.pre_hold,end_hold_s=a.end_hold)
dq=np.diff(q_out,axis=0); d2=np.diff(q_out,2,axis=0)
rep['vmax']=float(np.abs(dq).max()*RATE); rep['amax']=float(np.abs(d2).max()*RATE**2)
json.dump(rep,open(os.path.join(a.out_dir,"timing.json"),"w"),indent=1)
print("spray",on,off,"duration",t_out[-1],"frames",len(q_out),"vmax",rep['vmax'],"amax",rep['amax'])
print("out",csv)
