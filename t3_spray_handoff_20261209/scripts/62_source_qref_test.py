import numpy as np, os
import ik2
from importlib import util
sp=util.spec_from_file_location("g","scripts/52_generate_wide.py"); g=util.module_from_spec(sp); sp.loader.exec_module(g)
COLS=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
d=np.genfromtxt("/home/xx/yxc/colleague_inspect_20261202/colleague_base100_deploy_20261126/colleague_base100_s10_T70_deploy_20261126/tiangong3_joint_trajectory_10.csv",delimiter=',',names=True)
src=np.column_stack([d[c] for c in COLS])
D=0.43; TH=np.radians(30.0)
z=1.015; pz=0.752; y0,y1=0.12,-0.62
names=["wy","wr","wp","sp","sr","sy","ep","ey","wpr","wrr"]
for wnull in (0.05,0.15,0.3):
    lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-np.radians(10); hi[1:3]=np.radians(10)
    lo[3:]+=0.01; hi[3:]-=0.01; hi[4]=0.30
    seed=src[3157].copy()
    errs=[]; dqs=[]; qs=[]; marg=[]
    for y in np.linspace(y0,y1,300):
        a,th=g.wall_axis(y,z,TH); p=np.array([1.0,y,z])-a*D
        q,e,ae=ik2.solve(p,pz,g.TOOL,seed,axis_t=a,roll_ref=(0,0,1),q_ref=src[3157],lo=lo,hi=hi,iters=150,w_roll=0.05,w_null=wnull)
        errs.append(e); dqs.append(np.abs(q-seed).max()); qs.append(q); marg.append(ik2.margin(q,lo,hi)); seed=q
    qs=np.array(qs); dqs=np.array(dqs); k=int(np.argmax(dqs)); j=int(np.argmax(np.abs(qs[k+1]-qs[k])))
    print(f"src-qref wn{wnull}: err {max(errs)*1000:6.2f}mm maxstep {dqs.max():.4f} ({dqs.max()*50:5.2f} rad/s) at {names[j]} "
          f"wrr {qs[:,9].min():+.2f}..{qs[:,9].max():+.2f} yaw {qs[:,0].min():+.2f}..{qs[:,0].max():+.2f} margin {min(marg):+.3f}")
