import numpy as np, os
import mujoco
import tiangong3_kinematics as T3, ik2
SCENE="/home/xx/yxc/t3_spray_supermimic_fullbody_20261123/g1-wall-spray/models/tiangong3_mjcf/tiangong3_airbrush_scene_gun90.xml"
COLS=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
d=np.genfromtxt("out/colleague_base100_ik_deploy_20261202/colleague_base100_ik_T70_deploy_20261202/tiangong3_joint_trajectory_10.csv",delimiter=',',names=True)
q=np.column_stack([d[c] for c in COLS]); pz=d['stand_height_target_m']; t=d['time_s']
leg=T3.leg_ik(pz); qleg=leg['q']
q6=np.zeros((len(pz),6)); q6[:,0]=qleg[:,0]; q6[:,1]=qleg[:,1]; q6[:,3]=qleg[:,2]; q6[:,4]=qleg[:,3]
h=T3.leg_pelvis_h_fk(q6)
qpos=np.zeros((len(pz),38)); qpos[:,2]=h; qpos[:,3]=1.0
for off in (7,13):
    qpos[:,off]=qleg[:,0]; qpos[:,off+1]=qleg[:,1] if off==13 else -qleg[:,1]
    qpos[:,off+3]=qleg[:,2]; qpos[:,off+4]=qleg[:,3]
qpos[:,19:22]=q[:,0:3]; qpos[:,31:38]=q[:,3:10]; qpos[:,24:31]=np.array([0.10,0.40,-0.05,-0.60,0,0,0])
m=mujoco.MjModel.from_xml_path(SCENE); data=mujoco.MjData(m)
sid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,"nozzle_site")
print("nq",m.nq,"site",sid,"jnt",m.njnt)
for k in (385,1000,2000,3000,3885):
    data.qpos[:]=qpos[k]; mujoco.mj_forward(m,data)
    p=data.site_xpos[sid].copy(); R=data.site_xmat[sid].reshape(3,3); a=-R[:,2]
    pf,af,lat,_,_,_=ik2.fk_jac(q[k],pz[k],np.array([0.,-0.075,-0.1162]))
    print(f"k{k} t{t[k]:.2f} mj pos {p.round(4)} axis {a.round(4)} | fk pos {pf.round(4)} axis {af.round(4)} "
          f"| dp {(p-pf).round(4)} da {np.degrees(np.arccos(np.clip(a@af,-1,1))):.2f}deg")
