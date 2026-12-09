import numpy as np, json, os
import tiangong3_kinematics as T3, ik2
COLS=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
TOOL=np.array([0.,-0.075,-0.1162])
d=np.genfromtxt("out/ik_T70_v3/tiangong3_joint_trajectory_10.csv",delimiter=',',names=True)
q=np.column_stack([d[c] for c in COLS]); pz=d['stand_height_target_m']; t=d['time_s']
n_ap=385; n_sp=3501
z_rows=np.linspace(1.385,0.970,7); x_rows=np.linspace(0.590,0.615,7)
P=np.zeros((len(q),3)); A=np.zeros((len(q),3))
for k in range(len(q)):
    p,a,_,_,_,_=ik2.fk_jac(q[k],pz[k],TOOL); P[k]=p; A[k]=a
# rows from the spray window: segment by |vy|>0 and z
sl=slice(n_ap,n_ap+n_sp); sp=P[sl]; asp=A[sl]; ts=t[sl]
# identify rows by nearest z and moving
rows=[]; errs=[]; zptps=[]; xptps=[]; yspans=[]; axmax=[]; row_times=[]; row_speeds=[]
for i in range(7):
    m=np.abs(sp[:,2]-z_rows[i])<0.0005
    # contiguous moving frames
    idx=np.flatnonzero(m)
    if len(idx)==0: continue
    # split into segments, take the longest
    splits=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
    seg=max(splits,key=len)
    err=np.sqrt((sp[seg,0]-x_rows[i])**2+(sp[seg,2]-z_rows[i])**2)
    rows.append(dict(i=i,z=float(z_rows[i]),y0=float(sp[seg,1].min()),y1=float(sp[seg,1].max()),
                     x=float(x_rows[i]),pos_err_max_mm=float(err.max()*1000),
                     z_dev_mm=float(np.ptp(sp[seg,2])*1000),x_dev_mm=float(np.ptp(sp[seg,0])*1000),
                     axis_max_deg=float(np.degrees(np.arccos(np.clip(asp[seg,0],-1,1))).max()),
                     stand_height=float(pz[sl][seg[0]]), frames=int(len(seg))))
    row_times.append(len(seg)/50.0); row_speeds.append(0.35/(len(seg)/50.0)*100)
    errs.append(err.max()); zptps.append(np.ptp(sp[seg,2])); xptps.append(np.ptp(sp[seg,0]))
    yspans.append(np.ptp(sp[seg,1])); axmax.append(rows[-1]['axis_max_deg'])
dq=np.diff(q,axis=0); d2=np.diff(q,2,axis=0)
rep=dict(frames=len(q),duration_s=float(t[-1]),spray_window_s=[7.7,77.7],
         path=dict(max_pos_err_mm=float(max(errs)*1000),mean_pos_err_mm=float(np.mean(errs)*1000),
                   max_axis_deg=float(max(axmax))),
         joints=dict(vmax_rad_s=float(np.abs(dq).max()*50),amax_rad_s2=float(np.abs(d2).max()*50**2),
                     q_min=q.min(0).tolist(),q_max=q.max(0).tolist()),
         rows=rows, row_times_s=row_times, row_speeds_cm_s=row_speeds,
         start_pose=q[0].tolist(),end_pose=q[-1].tolist())
json.dump(rep,open("out/ik_T70_v3/validation.json","w"),indent=1)
print(json.dumps({k:rep[k] for k in ("frames","duration_s","path","joints","row_times_s","row_speeds_cm_s")},indent=1))
for r in rows: print(r)
