import numpy as np, os, time
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162])
i=600
p,a,lat,J,Jl,R=ik2.fk_jac(q[i],ph[i],tool)
print("fk check",np.round(p,4),np.round(a,3),"lat",np.round(lat,3))
t0=time.time(); qs,e,ae=ik2.solve(p,ph[i],tool,q[i],axis_t=a,roll_ref=(0,0,1),q_ref=q[i]); dt=time.time()-t0
print(f"recover: err {e*1000:.3f}mm axis {ae:.4f}deg qdiff {np.abs(qs-q[i]).max():.4f} t {dt*1000:.0f}ms")
# row continuity actual envelope
seed=np.array([0,0,0,-1.5,0,0,-0.3,0,0.4,0.])
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745
for pz,z in [(0.848,1.390),(0.695,0.965)]:
    qq=seed.copy(); errs=[]; angs=[]; marg=[]; t0=time.time()
    for y in np.linspace(-0.49,-0.145,12):
        qq,e,ae=ik2.solve(np.array([0.57,y,z]),pz,tool,qq,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=qq,lo=lo,hi=hi,iters=40)
        errs.append(e); angs.append(ae); marg.append(ik2.margin(qq,lo,hi))
    print(f"pz{pz:.3f} z{z:.2f}: err {max(errs)*1000:.3f}mm ang {max(angs):.4f}deg margin {min(marg):+.3f} t{(time.time()-t0)*1000/12:.0f}ms/pt")
