import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162]); i=600; pz=ph[i]; q0=q[i]
p,a,lat,J,Jl,R=ik2.fk_jac(q0,pz,tool)
h=1e-6
for k in range(10):
    dq=np.zeros(10); dq[k]=h
    p2,a2,lat2,_,_,_=ik2.fk_jac(q0+dq,pz,tool)
    v=np.cross(a,a2); s=np.linalg.norm(v); ang=np.arctan2(s,np.dot(a,a2))
    rv=(v*(ang/s) if s>1e-12 else np.zeros(3))/h
    print(k,"Jaxis",np.round(J[3:,k],4),"num",np.round(rv,4),"| Jl",round(Jl[k],4),"num",round(np.dot(np.cross(lat,lat2),a)/h,4))
