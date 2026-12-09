import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162])
i=600; pz=ph[i]; q0=q[i]
p,a,lat,J,Jl,R=ik2.fk_jac(q0,pz,tool)
# numeric
h=1e-6; Jn=np.zeros((6,10)); Jln=np.zeros(10)
for k in range(10):
    dq=np.zeros(10); dq[k]=h
    p2,a2,lat2,_,_,_=ik2.fk_jac(q0+dq,pz,tool)
    Jn[:3,k]=(p2-p)/h
    # rotation vector a->a2 per rad
    v=np.cross(a,a2); s=np.linalg.norm(v); ang=np.arctan2(s,np.dot(a,a2))
    Jn[3:,k]=(v*(ang/s) if s>1e-12 else np.zeros(3))/h
    Jln[k]=(np.dot(np.cross(lat,lat2),a))/h
print("J pos err",np.abs(Jn[:3]-J[:3]).max(),"J axis err",np.abs(Jn[3:]-J[3:]).max(),"Jl err",np.abs(Jln-Jl).max())
print("J pos\n",np.round(J[:3],4)); print("Jn pos\n",np.round(Jn[:3],4))
# residual at seed
ep=np.zeros(3); rv=ik2._rotvec(a,a)
rr=np.array([0,0,1.]); rr=rr-a*np.dot(a,rr); rr/=np.linalg.norm(rr)
ang=np.arctan2(np.dot(np.cross(lat,rr),a),np.dot(lat,rr))
print("resid",ep,rv,"roll err deg",np.degrees(ang),"Jl",Jl)
# one DLS step
Jw=np.vstack([8*J[:3],J[3:],0.2*Jl[None,:]])
ew=np.concatenate([8*ep,rv,[0.2*ang]])
JtJ=Jw.T@Jw+2e-3*np.eye(10); dq=np.linalg.solve(JtJ,Jw.T@ew)
print("dq",np.round(dq,5),"max",np.abs(dq).max())
