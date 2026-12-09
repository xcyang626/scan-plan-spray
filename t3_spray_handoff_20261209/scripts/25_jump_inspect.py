import numpy as np, os
import tiangong3_kinematics as T3, ik2
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
tool=np.array([0.,-0.075,-0.1162])
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745; hi[4]=0.25
a,b=922,1336
ys=np.array([ik2.fk_jac(q[k],ph[k],tool)[0][1] for k in range(a,b+1)]); qs=q[a:b+1]
o=np.argsort(ys); ys=ys[o]; qs=qs[o]; _,ui=np.unique(ys,return_index=True); ys=ys[ui]; qs=qs[ui]
z=1.316; pz=0.836; x=0.595
yy=np.linspace(-0.49,-0.14,60); seed=qs[0].copy(); out=[]
for y in yy:
    qk,e,ae=ik2.solve(np.array([x,y,z]),pz,tool,seed,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=seed,lo=lo,hi=hi,iters=150,w_roll=0.05,w_null=0.0)
    out.append(qk); seed=qk
out=np.array(out)
print("max step", max(np.abs(np.diff(out,axis=0)).max(1)), "at", np.argmax(np.abs(np.diff(out,axis=0)).max(1)))
for k in range(1,60):
    st=np.abs(out[k]-out[k-1]).max()
    if st>0.02:
        print(f"JUMP at k{k} y{yy[k]:+.3f} step {st:.3f}")
        for j in range(max(0,k-2),min(60,k+3)):
            print(f"  y{yy[j]:+.3f} q {np.round(out[j],3)} | ref {np.round(np.array([np.interp(yy[j],ys,qs[:,m]) for m in range(10)]),3)}")
        # interpolate across jump and check FK
        for alpha in (0.25,0.5,0.75):
            qi=out[k-1]+(out[k]-out[k-1])*alpha
            p,_,_,_,_,_=ik2.fk_jac(qi,pz,tool)
            print(f"   interp {alpha}: nozzle {np.round(p,4)} dev {np.linalg.norm(p-np.array([x,yy[k-1]+(yy[k]-yy[k-1])*alpha,z]))*1000:.2f}mm")
        break
