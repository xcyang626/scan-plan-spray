import numpy as np, os, copy
import tiangong3_kinematics as T3

d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
wins=[(385,802),(922,1336),(1380,1853),(1965,2376),(2412,2888),(2929,3385),(3423,3881)]
tool=np.array([0.,-0.075,-0.1162])

def scaled_chain(chain,s):
    out=[]
    for (xyz,rpy,ax,lo,hi) in chain:
        out.append((tuple(np.array(xyz)*s),rpy,ax,lo,hi))
    return out

for s in (1.0,1.2,1.3,1.4,1.45,1.5):
    chain=scaled_chain(T3.WAIST,s)+scaled_chain(T3.ARM_R,s)
    # scale pelvis height too? keep ph as is (robot height shouldn't scale); test both
    P=np.zeros((len(q),3))
    for i in range(len(q)):
        p,R=T3.fk_end(chain,q[i],pelvis_z=ph[i]); P[i]=p+R@tool
    zs=[np.median(P[a:b+1,2]) for a,b in wins]
    ys=[np.ptp(P[a:b+1,1]) for a,b in wins]
    print(f"s={s}: y span {np.ptp(P[:,1]):.3f} rowlen {np.mean(ys):.3f} | z span {np.ptp(P[:,2]):.3f} "
          f"rows {np.round(zs,3)} pitch {np.round(np.diff(zs),3)}")
