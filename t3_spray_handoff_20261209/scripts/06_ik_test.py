import numpy as np, os, time
import tiangong3_kinematics as T3, ik

# 1) recover a deployed pose: use airbrush tool, frame in middle of row0
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols]); ph=d["stand_height_target_m"]
for tool_name,tool in [("urdf",np.array([0.,0.1,0.])),("oldgun",np.array([-0.075,0.,-0.1162])),("airbrush",np.array([0.,-0.075,-0.1162]))]:
    i=600  # middle of row0
    p,a,R=ik.fk(q[i],ph[i],tool)
    t0=time.time()
    best=ik.solve(p,ph[i],tool,seed=q[i],axis_t=a,roll_ref=R@np.array([1.,0,0]))
    print(f"recover {tool_name}: pos {p} err {best[2]*1000:.2f}mm axis {best[3]:.3f}deg "
          f"qdiff {np.abs(best[1]-q[i]).max():.3f} t {time.time()-t0:.1f}s")
    # 2) documented panel corners (same tool), pz per row
    print("  corners:")
    for pz,z,y in [(0.848,1.40,-0.50),(0.848,1.40,0.02),(0.775,1.10,-0.50),(0.775,1.10,0.02),(0.695,0.80,-0.50),(0.695,0.80,0.02)]:
        tgt=np.array([0.57,y,z])
        b=ik.solve(tgt,pz,tool,seed=q[i],axis_t=(1,0,0),n_seeds=4)
        print(f"    pz{pz:.3f} y{y:+.2f} z{z:.2f}: err {b[2]*1000:6.1f}mm axis {b[3]:5.2f}deg margin {ik.margin(b[1]):+.2f}")
    # 3) realized envelope corners
    print("  realized:")
    for pz,z,y in [(0.848,1.32,-0.42),(0.848,1.32,-0.06),(0.775,1.12,-0.42),(0.775,1.12,-0.06),(0.695,0.90,-0.42),(0.695,0.90,-0.06)]:
        tgt=np.array([0.59,y,z])
        b=ik.solve(tgt,pz,tool,seed=q[i],axis_t=(1,0,0),n_seeds=4)
        print(f"    pz{pz:.3f} y{y:+.2f} z{z:.2f}: err {b[2]*1000:6.1f}mm axis {b[3]:5.2f}deg margin {ik.margin(b[1]):+.2f}")
