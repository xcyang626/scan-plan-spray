import numpy as np
import ik2
tool=np.array([0.,-0.075,-0.1162])
seed=np.array([0,0,0,-1.5,0,0,-0.3,0,0.4,0.])
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745
for pz,z in [(0.848,1.390),(0.695,0.965)]:
    qq=seed.copy()
    print(f"== pz{pz} z{z}")
    for j,y in enumerate(np.linspace(-0.49,-0.145,8)):
        qq,e,ae=ik2.solve(np.array([0.57,y,z]),pz,tool,qq,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=qq,lo=lo,hi=hi,iters=120,w_null=0.0)
        print(f" y{y:+.3f} err {e*1000:6.2f}mm ang {ae:5.2f} margin {ik2.margin(qq,lo,hi):+.3f} q {np.round(qq,2)}")
