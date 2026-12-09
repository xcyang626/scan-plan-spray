import numpy as np, time
import ik2
tool=np.array([0.,-0.075,-0.1162])
seed=np.array([0,0,0,-1.5,0,0,-0.3,0,0.4,0.])
lo=ik2.LO.copy(); hi=ik2.HI.copy(); lo[1:3]=-0.1745; hi[1:3]=0.1745
for wn in (0.0,0.03,0.08):
    print("w_null",wn)
    for pz,z in [(0.848,1.390),(0.695,0.965)]:
        qq=seed.copy(); errs=[]; angs=[]; marg=[]; t0=time.time()
        for y in np.linspace(-0.49,-0.145,12):
            qq,e,ae=ik2.solve(np.array([0.57,y,z]),pz,tool,qq,axis_t=(1,0,0),roll_ref=(0,0,1),q_ref=qq,lo=lo,hi=hi,iters=40,w_null=wn)
            errs.append(e); angs.append(ae); marg.append(ik2.margin(qq,lo,hi))
        print(f"  pz{pz:.3f}: err max {max(errs)*1000:6.2f}mm ang {max(angs):5.2f} margin {min(marg):+.3f} t{(time.time()-t0)/12*1000:.0f}ms/pt")
