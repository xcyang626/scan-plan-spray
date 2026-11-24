import sys, numpy as np
from scipy.ndimage import gaussian_filter1d
import validate as V, timedomain as TD
tag=sys.argv[1]; sig=float(sys.argv[2])
w0=np.load(f'/tmp/line_w_{tag}.npz')['w']
w=gaussian_filter1d(w0,sig/0.1,mode='nearest'); w=w/w.sum()*100; k=w/0.1
D=V.load(); tn=TD.warp(D,dict(i0=D['i0'],i1=D['i1']),k)
tout,qn,ln,hn=V.retimed_q(D,tn)
q100=qn[::10]; qd=np.diff(q100,axis=0)/0.01; qa=np.diff(qd,axis=0)/0.01
l100=ln[::10]; ld=np.diff(l100,axis=0)/0.01; la=np.diff(ld,axis=0)/0.01
names=['waist_yaw','sh_pitch','sh_roll','sh_yaw','elb_pitch','elb_yaw','wr_pitch','wr_roll']
print("qd max",dict(zip(names,np.round(np.abs(qd).max(0),3))))
print("qa max",dict(zip(names,np.round(np.abs(qa).max(0),2))))
print("leg qd/qa",round(float(np.abs(ld).max()),3),round(float(np.abs(la).max()),2),"pelvis rate",round(float(np.abs(np.diff(hn)/0.01).max()),4))
ins=(tout>=35)&(tout<=135); told=tout.copy(); told[ins]=np.interp(tout[ins],tn,D['t'][D['i0']:D['i1']+1])
imp=np.stack([V.map_coordinates(D['imp'][:,j],[told/0.001],order=3,mode='nearest') for j in range(3)],1)[ins]
tcp=np.stack([V.map_coordinates(D['tcp'][:,j],[told/0.001],order=3,mode='nearest') for j in range(3)],1)[ins]
ax=np.stack([V.map_coordinates(D['ax'][:,j],[told/0.001],order=3,mode='nearest') for j in range(3)],1)[ins]
U,Vg,C=V.dep_map(imp,tcp,ax,np.ones(len(imp),bool))
m=(U>=-0.475)&(U<=0.27)&(Vg>=0.60)&(Vg<=1.65); c=C[m]; print("overall CV",round(float(c.std()/c.mean()),3),"inside",round(float(C[m].sum()/C.sum()),3))
rows=[0.60,0.75,0.90,1.05,1.20,1.35,1.50,1.65]
worst=worstm=0
for zr in rows[::-1]:
    iv=np.argmin(np.abs(Vg[0,:]-zr))
    for inset in [0.0,0.04]:
        mm=(U[:,0]>=-0.475+inset)&(U[:,0]<=0.27-inset); line=C[mm,iv]; dev=line/line.mean()-1
        if inset==0: worst=max(worst,np.abs(dev).max()); s=f"full {np.abs(dev).max()*100:5.1f}%"
        else: worstm=max(worstm,np.abs(dev).max()); s+=f" mid {np.abs(dev).max()*100:5.1f}%"
    print(f"  z={zr:.2f}: {s}")
print("WORST full %.1f%% mid %.1f%%"%(worst*100,worstm*100))
np.savez(f'/tmp/profile_line_{tag}_{sig}.npz',w=w,k=k,tn=tn,tout=tout,qn=qn,ln=ln,hn=hn)
