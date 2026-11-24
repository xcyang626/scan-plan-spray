import numpy as np
from retime import load, build, metrics, field_from_w, BIN_S
d=load(); g=build(d); dsb=g['dsb']; pb=g['pb']
rows=np.array([0.60,0.75,0.90,1.05,1.20,1.35,1.50,1.65])
isrow=np.abs(pb[:,1][:,None]-rows[None,:]).min(1)<0.012
wmin=np.maximum.reduce([BIN_S*g['qdmax'], BIN_S*0.5*np.sqrt(g['qddmax']), dsb/0.25])
def profile(vr,vt):
    w=np.where(isrow,np.maximum(dsb/vr,wmin),np.maximum(dsb/vt,wmin))
    return w
def total(vr,vt): return profile(vr,vt).sum()
best=None
for vt in [0.08,0.10,0.12,0.14,0.16,0.20,0.25]:
    lo,hi=0.03,0.20
    if total(lo,vt)<100 or total(hi,vt)>100:
        print(f"vt {vt}: no bracket total {total(lo,vt):.1f}/{total(hi,vt):.1f}"); continue
    for _ in range(60):
        mid=(lo+hi)/2
        if total(mid,vt)>100: lo=mid
        else: hi=mid
    vr=(lo+hi)/2; w=profile(vr,vt); C=field_from_w(g,w); m=metrics(g['U'],g['V'],C)
    v=dsb/w
    print(f"vt {vt:.2f} vr {vr:.4f} sum {w.sum():.3f} CV {m['cv']:.4f} min {m['min']*100:+6.1f}% max {m['max']*100:+6.1f}% inside {m['inside']*100:5.1f}%  row v med {np.median(v[isrow]):.4f} min {v[isrow].min():.4f}")
    if best is None or m['cv']<best[0]: best=(m['cv'],vr,vt,w,C,m,v)
cv,vr,vt,w,C,m,v=best
print("BEST",vr,vt,cv)
np.savez('profile.npz',w=w,isrow=isrow,dsb=dsb,vr=vr,vt=vt,C=C,U=g['U'],V=g['V'],
         inside=g['inside'],pb=pb,binof=g['binof'],t=g['t'],q=g['q'],imp=g['imp'],tcp=g['tcp'],ax=g['ax'])
