import numpy as np, os
d=np.genfromtxt(os.environ['CSV'],delimiter=',',names=True)
cols=["waist_yaw_joint","waist_roll_joint","waist_pitch_joint","shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint","elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q=np.column_stack([d[c] for c in cols])
np.set_printoptions(precision=3,suppress=True)
print("joint min:",q.min(0)); print("joint max:",q.max(0)); print("joint p1:",np.percentile(q,1,axis=0)); print("joint p99:",np.percentile(q,99,axis=0))
fk=np.load('out/colleague_fk.npz'); P=fk['P']; A=fk['A']; t=fk['t']; ph=fk['ph']
ang=np.degrees(np.arccos(np.clip(A[:,0],-1,1)))
# rows windows from prior run
wins=[(385,802),(922,1336),(1380,1853),(1965,2376),(2412,2888),(2929,3385),(3423,3881)]
for i,(a,b) in enumerate(wins):
    s=slice(a,b+1)
    print(f"row{i}: y {P[s,1].min():+.3f}..{P[s,1].max():+.3f} z {P[s,2].min():.3f}..{P[s,2].max():.3f} x {P[s,0].min():.3f}..{P[s,0].max():.3f} ang {ang[s].min():.1f}..{ang[s].max():.1f} ax {A[s,0].min():.3f}..{A[s,0].max():.3f} standoff(x) {1-P[s,0].max():.3f}..{1-P[s,0].min():.3f}")
    # z vs y fit
    c=np.polyfit(P[s,1],P[s,2],1)
    print(f"      z(y) slope {c[0]*1000:+.1f} mm/m, intercept {c[1]:.3f}; x std {P[s,0].std()*1000:.1f}mm")
# corner segments
for a,b in [(802,922),(1336,1380),(1853,1965),(2376,2412),(2888,2929),(3385,3423)]:
    s=slice(a,b+1)
    print(f"corner {a}-{b}: t {t[a]:.2f}-{t[b]:.2f} y {P[a,1]:+.3f}->{P[b,1]:+.3f} z {P[a,2]:.3f}->{P[b,2]:.3f} x {P[a,0]:.3f}->{P[b,0]:.3f}")
print("stand height timeline changes:")
dd=np.abs(np.diff(ph)); idx=np.flatnonzero(dd>1e-9)
print("first change",idx[:3],"last change",idx[-3:],"num changes",len(idx))
for k in [0,300,384,385,800,900,1336,1380,1853,1965,2376,2412,2888,2929,3385,3423,3881,3900,4226,4300,4500]:
    print(f"t={t[k]:6.2f} ph={ph[k]:.3f} q={q[k]}")
