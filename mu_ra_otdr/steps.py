"""Curvature-step detector on smoothed curvature (20 um window): flags arc<->straight / arc<->arc jumps,
rejects Euler ramps (curvature must be flat on both sides)."""
import pickle, numpy as np, sys
from scipy.ndimage import uniform_filter1d
def detect(pr, thr=0.15e-3, flat=0.08e-3):
    s,k=pr["s"],pr["k"]; ds=s[1]-s[0]
    ks=uniform_filter1d(k,int(20/ds))
    a=int(12/ds); b=int(30/ds); out=[]
    i=b
    while i<len(s)-b:
        jump=ks[i+a]-ks[i-a]
        if abs(jump)>thr and abs(ks[i+a]-ks[i+b])<flat and abs(ks[i-a]-ks[i-b])<flat:
            # refine to max |d ks|
            seg=slice(i-a,i+a); j=i-a+int(np.argmax(np.abs(np.gradient(ks[seg]))))
            kb,ka=ks[j-b],ks[j+b]
            out.append(dict(s=s[j],x=pr["x"][j],y=pr["y"][j],R_before=(1/kb if abs(kb)>2e-5 else np.inf),R_after=(1/ka if abs(ka)>2e-5 else np.inf)))
            i=j+b
        else: i+=1
    return out
if __name__=="__main__":
    from profile import chain_profile
    names=["arm C (rightEC->MMI)","arm A (PBS->MMI)","arm B (EC6->MMI)","arm D (EC5->MMI)"]
    prof=pickle.load(open("prof_raman.pkl","rb"))
    extra=[]
    for f,nm in [("res_bus.pkl","bus EC7->EC8"),("res_drop.pkl","drop EC4->EC3")]:
        res=pickle.load(open(f,"rb")); pr=chain_profile(res[0][1]); pr["path"]=res[0][0]; extra.append((nm,pr))
    pickle.dump(extra,open("prof_extra.pkl","wb"))
    for nm,pr in list(zip(names,prof))+extra:
        ev=detect(pr)
        print(nm,"len %.1f"%pr["s"][-1],"steps",len(ev))
        for e in ev: print(f"   s={e['s']:9.1f} ({e['x']:7.1f},{e['y']:8.1f}) R {e['R_before']:9.0f} -> {e['R_after']:9.0f}")
