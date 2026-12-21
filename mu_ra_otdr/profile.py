import pickle, numpy as np, math, sys
from scipy.signal import savgol_filter
from pieces import *
from analyse import chain_pieces, MMI
def hires(p):
    """centreline at ~0.5 um spacing"""
    n=p["n"]; N=max(20,int(p["L"]/0.5)+1)
    c=centreline(n,p["jA"],p["jB"],N=N)
    return c
def chain_profile(P):
    xs=[];ys=[];ss=[];ws=[];bounds=[];s0=0
    for p in P:
        if p.get("kind")=="MMI": continue
        c=hires(p); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
        w=np.interp(d,[0,d[-1]],[p["wA"],p["wB"]])
        xs.append(c[:,0]);ys.append(c[:,1]);ss.append(s0+d);ws.append(w);bounds.append((s0,s0+d[-1],p["n"])); s0+=d[-1]
    x=np.concatenate(xs);y=np.concatenate(ys);s=np.concatenate(ss);w=np.concatenate(ws)
    # dedupe joints
    keep=np.r_[True,np.diff(s)>1e-6]; x,y,s,w=x[keep],y[keep],s[keep],w[keep]
    # uniform resample 0.5 um
    su=np.arange(0,s[-1],0.5); xu=np.interp(su,s,x); yu=np.interp(su,s,y); wu=np.interp(su,s,w)
    th=np.unwrap(np.arctan2(np.gradient(yu),np.gradient(xu)))
    k=np.gradient(savgol_filter(th,9,2),su) if len(th)>20 else np.zeros_like(su)  # ~4 um window
    return dict(s=su,x=xu,y=yu,w=wu,k=k,th=th,bounds=bounds)
if __name__=="__main__":
    res=pickle.load(open(sys.argv[1],"rb")); out=[]
    for path,P in res:
        pr=chain_profile(P); pr["path"]=path; out.append(pr)
        k=pr["k"]; s=pr["s"]
        # curvature jumps: compare mean curvature 3um before / after each point
        h=6
        kb=np.convolve(k,np.ones(h)/h,"same")
        dk=np.abs(kb[2*h:]-kb[:-2*h]); idx=np.where(dk>1/3000)[0]+h
        # group
        ev=[]
        for i in idx:
            if ev and s[i]-ev[-1][-1]<15: ev[-1].append(s[i])
            else: ev.append([s[i]])
        print("chain",path[0],"->",path[-1],"len %.1f"%s[-1],"curvature-jump clusters",len(ev))
        for g in ev[:80]:
            i=np.searchsorted(s,np.mean(g)); a=max(0,i-20); b=min(len(s)-1,i+20)
            R1=1/k[a] if abs(k[a])>1e-5 else np.inf; R2=1/k[b] if abs(k[b])>1e-5 else np.inf
            print(f"    s={np.mean(g):9.1f} xy=({pr['x'][i]:7.1f},{pr['y'][i]:8.1f})  R before={R1:9.1f}  R after={R2:9.1f}")
    pickle.dump(out,open(sys.argv[2],"wb"))
