import pickle, numpy as np, math, json, sys
from pieces import *
MMI=1735
def chain_pieces(path):
    out=[]
    for i,n in enumerate(path):
        jp=joint(path[i-1],n) if i>0 else None
        jn=joint(n,path[i+1]) if i<len(path)-1 else None
        if n==MMI:
            out.append(dict(n=n,kind="MMI",L=None,jA=jp,jB=jn)); continue
        if jp is None: jp=far_end(n,jn["mid"])
        if jn is None: jn=far_end(n,jp["mid"])
        c=centreline(n,jp,jn)
        if c is None:
            out.append(dict(n=n,kind="?",L=np.linalg.norm(jn["mid"]-jp["mid"]),wA=jp["w"],wB=jn["w"],jA=jp,jB=jn)); continue
        s,sm,k=curvature(c); L=s[-1]
        d=np.diff(c,axis=0); th=np.unwrap(np.arctan2(d[:,1],d[:,0])); turn=math.degrees(th[-1]-th[0])
        nk=max(3,len(k)//20)
        kA=np.median(k[:nk]); kB=np.median(k[-nk:]); kmax=np.max(np.abs(k))
        out.append(dict(n=n,L=L,wA=jp["w"],wB=jn["w"],jA=jp,jB=jn,turn=turn,kA=kA,kB=kB,Rmin=(1/kmax if kmax>1e-6 else np.inf),c=c,
                        npts=len(PTS[n])))
    return out
if __name__=="__main__":
    segs=pickle.load(open(sys.argv[1],"rb"))
    res=[]
    for path in segs:
        P=chain_pieces(path); res.append((path,P))
        print("=== chain",path[0],"->",path[-1])
        cum=0
        for p in P:
            if p.get("kind")=="MMI": print("   MMI"); continue
            RA=(1/abs(p['kA']) if abs(p['kA'])>1e-5 else np.inf); RB=(1/abs(p['kB']) if abs(p['kB'])>1e-5 else np.inf)
            print(f"   {p['n']:5d} s0={cum:9.1f} L={p['L']:9.2f} w {p['wA']:.3f}->{p['wB']:.3f} turn={p['turn']:7.1f} R_start={RA:9.1f} R_end={RB:9.1f} Rmin={p['Rmin']:8.1f} A={np.round(p['jA']['mid'],1)} B={np.round(p['jB']['mid'],1)} npts={p['npts']}")
            cum+=p['L']
        print("   total",round(cum,1))
    pickle.dump(res,open(sys.argv[2],"wb"))
