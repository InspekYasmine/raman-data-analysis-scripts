import pickle, numpy as np, networkx as nx, math
from shapely.geometry import Polygon
from trace import S, PTS, T, G, joint, far_end, comp_of
def endpoints(j): return j["mid"]-j["w"]/2*j["seg"], j["mid"]+j["w"]/2*j["seg"]
def vidx(n,p): return int(np.argmin(((PTS[n]-p)**2).sum(1)))
def resample(side,N):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(side,axis=0),axis=1))]
    if d[-1]==0: return np.repeat(side[:1],N,0)
    t=np.linspace(0,d[-1],N); return np.c_[np.interp(t,d,side[:,0]),np.interp(t,d,side[:,1])]
def centreline(n,jA,jB,N=200):
    a=PTS[n]; m=len(a)
    A=[vidx(n,p) for p in endpoints(jA)]; B=[vidx(n,p) for p in endpoints(jB)]
    # walk forward from each A vertex until hitting a B vertex
    sides=[]
    for s in A:
        for step in (1,-1):
            k=s; path=[k]
            while True:
                k=(k+step)%m; path.append(k)
                if k in B or k in A or len(path)>m: break
            if path[-1] in B and (len(path)>1): sides.append(a[path])
    # choose the two sides that start from different A vertices
    if len(sides)<2: return None
    s1,s2=sides[0],sides[-1]
    c=(resample(s1,N)+resample(s2,N))/2
    # orient from jA to jB
    if np.linalg.norm(c[0]-jA["mid"])>np.linalg.norm(c[-1]-jA["mid"]): c=c[::-1]
    return c
def curvature(c):
    d=np.diff(c,axis=0); ds=np.linalg.norm(d,axis=1); th=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    s=np.r_[0,np.cumsum(ds)]; sm=(s[1:]+s[:-1])/2
    if len(th)<3: return s,np.zeros(1),np.zeros(1)
    k=np.gradient(th,sm); return s,sm,k
