"""Trace the Raman circuit (comp containing MMI) polygon by polygon, compute centreline length,
end widths and heading change for each piece."""
import pickle, numpy as np, networkx as nx, math, json
from shapely.geometry import Polygon, LineString, Point
G,PTS=pickle.load(open("graph.pkl","rb")); comp_of=pickle.load(open("comp_of.pkl","rb"))
S=[Polygon(p).buffer(0) for p in PTS]
T=nx.Graph([(u,v) for u,v,d in G.edges(data=True) if d["kind"]=="touch"]); T.add_nodes_from(G.nodes)
def joint(a,b):
    """shared boundary segment between touching polygons a,b -> (midpoint, width, direction unit vector of the segment)"""
    inter=S[a].boundary.intersection(S[b].buffer(0.004))
    pts=[]
    geoms=getattr(inter,"geoms",[inter])
    for g in geoms:
        if g.is_empty: continue
        pts+=list(g.coords)
    pts=np.array(pts)
    if len(pts)<2: return None
    # farthest pair
    d=((pts[:,None,:]-pts[None,:,:])**2).sum(-1); i,j=np.unravel_index(d.argmax(),d.shape)
    p,q=pts[i],pts[j]; w=np.linalg.norm(q-p)
    return dict(mid=(p+q)/2,w=w,seg=(q-p)/max(w,1e-9))
def edges_of(n):
    a=PTS[n]; return [(a[k],a[(k+1)%len(a)]) for k in range(len(a))]
def far_end(n,jm):
    """end edge farthest from joint midpoint jm (for terminal pieces)"""
    best=None
    for p,q in edges_of(n):
        L=np.linalg.norm(q-p)
        if L<0.05 or L>12: continue
        m=(p+q)/2; d=np.linalg.norm(m-jm)
        if best is None or d>best[0]: best=(d,dict(mid=m,w=L,seg=(q-p)/L))
    return best[1]
pickle.dump(None,open("/dev/null","wb"))
if __name__=="__main__":
    c0=comp_of[1735]
    nodes=[n for n in comp_of if comp_of[n]==c0]
    info={}
    for n in nodes:
        J=[]
        for m in T.neighbors(n):
            j=joint(n,m)
            if j: J.append((m,j))
        per=S[n].exterior.length
        info[n]=dict(J=J,per=per,area=S[n].area,npts=len(PTS[n]))
    pickle.dump(info,open("info.pkl","wb"))
    print("nodes",len(nodes))
    for n in sorted(nodes,key=lambda n:-info[n]["area"])[:8]:
        print(n,round(info[n]["area"]),[ (m,np.round(j["mid"],2),round(j["w"],3)) for m,j in info[n]["J"]])
