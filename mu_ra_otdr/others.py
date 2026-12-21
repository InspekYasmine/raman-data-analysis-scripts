import pickle, numpy as np, networkx as nx
from pieces import *
from walk import run
from analyse import chain_pieces
ports={1743:"EC4",1747:"EC3",1744:"EC6",1745:"EC5",1693:"EC7",1694:"EC8"}
out={}
for seed,name in [(1800,"EC1-EC2"),(1663,"EC11-EC12"),(1691,"EC9-EC10"),(1574,"R16015-R15765"),(1373,"R11985-R11735"),(2405,"R11485")]:
    c=comp_of[seed]; nodes=[n for n in comp_of if comp_of[n]==c]
    segs=run(nodes,name)
    for path in segs:
        P=chain_pieces(path); L=sum(p["L"] for p in P)
        ev=[(u,v,d["gap"]) for u,v,d in G.edges(nodes,data=True) if d["kind"]=="evan" and comp_of[u]!=comp_of[v]]
        # coupler location along chain: polygon in path that has evanescent neighbour
        cum=0; cpl=[]
        for p in P:
            for u,v,g in ev:
                if p["n"] in (u,v) and g<0.36:
                    other=v if u==p["n"] else u
                    cpl.append((round(cum+p["L"]/2,1),np.round(S[p["n"]].centroid.coords[0],1).tolist(),g,comp_of[other]))
            cum+=p["L"]
        # dedupe coupler entries by position
        seen=[];c2=[]
        for q in cpl:
            if all(abs(q[0]-r[0])>30 for r in seen): seen.append(q); c2.append(q)
        print(name,"chain",path[0],"->",path[-1],"L_onchip=%.1f"%L,"ends",np.round(S[path[0]].centroid.coords[0],1),np.round(S[path[-1]].centroid.coords[0],1),"couplers",c2)
        out[name]=dict(path=path,L=L,couplers=c2,start=S[path[0]].centroid.coords[0],end=S[path[-1]].centroid.coords[0])
pickle.dump(out,open("others.pkl","wb"))
# ring comps
for c in set(comp_of.values()):
    nodes=[n for n in comp_of if comp_of[n]==c]
    b=np.array([S[n].bounds for n in nodes]); bb=np.r_[b[:,:2].min(0),b[:,2:].max(0)]
    if 0.95<(bb[2]-bb[0])/(bb[3]-bb[1]+1e-9)<1.05 and 100<(bb[2]-bb[0])<400 and len(nodes)<=6:
        A=sum(S[n].area for n in nodes); Ro=(bb[2]-bb[0])/2; Ri=np.sqrt(Ro**2-A/np.pi)
        print("ring comp",c,"centre",np.round([(bb[0]+bb[2])/2,(bb[1]+bb[3])/2],2),"Ro %.2f Ri %.2f w %.2f"%(Ro,Ri,Ro-Ri))
