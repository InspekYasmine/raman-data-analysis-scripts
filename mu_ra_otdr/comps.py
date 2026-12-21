import pickle, numpy as np, networkx as nx
from shapely.geometry import Polygon
G,PTS=pickle.load(open("graph.pkl","rb"))
S=[Polygon(p).buffer(0) for p in PTS]
T=nx.Graph([(u,v) for u,v,d in G.edges(data=True) if d["kind"]=="touch"]); T.add_nodes_from(G.nodes)
portpolys={(4792.5,11485):[2405,1371],(4792.5,11735):[2406,1372],(4792.5,11985):[1373,2407],(4792.5,16015):[1574,69],(4792.5,15765):[68,1575],(4792.5,15515):[1576,71],
(707.5,12344.5):[630,1800],(707.5,13094.5):[588,1747],(707.5,14094.5):[1694,356],(707.5,12594.5):[1742,583],(707.5,14344.5):[1691,358],(707.5,12844.5):[1743,568],(707.5,14594.5):[1692,353],(707.5,14844.5):[1696,357],(707.5,15094.5):[1663,245],(707.5,13344.5):[597,1745],(707.5,13844.5):[354,1693],(707.5,13594.5):[1744,618]}
comp_of={}
for k,c in enumerate(nx.connected_components(T)):
    for n in c: comp_of[n]=k
seen={}
for pt,ps in portpolys.items():
    cs={comp_of[p] for p in ps}
    for c in cs: seen.setdefault(c,[]).append(pt)
for c,pts in seen.items():
    nodes=[n for n in comp_of if comp_of[n]==c]
    b=np.array([S[n].bounds for n in nodes]); bb=np.r_[b[:,:2].min(0),b[:,2:].max(0)]
    deg=[n for n in nodes if T.degree(n)>2]
    ev=[(u,v,d["gap"]) for u,v,d in G.edges(nodes,data=True) if d["kind"]=="evan" and comp_of[u]!=comp_of[v]]
    evc=sorted({(comp_of[v] if comp_of[u]==c else comp_of[u],g) for u,v,g in ev})
    print(f"comp {c}: n={len(nodes)} area={sum(S[n].area for n in nodes):.0f} bbox={np.round(bb,1)} ports={pts}\n    junction nodes(deg>2)={[(n,T.degree(n),np.round(S[n].centroid.coords[0],1)) for n in deg]}\n    evanescent to comps={evc}")
pickle.dump(comp_of,open("comp_of.pkl","wb"))
