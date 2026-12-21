import gdstk, numpy as np, networkx as nx, sys, pickle
from shapely.geometry import Polygon
from shapely.strtree import STRtree
lib=gdstk.read_gds(sys.argv[1]); top=lib.top_level()[0]
P=[p for p in top.polygons if (p.layer,p.datatype)==(2,0)]
S=[Polygon(p.points).buffer(0) for p in P]
tree=STRtree(S); G=nx.Graph()
for i,s in enumerate(S): G.add_node(i)
for i,s in enumerate(S):
    for j in tree.query(s.buffer(1.0)):
        j=int(j)
        if j<=i: continue
        d=s.distance(S[j])
        if d<0.005: G.add_edge(i,j,kind="touch")
        elif d<1.0: G.add_edge(i,j,kind="evan",gap=round(d,3))
pickle.dump((G,[np.array(p.points) for p in P]),open("graph.pkl","wb"))
# ports: 2/2 markers & 101/2 facets
ports=[]
for p in top.polygons:
    if (p.layer,p.datatype)==(2,2):
        bb=np.array(p.bounding_box()); ports.append(((bb[0]+bb[1])/2))
for k,pt in enumerate(ports):
    # polygons near port marker
    from shapely.geometry import Point
    near=[int(j) for j in tree.query(Point(pt).buffer(3)) if S[int(j)].distance(Point(pt))<2.6]
    print("port",np.round(pt,2),"near polys",near)
T=nx.Graph([(u,v) for u,v,d in G.edges(data=True) if d["kind"]=="touch"]); T.add_nodes_from(G.nodes)
cc=list(nx.connected_components(T))
print("touch components",len(cc))
E=[(u,v,d) for u,v,d in G.edges(data=True) if d["kind"]=="evan"]
print("evanescent pairs",len(E))
for u,v,d in E[:60]:
    c1=np.round(S[u].centroid.coords[0],1); c2=np.round(S[v].centroid.coords[0],1)
    print("  evan",u,v,d["gap"],c1,c2, "areas %.0f %.0f"%(S[u].area,S[v].area))
