import pickle, numpy as np, networkx as nx, math, json, sys
from pieces import *
def run(comp_nodes,label):
    nodes=set(comp_nodes)
    term=[n for n in nodes if T.degree(n)==1]; junc=[n for n in nodes if T.degree(n)>2]
    print(label,"terminals",[(n,np.round(S[n].centroid.coords[0],1)) for n in term],"junctions",junc)
    segs=[]; done=set()
    for st in term+junc:
        for nb in T.neighbors(st):
            if (st,nb) in done: continue
            path=[st,nb]; prev,cur=st,nb
            while T.degree(cur)==2:
                nxt=[m for m in T.neighbors(cur) if m!=prev][0]; path.append(nxt); prev,cur=cur,nxt
            done.add((path[-1],path[-2])); segs.append(path)
    return segs
c0=comp_of[1735]; nodes=[n for n in comp_of if comp_of[n]==c0]
segs=run(nodes,"RAMAN comp")
for s in segs: print(len(s), s[0], "->", s[-1], np.round(S[s[0]].centroid.coords[0],1), np.round(S[s[-1]].centroid.coords[0],1))
pickle.dump(segs,open("segs_raman.pkl","wb"))
c2=comp_of[1694]; segs2=run([n for n in comp_of if comp_of[n]==c2],"PBS bus comp")
for s in segs2: print(len(s), s[0], "->", s[-1])
pickle.dump(segs2,open("segs_bus.pkl","wb"))
