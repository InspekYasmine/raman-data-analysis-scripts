import gdstk, numpy as np, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
lib=gdstk.read_gds(sys.argv[1]); top=lib.top_level()[0]
x0,y0,x1,y1=[float(v) for v in sys.argv[2:6]]; out=sys.argv[6]
col={(2,0):"#C2561A",(2,1):"#2F6FB0",(2,2):"#2CA02C",(0,1):"#999999",(15,2):"#9467BD",(60,0):"#BBBBBB",(100,0):"#DDDDDD",(13,2):"#E377C2",(101,2):"#17BECF"}
free=len(sys.argv)>7
fig,ax=plt.subplots(figsize=(14,5)) if free else plt.subplots(figsize=(14,14*(y1-y0)/(x1-x0)) if (y1-y0)<(x1-x0) else (14*(x1-x0)/(y1-y0)+2,14))
by={}
for p in top.polygons:
    bb=p.bounding_box()
    if bb[1][0]<x0 or bb[0][0]>x1 or bb[1][1]<y0 or bb[0][1]>y1: continue
    by.setdefault((p.layer,p.datatype),[]).append(p.points)
order=[(100,0),(60,0),(0,1),(15,2),(13,2),(101,2),(2,2),(2,1),(2,0)]
for k in order:
    if k in by:
        a=0.25 if k in ((100,0),(60,0),(0,1)) else (0.45 if k==(2,1) else 0.9)
        ax.add_collection(PolyCollection(by[k],facecolor=col.get(k,"k"),edgecolor="none",alpha=a,label=f"{k[0]}/{k[1]} ({len(by[k])})"))
ax.set_xlim(x0,x1); ax.set_ylim(y0,y1); ax.set_aspect("auto" if free else "equal"); ax.legend(loc="upper left",fontsize=8,framealpha=.8); ax.grid(alpha=.2)
plt.tight_layout(); plt.savefig(out,dpi=110)
