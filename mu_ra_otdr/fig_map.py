import pickle, csv, numpy as np, gdstk, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.edgecolor":"#c2c2c2","axes.labelcolor":"#666666","xtick.color":"#666666","ytick.color":"#666666"})
GDS="/home/claude/gds_mu/in/df371480-GDS_Raman_A_Mu.gds"
lib=gdstk.read_gds(GDS); top=lib.top_level()[0]
by={}
for p in top.polygons: by.setdefault((p.layer,p.datatype),[]).append(p.points)
EV=pickle.load(open("events_table.pkl","rb"))
TS=list(csv.DictReader(open("/home/claude/gds_mu/out/Mu_RA_test_structures_reflections.csv",encoding="utf-8")))
COL={"A":"#257de0","B":"#f47230","R":"#00b894","L":"#f2a600","C":"#ee7fac"}
MK={"A":"o","B":"s","R":"h","L":"D","C":"."}
NAME={"A":"facet / blunt end (strong)","B":"window edge, MMI, PBS (moderate)","R":"ring (resonant only)","L":"spiral landmark (no discrete reflection)","C":"taper / curvature step / SSC joint (weak)"}
def layout(ax,box,detail):
    x0,y0,x1,y1=box
    def sel(k):
        return [q for q in by.get(k,[]) if q[:,0].max()>=x0 and q[:,0].min()<=x1 and q[:,1].max()>=y0 and q[:,1].min()<=y1]
    ax.add_collection(PolyCollection(sel((100,0)),facecolor="#fafafa",edgecolor="#c2c2c2",lw=.6))
    ax.add_collection(PolyCollection(sel((60,0)),facecolor="#e6f0fb",edgecolor="#84b9f3",lw=.8))
    ax.add_collection(PolyCollection(sel((13,2)),facecolor="#e2e2e2",edgecolor="none"))
    ax.add_collection(PolyCollection(sel((0,1)),facecolor="#f0f0f0",edgecolor="none"))
    ax.add_collection(PolyCollection(sel((2,1)),facecolor="#d9d9d9" if not detail else "#efefef",edgecolor="none"))
    ax.add_collection(PolyCollection(sel((2,0)),facecolor="#3a3a3a",edgecolor="#3a3a3a" if not detail else "none",lw=.3))
    ax.set_xlim(x0,x1); ax.set_ylim(y0,y1)
def marks(ax,box,classes,labels=True,offs=None,fs=7.5,ms=1.0):
    x0,y0,x1,y1=box; offs=offs or {}
    pts=[(e["id"],e["cls"],e["x_um"],e["y_um"]) for e in EV]+[(t["id"],t["cls"],float(t["x_um"]),float(t["y_um"])) for t in TS]
    for i,c,x,y in pts:
        if c not in classes or not (x0<=x<=x1 and y0<=y<=y1): continue
        size={"A":55,"B":45,"R":70,"L":40,"C":30}[c]*ms
        ax.scatter([x],[y],s=size,marker=MK[c],facecolor=COL[c] if c!="L" else "white",edgecolor=COL[c] if c!="L" else "#b07800",lw=1.2 if c=="L" else .6,zorder=5)
        if labels and i in offs is not False:
            dx,dy=offs.get(i,(6,6))
            if dx is None: continue
            ax.annotate(i,(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=fs,color="#191919",zorder=6,
                        arrowprops=dict(arrowstyle="-",color="#9c9c9c",lw=.5) if abs(dx)+abs(dy)>14 else None)
fig=plt.figure(figsize=(17,11.2),facecolor="white")
gs=fig.add_gridspec(3,2,width_ratios=[1.05,1],height_ratios=[1,1,1.05],wspace=.12,hspace=.32,left=.04,right=.99,top=.93,bottom=.05)
ax=fig.add_subplot(gs[:,0])
FULL=(0,11000,5500,16500)
layout(ax,FULL,False); ax.set_aspect("equal")
# main-map labels: facets + a few, clusters handled with boxes
off_main={"A1":(-26,4),"B1":(-26,-3),"D1":(-26,-3),"T10":(-30,-3),"R1":(-26,-3),"R2":(-26,-3),"C1":(5,6),
          "X1":(-24,-3),"X2":(-24,-3),"Y1":(-24,-3),"Y2":(-24,-3),"Z1":(-24,-3),"Z3":(-26,-3),"Z2":(8,6),
          "U1":(6,-3),"U3":(6,-3),"U2":(8,-12),"V1":(6,-3),"V3":(6,-3),"V2":(8,-12),"W1":(6,-3),"W2":(-6,-13),
          "C7":(8,6),"D14":(8,-12),"D7":(-6,-14)}
marks(ax,FULL,"ARL",offs={k:v for k,v in off_main.items()},fs=8)
# suppress unlabelled cluster ids by drawing only listed
marks(ax,FULL,"C",labels=False,ms=.6)
boxes={"b":(1040,14200,1360,14240),"c":(2265,13694,2790,13744),"d":(1590,13150,2000,13545)}
for k,(a,b,c,d) in boxes.items():
    ax.add_patch(Rectangle((a-25,b-25),c-a+50,d-b+50,fill=False,ec="#191919",lw=1.0,zorder=7))
    ax.text(c+30,d+30,k,fontsize=11,fontweight="bold",color="#191919",zorder=8)
ax.text(3650,15050,"top spiral (7.41 cm, in window)\nC8 → C7 (S-centre) → C6",ha="center",fontsize=8,color="#666666")
ax.text(3650,12120,"bottom spiral (7.41 cm, in window)\nD15 → D14 (S-centre) → D13",ha="center",fontsize=8,color="#666666")
ax.set_title("(a) Mu-RA die — reflection sites (Raman circuit: A, B, C, D, M, T, R ids; test structures: U–Z)",loc="left",fontsize=10,color="#191919")
ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
# ---------- inset b: PBS
axb=fig.add_subplot(gs[0,1]); B=boxes["b"]; layout(axb,B,True)
offb={"A6":(-10,10),"A7":(0,12),"A8":(-14,14),"A9":(-4,16),"A10":(6,14),"A11":(4,10),"T1":(-4,-16),"T2":(4,-14),"T3":(4,-16),"T4":(4,-14)}
marks(axb,B,"ABRLC",offs=offb,fs=8)
axb.set_title("(b) on-chip PBS (TM1 bridge, coupling 2 × 90 µm, gap 0.4 µm) — stretched vertically",loc="left",fontsize=9.5,color="#191919")
axb.text(1045,14236,"EC8 (RAMAN_IN) bus →",fontsize=7.5,color="#666666"); axb.text(1300,14229,"→ output guide to MMI (TM)",fontsize=7.5,color="#666666"); axb.text(1300,14209,"→ bus to EC7 (TE through)",fontsize=7.5,color="#666666")
# ---------- inset c: MMI + window
axc=fig.add_subplot(gs[1,1]); Cb=boxes["c"]; layout(axc,Cb,True)
offc={}
for e in EV:
    if Cb[0]<=e["x_um"]<=Cb[2] and Cb[1]<=e["y_um"]<=Cb[3]:
        up=e["y_um"]>13719.5
        offc[e["id"]]=(-6,7 if up else -12)
offc.update({"A12":(-24,8),"B6":(-30,-12),"B7":(-8,-18),"M1":(-10,26),"M2":(2,26),"C14":(0,12),"C13":(16,4),"D21":(0,-16),"D20":(16,-10)})
marks(axc,Cb,"ABRLC",offs=offc,fs=7.5)
axc.text(2683,13741,"sensing window (60/0) →",fontsize=7.5,color="#1b64be")
axc.set_title("(c) 2×2 MMI_Mu (6.5 × 54.5 µm), fan-out S-bends, 1.0↔0.7 µm tapers, window edges — stretched vertically",loc="left",fontsize=9.5,color="#191919")
# ---------- inset d: ring
axd=fig.add_subplot(gs[2,1]); Db=boxes["d"]; layout(axd,Db,True); axd.set_aspect("equal")
offd={"D7":(0,16),"D6":(-34,6),"D8":(24,6)}
marks(axd,Db,"ABRLC",offs=offd,fs=8)
axd.annotate("drop coupler (gap 0.3 µm):\nat resonance → EC4 facet (R1) / EC3",(1793.7,13193.3),xytext=(1830,13240),fontsize=7.5,color="#666666",arrowprops=dict(arrowstyle="-",color="#9c9c9c",lw=.5))
axd.text(1795,13350,"add-drop ring\nR = 150 µm, w = 1.0 µm",ha="center",fontsize=8,color="#666666")
axd.set_title("(d) ring on the EC5 (RAMAN_OUT) arm",loc="left",fontsize=9.5,color="#191919")
for a in (axb,axc,axd): a.tick_params(labelsize=7)
h=[Line2D([],[],ls="",marker=MK[c],markersize=8 if c!="C" else 10,markerfacecolor=COL[c] if c!="L" else "white",markeredgecolor=COL[c] if c!="L" else "#b07800",label=NAME[c]) for c in "ABRLC"]
fig.legend(handles=h,loc="upper left",ncol=5,frameon=False,fontsize=9,bbox_to_anchor=(.04,.985))
fig.savefig("/home/claude/gds_mu/out/Mu_RA_reflection_map.png",dpi=150)
print("ok")
