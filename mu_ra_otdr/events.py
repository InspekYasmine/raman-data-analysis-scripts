import pickle, numpy as np, json, csv, gdstk, math
from shapely.geometry import Polygon, Point, LineString
import shapely
from steps import detect
GDS="/home/claude/gds_mu/in/df371480-GDS_Raman_A_Mu.gds"
lib=gdstk.read_gds(GDS); top=lib.top_level()[0]
WIN=Polygon([p for p in top.polygons if (p.layer,p.datatype)==(60,0)][0].points)
SSC=655.0; L_MMI=54.5; NG_SSC=1.65; NG_MMI=1.823; N_OX=1.45358
OX=([650,700,800,812,1000,2000],[1.7960,1.8021,1.8105,1.8111,1.8188,1.8233])
WAT=([700,812,1000],[1.7674,1.7800,1.7937]); IPA=([700,812],[1.7823,1.7925])
def ng(w_um,inwin,liq="water"):
    w=w_um*1000
    if not inwin: return np.interp(w,*OX)
    t=WAT if liq=="water" else IPA
    return np.interp(w,*t)
prof=pickle.load(open("prof_raman.pkl","rb")); extra=dict(pickle.load(open("prof_extra.pkl","rb")))
C,Aarm,B,D=prof; BUS=extra["bus EC7->EC8"]; DROP=extra["drop EC4->EC3"]
def mk(x,y,w):
    s=np.r_[0,np.cumsum(np.hypot(np.diff(x),np.diff(y)))]
    return dict(x=np.asarray(x),y=np.asarray(y),w=np.asarray(w),s=s)
# ---- composite TM path for arm A: EC8 -> bus -> PBS (x 1110..1290) -> arm A from x=1290
bs=BUS["s"]; i1110=np.argmin(np.abs(BUS["x"]-1110)+np.abs(BUS["y"]-14219.5)+ (bs<1500)*1e6)
bx,by,bw=BUS["x"][::-1],BUS["y"][::-1],BUS["w"][::-1]
k=len(bs)-1-i1110
xp=np.arange(1110,1290.01,0.5); yp=np.full_like(xp,14221.3); wp=np.full_like(xp,0.8)
j1290=np.argmin(np.abs(Aarm["x"]-1290)+np.abs(Aarm["y"]-14223.1))
A=mk(np.r_[bx[:k],xp,Aarm["x"][j1290+1:]],np.r_[by[:k],yp,Aarm["y"][j1290+1:]],np.r_[bw[:k],wp,Aarm["w"][j1290+1:]])
TEbus=mk(bx,by,bw)               # EC8 -> EC7 (TE through port)
arms={"A":A,"B":mk(B["x"],B["y"],B["w"]),"C":mk(C["x"],C["y"],C["w"]),"D":mk(D["x"],D["y"],D["w"]),"T":TEbus,"P":mk(DROP["x"],DROP["y"],DROP["w"])}
for nm,a in arms.items():
    a["win"]=shapely.contains_xy(WIN,a["x"],a["y"])
    for liq in ("water","IPA"):
        g=np.array([ng(w,f,liq) for w,f in zip(a["w"],a["win"])])
        a["opt_"+liq]=SSC*NG_SSC+np.r_[0,np.cumsum(0.5*(g[1:]+g[:-1])*np.diff(a["s"]))]
    a["sf"]=SSC+a["s"]            # geometric distance from own facet
    a["Lg"]=a["sf"][-1]; a["Lo_water"]=a["opt_water"][-1]; a["Lo_IPA"]=a["opt_IPA"][-1]
    print(nm,"facet->end geo %.1f um, optical(water) %.1f, optical(IPA) %.1f, in-window length %.1f"%(a["Lg"],a["Lo_water"],a["Lo_IPA"],(a["win"][:-1]*np.diff(a["s"])).sum()))
pickle.dump(arms,open("arms.pkl","wb"))
# ---- window crossings
for nm in "CD":
    a=arms[nm]; f=a["win"].astype(int); idx=np.where(np.diff(f)!=0)[0]
    print(nm,"window crossings at",[(round(a["x"][i],2),round(a["y"][i],2),round(a["sf"][i],1)) for i in idx])
