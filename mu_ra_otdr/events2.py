import pickle, numpy as np, csv, json, math
from events import arms, SSC, L_MMI, NG_MMI, N_OX
from steps import detect
def dB(R): return 10*np.log10(R)
fres=lambda n1,n2: ((n1-n2)/(n1+n2))**2
NEFF={"ox650":1.52687,"ox700":1.53097,"ox800":1.53765,"ox812":1.53826,"ox1000":1.54713,"ox2000":1.56456,"wat812":1.49766,"ipa812":1.51056}
R_facet_air=dB(fres(N_OX,1.0)); R_win_w=dB(fres(NEFF["ox812"],NEFF["wat812"])); R_win_i=dB(fres(NEFF["ox812"],NEFF["ipa812"]))
R_blunt1=dB(fres(NEFF["ox1000"],N_OX)); R_blunt08=dB(fres(NEFF["ox800"],N_OX)); R_blunt2=dB(fres(NEFF["ox2000"],N_OX)); R_mmiport=dB(fres(NEFF["ox1000"],NEFF["ox2000"]))
print("facet->air %.1f dB, window water %.1f dB, window IPA %.1f dB, blunt 1.0um %.1f, blunt 0.8 %.1f, blunt 2.0 %.1f, abrupt 1->2um step %.1f"%(R_facet_air,R_win_w,R_win_i,R_blunt1,R_blunt08,R_blunt2,R_mmiport))
EV=[]
def loc(arm,x,y):
    a=arms[arm]; i=int(np.argmin((a["x"]-x)**2+(a["y"]-y)**2)); return i
def add(arm,x,y,elem,mech,cls,R,note="",sf=None,o=None,oi=None):
    if sf is None:
        i=loc(arm,x,y); a=arms[arm]; sf=a["sf"][i]; o=a["opt_water"][i]; oi=a["opt_IPA"][i]; x,y=a["x"][i],a["y"][i]
    EV.append(dict(arm=arm,x=round(float(x),2),y=round(float(y),2),element=elem,mechanism=mech,cls=cls,R_est=R,note=note,sf=float(sf),o=float(o),oi=float(oi)))
facetR=f"{R_facet_air:.1f} dB to air; ≈ ((1.454−n)/(1.454+n))² into glue/gel of index n (e.g. −36 dB at n=1.50)"
def facet(arm,x,y,name,at_end=False):
    a=arms[arm]
    if at_end: add(arm,x,y,name,"chip facet (Ligentec SSC100 output, mode ≈ oxide-like)","A",facetR,sf=a["Lg"]+SSC,o=a["Lo_water"]+SSC*1.65,oi=a["Lo_IPA"]+SSC*1.65)
    else: add(arm,x,y,name,"chip facet (Ligentec SSC100 output, mode ≈ oxide-like)","A",facetR,sf=0,o=0,oi=0)
def sscjoint(arm,x,y,end=False):
    a=arms[arm]
    if end: add(arm,x,y,"SSC100 cell → 0.65 µm stub","foundry black-box SSC (layer 13/2, 655 µm) meets our routing stub","C","unknown (inside black box); expected weak",sf=a["Lg"],o=a["Lo_water"],oi=a["Lo_IPA"])
    else: add(arm,x,y,"SSC100 cell → 0.65 µm stub","foundry black-box SSC (layer 13/2, 655 µm) meets our routing stub","C","unknown (inside black box); expected weak",sf=SSC,o=SSC*1.65,oi=SSC*1.65)
TAPER_R="adiabatic, < −60 dB expected"
STEP_R="mode-mismatch at curvature step, ≲ −60 dB expected"
# ---------- arm A : EC8 RAMAN_IN -> PBS (TM) -> MMI
facet("A",50,14094.5,"EC8 facet (RAMAN_IN)")
sscjoint("A",705,14094.5)
add("A",760,14094.5,"taper 0.65↔1.0 µm (100 µm)","width taper","C",TAPER_R)
for x,y,r in [(817.7,14094.7,"straight → arc R≈156 µm"),(930.9,14151.8,"S-bend inflection R≈156/−156 µm"),(1051.5,14219.3,"arc R≈156 µm → straight")]:
    add("A",x,y,"curvature step: "+r,"circular-arc joint (abrupt curvature change)","C",STEP_R)
add("A",1085,14219.5,"taper 1.0→0.8 µm (50 µm), PBS bus","width taper","C",TAPER_R)
add("A",1110,14221.3,"PBS: TM1 bridge starts (blunt end, 1.98 µm, gap 0.4 µm)","abrupt appearance of the bridge next to the bus + blunt bridge end","B",f"to simulate (PBS supermode/EME model); blunt-end bound {R_blunt2:.0f} dB × power in bridge","TE and TM both see this perturbation")
add("A",1200,14223.1,"PBS: output guide starts (blunt end, 0.8 µm)","abrupt guide start next to the bridge; blunt end faces backward","B",f"to simulate; blunt-end bound {R_blunt08:.0f} dB × backward power not picked up by the bridge","mostly matters for light returning from the MMI/spiral")
add("A",1290,14221.3,"PBS: TM1 bridge ends (blunt end)","blunt end of the bridge (residual TM1 power reflects)","B",f"to simulate; bound {R_blunt2:.0f} dB × residual bridge power")
add("A",1315,14223.1,"taper 0.8→1.0 µm (50 µm)","width taper","C",TAPER_R)
add("A",2288,13720.8,"MMI input port taper 1.0→2.0 µm in 5 µm","short taper (≈5.7° half-angle)","B",f"included in MMI total; abrupt-step bound {R_mmiport:.0f} dB")
# ---------- arm B : EC6 -> MMI
facet("B",50,13594.5,"EC6 facet")
sscjoint("B",705,13594.5)
add("B",760,13594.5,"taper 0.65↔1.0 µm (100 µm)","width taper","C",TAPER_R)
for x,y,r in [(815.5,13594.5,"straight → arc R≈4.6 mm"),(1548,13656.4,"S-bend inflection R≈±4.6 mm"),(2285.5,13718.2,"arc R≈4.6 mm → MMI port taper")]:
    add("B",x,y,"curvature step: "+r,"circular-arc joint","C",STEP_R)
add("B",2288,13718.2,"MMI input port taper 1.0→2.0 µm in 5 µm","short taper","B",f"included in MMI total; abrupt-step bound {R_mmiport:.0f} dB")
# ---------- arms C and D (MMI -> spirals)
def spiral_arm(arm,yin,yout,ymmi,label):
    # yin: bus line nearest the port side, yout: bus line on the MMI side
    add(arm,2348,ymmi,"MMI output port taper 2.0→1.0 µm in 5 µm","short taper","B",f"included in MMI total; abrupt-step bound {R_mmiport:.0f} dB")
    for x,r in [(2350,"MMI port taper → arc R≈3.0 mm"),(2449.6,"fan-out S-bend inflection R≈±3.0 mm"),(2550.5,"arc → straight")]:
        add(arm,x,yout+(ymmi-yout)*(2550-x)/200,"curvature step: "+r,"circular-arc joint","C",STEP_R)
    add(arm,2600,yout,"taper 1.0↔0.7 µm (200 µm), MMI side","width taper","C",TAPER_R)
    add(arm,2675,yout,"sensing-window edge, MMI side (oxide ↔ liquid cladding), w≈0.81 µm",f"cladding index step: n_eff {NEFF['ox812']:.4f} → {NEFF['wat812']:.4f} (water)","B",f"{R_win_w:.1f} dB water / {R_win_i:.1f} dB IPA (n_eff-Fresnel); in air TM is cut off → loss step","window = layer 60/0")
    add(arm,2750,yout,f"spiral {label}: MMI-side end (0.7 µm, in window)","landmark: Euler bends, R_min≈202–208 µm, curvature continuous","L","no discrete reflection; distributed Rayleigh backscatter")
    xc,yc={"C":(3648.8,14334.3),"D":(3648.8,13104.7)}[arm]
    add(arm,xc,yc,f"spiral {label} S-centre (curvature sign reversal)","landmark: Euler S-bend, curvature passes through 0 continuously","L","no discrete reflection")
    add(arm,2750,yin,f"spiral {label}: port-side end (0.7 µm)","landmark","L","—")
    add(arm,2675,yin,"sensing-window edge, port side (liquid ↔ oxide cladding)","cladding index step","B",f"{R_win_w:.1f} dB water / {R_win_i:.1f} dB IPA (n_eff-Fresnel)","window = layer 60/0")
    add(arm,2600,yin,"taper 0.7↔1.0 µm (200 µm), port side","width taper","C",TAPER_R)
spiral_arm("C",13734.5,13724.5,13720.8,"top half")
spiral_arm("D",13704.5,13714.5,13718.2,"bottom half")
add("C",4740,15515,"taper 1.0↔0.65 µm (100 µm)","width taper","C",TAPER_R)
sscjoint("C",4795,15515,end=False)
facet("C",5450,15515,"right facet y=15515 (spiral top half output)")
for x,y,r in [(2542.6,13704.5,"arc R≈720 µm → straight"),(2176.3,13599.8,"S-bend inflection R≈±720 µm"),(1803.7,13495.5,"ring-coupler straight → arc R≈720 µm"),(1783.7,13495.5,"arc R≈1.5 mm → ring-coupler straight"),(1297.2,13420.2,"S-bend inflection R≈±1.5 mm"),(811.5,13344.5,"straight → arc R≈1.5 mm")]:
    add("D",x,y,"curvature step: "+r,"circular-arc joint","C",STEP_R)
add("D",1793.7,13495.5,"add-drop ring R=150 µm (w 1.0, gap 0.3 µm): through-bus coupler","ring resonance: backscatter inside the ring is resonantly enhanced","R","resonant only (FSR ≈ 0.36 nm at 785 nm); off-resonance ≈ transparent","echoes every ring round trip: 942.5 µm geometric ≈ 1714 µm optical")
add("D",760,13344.5,"taper 1.0↔0.65 µm (100 µm)","width taper","C",TAPER_R)
sscjoint("D",705,13344.5,end=False)
EV[-1]["sf"]=SSC; 
facet("D",50,13344.5,"EC5 facet (RAMAN_OUT)")
# ---------- MMI itself
MMI=[dict(arm="M",x=2290.5,y=13719.5,element="MMI_Mu input wall (W 6.5 µm)",mechanism="multimode section walls / self-imaging",cls="B",R_est="included in MMI total",note="",side="in"),
     dict(arm="M",x=2345.0,y=13719.5,element="MMI_Mu output wall (W 6.5 × L 54.5 µm) — MMI total",mechanism="multimode section walls / self-imaging",cls="B",R_est="−45 to −47 dB total (our earlier EME at 785 nm)",note="",side="out")]
# ---------- TE through port (bus) EC8 -> EC7
T=arms["T"]
for x,y,r in [(1199.5,14219.5,"PBS bus leaves: straight → arc R≈450 µm"),(1250.4,14216.7,"S-bend inflection R≈±450 µm"),(1289.8,14215.0,"arc → straight")]:
    add("T",x,y,"curvature step: "+r,"circular-arc joint","C",STEP_R)
add("T",1315,14215,"taper 0.8→1.0 µm (50 µm)","width taper","C",TAPER_R)
for x,y,r in [(1052.2,13719.7,"arc R≈156 µm → straight"),(939.1,13776.8,"S-bend inflection R≈±156 µm"),(818.5,13844.3,"straight → arc R≈156 µm")]:
    add("T",x,y,"curvature step: "+r,"circular-arc joint","C",STEP_R)
add("T",760,13844.5,"taper 1.0↔0.65 µm (100 µm)","width taper","C",TAPER_R)
add("T",705,13844.5,"SSC100 cell ← 0.65 µm stub","black-box SSC interface","C","unknown; expected weak",sf=T["Lg"],o=T["Lo_water"],oi=T["Lo_IPA"])
add("T",50,13844.5,"EC7 facet (PBS through/TE port)","chip facet","A",facetR,sf=T["Lg"]+SSC,o=T["Lo_water"]+SSC*1.65,oi=T["Lo_IPA"]+SSC*1.65)
# ---------- ring drop bus (resonant only)
P_=arms["P"]; ic=int(np.argmin((P_["x"]-1793.7)**2+(P_["y"]-13193.3)**2))
drop=dict(sc=P_["sf"][ic],oc=P_["opt_water"][ic],L=P_["Lg"]+SSC,Lo=P_["Lo_water"]+SSC*1.65)
print("drop coupler sf from EC4 facet %.1f, EC4->EC3 facet-to-facet %.1f"%(drop["sc"],drop["L"]))
pickle.dump(dict(EV=EV,MMI=MMI,drop=drop),open("events.pkl","wb"))
print(len(EV),"arm events")
