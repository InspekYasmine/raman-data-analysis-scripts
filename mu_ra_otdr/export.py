import pickle, numpy as np, csv, json
from events import arms, SSC, L_MMI, NG_MMI
d=pickle.load(open("events.pkl","rb")); EV,MMI,drop=d["EV"],d["MMI"],d["drop"]
others=pickle.load(open("others.pkl","rb"))
SIDE={"A":"L","B":"L","C":"R","D":"R"}
LG={k:arms[k]["Lg"] for k in "ABCD"}; LO={k:arms[k]["Lo_water"] for k in "ABCD"}; LI={k:arms[k]["Lo_IPA"] for k in "ABCD"}
LAUNCH={"EC8":"A","EC6":"B","EC5":"D","RightEC":"C"}
OM=NG_MMI*L_MMI
def dist(e,launch):
    a=LAUNCH[launch]; b=e["arm"]
    if b=="M":
        near=(e["side"]=="in")==(SIDE[a]=="L")
        g=LG[a]+(0 if near else L_MMI); o=LO[a]+(0 if near else OM); oi=LI[a]+(0 if near else OM)
        return g,o,oi,"MMI"
    if b=="T":
        return (e["sf"],e["o"],e["oi"],"TE through-port of PBS") if launch=="EC8" else (None,None,None,"")
    if b==a: return e["sf"],e["o"],e["oi"],"same arm"
    if b in SIDE and SIDE[b]!=SIDE[a]:
        return (LG[a]+L_MMI+LG[b]-e["sf"], LO[a]+OM+LO[b]-e["o"], LI[a]+OM+LI[b]-e["oi"], "across MMI (−6 dB round-trip split)")
    return None,None,None,"not reached in single pass"
# ids per arm in order of own-facet distance
rows=[]
for arm in ["A","M","C","D","B","T"]:
    sub=[e for e in (MMI if arm=="M" else EV) if e["arm"]==arm]
    if arm!="M": sub=sorted(sub,key=lambda e:e["sf"])
    for k,e in enumerate(sub,1):
        e["id"]=f"{arm}{k}"; rows.append(e)
# ring-drop (resonant) facets
ringD=[e for e in EV if e["arm"]=="D" and e["cls"]=="R"][0]
rows_extra=[]
for nm,xy,sfP in [("EC4 facet (ring drop port, reached from MMI side)",(50,12844.5),0.0),("EC3 facet (ring drop port, reached from EC5 side)",(50,13094.5),drop["L"])]:
    rows_extra.append(dict(arm="Rd",x=xy[0],y=xy[1],element=nm,mechanism="chip facet behind the ring drop port",cls="R",R_est="facet reflection, reached only at ring resonance",note="",sfP=sfP))
# distances for ring-drop facets
half=np.pi*150; ng1=1.8188
def dist_drop(e,launch):
    a=LAUNCH[launch]
    gD=LG["D"]-ringD["sf"]; oD=LO["D"]-ringD["o"]; oiD=LI["D"]-ringD["oi"]  # ring coupler -> MMI face on arm D
    if "EC4" in e["element"] and SIDE[a]=="L":
        base_g=LG[a]+L_MMI+gD; base_o=LO[a]+OM+oD; base_oi=LI[a]+OM+oiD
        return base_g+half+drop["sc"], base_o+half*ng1+drop["oc"], base_oi+half*ng1+drop["oc"], "via ring (resonant), across MMI"
    if "EC3" in e["element"] and launch=="EC5":
        g=ringD["sf"]+half+(drop["L"]-drop["sc"]); o=ringD["o"]+half*ng1+(drop["Lo"]-drop["oc"])
        return g,o,ringD["oi"]+half*ng1+(drop["Lo"]-drop["oc"]),"via ring (resonant)"
    return None,None,None,""
for k,e in enumerate(rows_extra,1): e["id"]=f"R{k}"
ALL=rows+rows_extra
out=[]
for e in ALL:
    r=dict(id=e["id"],cls=e["cls"],element=e["element"],mechanism=e["mechanism"],R_est=e["R_est"],x_um=e["x"],y_um=e["y"])
    for L in LAUNCH:
        g,o,oi,pn=(dist_drop(e,L) if e["arm"]=="Rd" else dist(e,L))
        r[f"d_geo_{L}_um"]=None if g is None else round(g,1)
        r[f"d_opt_{L}_water_um"]=None if o is None else round(o,1)
        if L=="EC8": r["d_opt_EC8_IPA_um"]=None if oi is None else round(oi,1); r["path_from_EC8"]=pn
    r["note"]=e["note"]; out.append(r)
pickle.dump(out,open("events_table.pkl","wb"))
keys=list(out[0].keys())
with open("/home/claude/gds_mu/out/Mu_RA_reflection_events.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); [w.writerow(r) for r in out]
print(len(out),"events")
for r in sorted([r for r in out if r["d_geo_EC8_um"] is not None],key=lambda r:r["d_geo_EC8_um"]):
    if r["cls"] in "ABRL": print(f'{r["id"]:4s} {r["cls"]} {r["d_geo_EC8_um"]:9.1f} {r["d_opt_EC8_water_um"]:9.1f}  ({r["x_um"]:7.1f},{r["y_um"]:8.1f})  {r["element"][:70]:70s} | {r["R_est"][:60]}')
# ---------------- sections for distributed backscatter
sec=[]
for arm,lab in [("A","EC8→PBS→MMI (TM)"),("B","EC6→MMI"),("C","right facet→top spiral→MMI"),("D","EC5→ring→bottom spiral→MMI"),("T","EC8→PBS bus→EC7 (TE)")]:
    a=arms[arm]; s=a["s"]; th=np.unwrap(np.arctan2(np.gradient(a["y"]),np.gradient(a["x"]))); k=np.gradient(th,s)
    ks=np.convolve(k,np.ones(41)/41,"same")
    bend=np.abs(ks)>1/20000; w=a["w"]; tap=np.abs(np.gradient(w,s))>1e-5
    wcls=np.where(tap,"taper",np.round(w,2).astype(str))
    cat=[("window" if a["win"][i] else "oxide",wcls[i],"bend" if bend[i] else "straight") for i in range(len(s))]
    sec.append(dict(arm=arm,path=lab,start_um=0.0,end_um=SSC,region="SSC100 (black box)",width_um="0.2?→0.65",geometry="inverse taper (foundry)",Rmin_um="",ng_used=1.65))
    st=0
    for i in range(1,len(s)+1):
        if i==len(s) or cat[i]!=cat[st]:
            seg=slice(st,i); kk=np.abs(ks[seg]).max()
            g=0.5*(a["opt_water"][st]+a["opt_water"][i-1])
            sec.append(dict(arm=arm,path=lab,start_um=round(SSC+s[st],1),end_um=round(SSC+s[i-1],1),region=cat[st][0],width_um=(f"{w[st]:.2f}→{w[i-1]:.2f}" if cat[st][1]=="taper" else cat[st][1]),
                            geometry=cat[st][2],Rmin_um=("" if cat[st][2]=="straight" else round(1/kk)),ng_used=round((a["opt_water"][i-1]-a["opt_water"][st])/max(s[i-1]-s[st],1e-9),4)))
            st=i
# merge tiny (<2 um) slivers into neighbours
clean=[x for x in sec if x["end_um"]-x["start_um"]>=2 or x["region"].startswith("SSC")]
with open("/home/claude/gds_mu/out/Mu_RA_path_sections.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(clean[0].keys())); w.writeheader(); [w.writerow(r) for r in clean]
print("sections",len(clean))
# ---------------- high-res profiles (2 um)
import zipfile, io
zf=zipfile.ZipFile("/home/claude/gds_mu/out/Mu_RA_path_profiles_2um.zip","w",zipfile.ZIP_DEFLATED)
for arm,lab in [("A","EC8_PBS_MMI"),("B","EC6_MMI"),("C","RightFacet_TopSpiral_MMI"),("D","EC5_Ring_BottomSpiral_MMI"),("T","EC8_PBSbus_EC7_TE")]:
    a=arms[arm]; s=a["s"]; th=np.unwrap(np.arctan2(np.gradient(a["y"]),np.gradient(a["x"]))); k=np.convolve(np.gradient(th,s),np.ones(9)/9,"same")
    idx=np.arange(0,len(s),4)
    buf=io.StringIO(); buf.write("d_geo_from_facet_um,d_opt_water_um,d_opt_IPA_um,x_um,y_um,width_um,curvature_per_um,cladding\n")
    for i in idx: buf.write(f"{SSC+s[i]:.1f},{a['opt_water'][i]:.1f},{a['opt_IPA'][i]:.1f},{a['x'][i]:.2f},{a['y'][i]:.2f},{a['w'][i]:.3f},{k[i]:.3e},{'liquid' if a['win'][i] else 'oxide'}\n")
    zf.writestr(f"{arm}_{lab}.csv",buf.getvalue())
zf.writestr("README.txt","""Centreline profiles of the Raman circuit of GDS_Raman_A_Mu (Mu-RA), 2 um step, extracted from layer 2/0.
d_geo_from_facet_um: geometric distance from the arm's own chip facet (the 655 um Ligentec SSC100 black box is included as a straight 655 um at the start).
d_opt_*: one-way group (optical) length = sum(n_g * dL); n_g from our TM0 mode solver (wers_modes.py, 150 nm SiN, 785 nm): oxide-clad vs liquid-clad by width; SSC assumed n_g = 1.65.
Arms end at the MMI port (A, B at MMI input wall x=2290.5; C, D at MMI output wall x=2345). MMI body 54.5 um (n_g assumed 1.823).
Arm A = TM path EC8 -> PBS bus -> bridge -> output guide -> MMI (the 180 um PBS coupling zone is taken as straight along x).
Arm T = TE through path EC8 -> PBS bus -> EC7 (ends at the EC7 stub; add 655 um for the EC7 facet).
cladding = 'liquid' inside the sensing window (layer 60/0).
""")
zf.close()
json.dump({k:dict(geo_um=round(arms[k]["Lg"],1),opt_water_um=round(arms[k]["Lo_water"],1),opt_IPA_um=round(arms[k]["Lo_IPA"],1)) for k in "ABCDT"},open("/home/claude/gds_mu/work/arm_lengths.json","w"),indent=1)
