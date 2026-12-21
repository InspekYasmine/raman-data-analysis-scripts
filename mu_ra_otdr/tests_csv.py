import pickle, csv
o=pickle.load(open("others.pkl","rb"))
SSC=655; ng=1.8188; ngs=1.65
fac="-14.7 dB to air; ≈ ((1.454−n)/(1.454+n))² into glue/gel"
rows=[]
def r(sid,struct,elem,x,y,d,cls,R,port):
    rows.append(dict(id=sid,structure=struct,element=elem,x_um=x,y_um=y,from_port=port,d_geo_um=round(d,1),d_opt_um=round((min(d,SSC)*ngs+max(d-SSC,0)*ng),1),cls=cls,R_est=R))
def loop(tag,name,pA,yA,pB,yB,L,ring=None,xside=50):
    tot=L+2*SSC
    r(tag+"1",name,f"{pA} facet",xside,yA,0,"A",fac,pA)
    if ring: r(tag+"2",name,ring[0],ring[1],ring[2],SSC+ring[3],"R",ring[4],pA)
    r(tag+"3" if ring else tag+"2",name,f"{pB} facet",xside,yB,tot,"A",fac,pA)
loop("X","ALIGNMENT_LOOP_SOUTH_785 (EC1↔EC2)","EC1",12344.5,"EC2",12594.5,o["EC1-EC2"]["L"])
loop("Y","ALIGNMENT_LOOP_NORTH_785 (EC11↔EC12)","EC11",14844.5,"EC12",15094.5,o["EC11-EC12"]["L"])
loop("Z","TEMP_APA ring test (EC9↔EC10)","EC9",14344.5,"EC10",14594.5,o["EC9-EC10"]["L"],
     ring=("ring R=150 µm, gap 0.3 µm (centre 1690, 14585)",1689.9,14735.2,o["EC9-EC10"]["couplers"][0][0],"resonant only"))
loop("U","RING R75 gap 0.30 (right, y 15765↔16015)","R15765",15765,"R16015",16015,o["R16015-R15765"]["L"],
     ring=("ring R=75 µm, gap 0.30 µm (centre 4005, 15741)",4005,15665,o["R16015-R15765"]["couplers"][0][0],"resonant only"),xside=5450)
loop("V","RING R75 gap 0.35 (right, y 11735↔11985)","R11735",11735,"R11985",11985,o["R11985-R11735"]["L"],
     ring=("ring R=75 µm, gap 0.35 µm (centre 4005, 11711)",4005,11635,o["R11985-R11735"]["couplers"][0][0],"resonant only"),xside=5450)
r("W1","single right EC y=11485 with dead-end stub","R11485 facet",5450,11485,0,"A",fac,"R11485")
r("W2","single right EC y=11485 with dead-end stub","blunt waveguide end (1.0 µm) at x=4690",4690,11485,SSC+105,"A","−30 dB (n_eff-Fresnel, 1.0 µm TM0 into oxide) — a clean calibration reflector","R11485")
with open("/home/claude/gds_mu/out/Mu_RA_test_structures_reflections.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(x) for x in rows]
for x in rows: print(x["id"],x["element"],x["d_geo_um"])
