import pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":"#c2c2c2","axes.labelcolor":"#666666","xtick.color":"#666666","ytick.color":"#666666"})
EV=pickle.load(open("events_table.pkl","rb"))
E={e["id"]:e for e in EV}
d=lambda i:E[i]["d_opt_EC8_water_um"]/1000
COL={"A":"#257de0","B":"#f47230","R":"#00b894","L":"#f2a600","C":"#ee7fac"}
pts=[("A1","EC8 facet (launch)",-14.7,"A",True),("A8","",-28.7,"B",False),("A9","",-31.0,"B",False),("A10","",-28.7,"B",False),
     ("M2","MMI_Mu (EME)",-46,"B",True),("C9","window edge, MMI side\n(C9 + D16, same delay)",-37.5,"B",True),("T10","EC7 facet (TE through)",-14.7,"A",True),
     ("C5","window edge, port side\n(C5 + D12, same delay)",-37.5,"B",True),("D1","EC5 facet",-14.7,"A",True),("C1","right facet",-14.7,"A",True)]
fig,(a1,a2)=plt.subplots(1,2,figsize=(14,5.6),sharey=True,gridspec_kw=dict(width_ratios=[1,1.25],wspace=.05))
for ax,(lo,hi) in [(a1,(-0.2,6.4)),(a2,(134.5,147))]:
    ax.axvspan(max(lo,d("C8")),min(hi,d("C6")),color="#e6f0fb",zorder=0)
    for i,lab,R,c,solid in pts:
        x=d(i)
        if not lo<=x<=hi: continue
        ax.vlines(x,-70,R,color=COL[c],lw=1.2 if solid else .9,ls="-" if solid else ":")
        ax.scatter([x],[R],s=46,marker="o" if c=="A" else "s",facecolor=COL[c] if solid else "white",edgecolor=COL[c],zorder=5,lw=1.2)
        if not lab: continue
        dx,ha={"T10":(-6,"right"),"C9":(-6,"right"),"C1":(-6,"right"),"M2":(-6,"right")}.get(i,(5,"left"))
        ax.annotate(f"{i}  {lab}\n{x:.2f} mm",(x,R),xytext=(dx,4),textcoords="offset points",fontsize=7.5,color="#191919",ha=ha)
    for e in EV:
        x=e["d_opt_EC8_water_um"]
        if x is None: continue
        x/=1000
        if e["cls"]=="C" and lo<=x<=hi: ax.vlines(x,-70,-64,color=COL["C"],lw=.9)
        if e["cls"]=="R" and lo<=x<=hi:
            ax.vlines(x,-70,-20,color=COL["R"],lw=1,ls="--")
            ax.annotate(f'{e["id"]}  {"ring R=150 µm" if e["id"]=="D7" else "EC4 facet via ring drop"}\n(resonant only)  {x:.2f} mm',(x,-20),xytext=(4,4 if e["id"]=="D7" else -26),textcoords="offset points",fontsize=7.5,color="#191919")
    ax.set_xlim(lo,hi); ax.grid(axis="y",color="#e7e7e7",lw=.6); ax.set_axisbelow(True)
a1.annotate("A8 / A9 / A10  PBS blunt ends\n(bridge start, output-guide start, bridge end)\n%.2f / %.2f / %.2f mm"%(d("A8"),d("A9"),d("A10")),(d("A10"),-28.7),xytext=(8,6),textcoords="offset points",fontsize=7.5,color="#191919")
a1.text(5.6,-52,"spiral\n(distributed\nbackscatter\nonly) →",fontsize=7.5,color="#1b64be")
a2.text(134.6,-55,"← spiral ends",fontsize=7.5,color="#1b64be")
a1.set_ylim(-70,-8); a1.set_ylabel("local reflectance at the site (dB, estimate)")
a1.set_xlabel("one-way group length from EC8 facet (mm), water in window"); a2.set_xlabel("one-way group length from EC8 facet (mm), water in window")
a1.text(0.1,-67.5,"weak sites (tapers, curvature steps, SSC joints)",fontsize=7.5,color="#b0306a")
fig.suptitle("Mu-RA, launch at EC8 (RAMAN_IN): where the reflection sites fall on an OTDR distance axis",x=.06,ha="left",fontsize=11,color="#191919")
fig.text(.06,.905,"Local reflectance only: propagation loss, SSC loss (1–2 dB/pass) and the −6 dB MMI round-trip split are not applied. Hollow = upper bound × power left in that guide (needs the PBS model). Facets: value to air.",fontsize=8,color="#666666")
fig.subplots_adjust(left=.06,right=.98,top=.86,bottom=.11)
fig.savefig("/home/claude/gds_mu/out/Mu_RA_OTDR_event_positions_EC8.png",dpi=150); print("ok")
