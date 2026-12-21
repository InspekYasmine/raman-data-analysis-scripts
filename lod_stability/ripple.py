"""Static ripple superimposed on the spectra: is it the same in every spectrum (series, days, probes)? Fourier analysis of the
relative ripple q = spectrum / smooth(spectrum) - 1 (Gaussian smooth, sigma 50 cm-1) in 1500-2900 cm-1 (few Raman bands)."""
import numpy as np, glob, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from load import load
plt.rcParams.update({"font.size":12})
DS={"RA20 27 Nov":"x/dataset_2026-11-30_raman.csv","RA20 26 Nov":glob.glob("y/*.csv")[0],"RA08 10 Dec":glob.glob("z/*.csv")[0]}
LO,HI=1500,2900; SIG=50.0
grid=np.arange(LO,HI,1.0)                           # common shift grid (1 cm-1)
lc=0.5*(1e7/(1e7/785-LO)+1e7/(1e7/785-HI))          # centre wavelength of the window
def ripple(x,Y):
    sig=SIG/np.median(np.diff(x)[(x[1:]>LO)&(x[1:]<HI)])
    sm=gaussian_filter1d(Y,sig,axis=-1,mode="nearest"); return np.interp(grid,x,(Y/sm-1).T).T if Y.ndim==1 else np.array([np.interp(grid,x,q) for q in Y/sm-1])
win=np.hanning(len(grid)); NF=16*len(grid); f=np.fft.rfftfreq(NF,1.0); per=1/np.where(f>0,f,np.nan); pnm=lc**2*1e-7*per
def fft(q): return np.fft.rfft((q-q.mean())*win,n=NF)*2/win.sum()          # complex, amplitude in fraction
R={}; Q={}; F={}
for tag,p in DS.items():
    x,S=load(p); M=[];lab=[]
    for s in S:
        Y=s["Y"][np.abs(s["Y"]-np.median(s["Y"],0)).max(1)<3000]; M.append(Y.mean(0)); lab.append("IPA" if s["ipa"] else ("blank" if s["conc"]==0 else "glucose"))
    M=np.array(M); lab=np.array(lab); q=ripple(x,M); Q[tag]=(q,lab); C=np.array([fft(v) for v in q]); F[tag]=C
    wat=lab!="IPA"; qm=q[wat].mean(0)
    r=[np.corrcoef(v,qm)[0,1] for v in q[wat]]; resid=[np.std(v-qm)/np.std(qm) for v in q[wat]]
    rI=[np.corrcoef(v,qm)[0,1] for v in q[~wat]]
    # within one series: single acquisitions vs series mean (first blank)
    s0=[s for s in S if not s["ipa"] and s["conc"]==0][0]; qa=ripple(x,s0["Y"]); ra=[np.corrcoef(v,qa.mean(0))[0,1] for v in qa]
    amp=np.abs(C[wat]); med=np.median(amp,0); sel=(per>15)&(per<150)
    pk=[j for j in range(1,len(med)-1) if sel[j] and med[j]>med[j-1] and med[j]>med[j+1]]; pk=sorted(pk,key=lambda j:-med[j])[:5]
    peaks=[]
    for j in pk:
        ph=np.angle(C[wat][:,j]); Rc=float(np.abs(np.mean(np.exp(1j*ph))))
        peaks.append(dict(period_cm1=float(per[j]),dlambda_nm=float(pnm[j]),nd_um=float(lc**2/(2*pnm[j])/1000),amp_pct=float(100*med[j]),amp_spread_pct=float(100*np.std(amp[:,j])),phase_coherence=Rc,phase_sd_deg=float(np.degrees(np.std(np.unwrap(ph))))))
    R[tag]=dict(n_series=int(wat.sum()),ripple_rms_pct=float(100*np.std(qm)),corr_with_mean=dict(median=float(np.median(r)),min=float(np.min(r))),
                nonshared_fraction_rms=float(np.median(resid)),IPA_corr_with_water_mean=[round(float(v),3) for v in rI],
                single_acquisition_corr=dict(median=float(np.median(ra)),min=float(np.min(ra))),peaks=peaks)
    print(f"\n{tag}: {wat.sum()} water series; ripple rms {100*np.std(qm):.2f} %; corr of each series with the day mean: median {np.median(r):.3f}, min {np.min(r):.3f}; "
          f"non-shared part {100*np.median(resid):.0f} % of the ripple rms; IPA vs water ripple corr {np.round(rI,3).tolist()}; single 3 s spectrum vs series mean: median r {np.median(ra):.2f}")
    for d in peaks: print("   period %.1f cm-1 = %.2f nm at %.0f nm (n*d %.0f um): amplitude %.2f %% (spread %.3f), phase coherence %.3f (SD %.1f deg)"%(d["period_cm1"],d["dlambda_nm"],lc,d["nd_um"],d["amp_pct"],d["amp_spread_pct"],d["phase_coherence"],d["phase_sd_deg"]))
tags=list(DS)
print()
for a in range(3):
    for b in range(a+1,3):
        qa=Q[tags[a]][0][Q[tags[a]][1]!="IPA"].mean(0); qb=Q[tags[b]][0][Q[tags[b]][1]!="IPA"].mean(0)
        best=max(((np.corrcoef(qa[max(0,s):len(qa)+min(0,s)],qb[max(0,-s):len(qb)-max(0,s)])[0,1],s) for s in range(-15,16)))
        print(f"{tags[a]} vs {tags[b]}: ripple corr {np.corrcoef(qa,qb)[0,1]:.3f} (best {best[0]:.3f} at shift {best[1]} cm-1)"); R[f"{tags[a]} vs {tags[b]}"]=dict(corr=float(np.corrcoef(qa,qb)[0,1]),best=float(best[0]),shift=int(best[1]))
json.dump(R,open("ripple.json","w"),indent=1)
# figure
cols={"RA20 27 Nov":"#C2561A","RA20 26 Nov":"#E39A63","RA08 10 Dec":"#2F6FB0"}
fig=plt.figure(figsize=(19,11)); gs=fig.add_gridspec(2,3,height_ratios=[1,1.05])
ax0=fig.add_subplot(gs[0,:])
for tag in tags:
    q,lab=Q[tag]; ax0.plot(grid,100*q[lab!="IPA"].mean(0),c=cols[tag],lw=1.3,label=f"{tag}, mean of all water series")
ax0.set_xlim(LO,HI); ax0.set_xlabel("Raman shift (cm⁻¹)"); ax0.set_ylabel("Ripple (% of signal)"); ax0.grid(alpha=.25); ax0.legend(frameon=False,fontsize=10,ncol=3,loc="upper left")
sec=ax0.secondary_xaxis("top",functions=(lambda s:1e7/(1e7/785-np.minimum(s,12000)),lambda l:1e7/785-1e7/np.maximum(l,1))); sec.set_xlabel("Wavelength (nm)")
ax0.set_title("Ripple superimposed on the spectra (spectrum / smooth − 1)",pad=30)
for i,tag in enumerate(tags):
    a=fig.add_subplot(gs[1,i]); q,lab=Q[tag]; amp=100*np.abs(F[tag]); s=(per>12)&(per<200)
    for j in range(len(q)):
        a.plot(pnm[s],amp[j][s],c={"blank":"#222222","glucose":cols[tag],"IPA":"#2CA02C"}[lab[j]],lw=.6,alpha=.45 if lab[j]!="IPA" else .9)
    for kk,c_ in (("blank","#222222"),("glucose",cols[tag]),("IPA","#2CA02C")): a.plot([],[],c=c_,label=f"{kk} series")
    a.set_xlim(0,pnm[s].max()); a.set_ylim(0,None); a.set_xlabel(f"Fringe spacing Δλ at {lc:.0f} nm (nm)"); a.set_ylabel("Ripple amplitude (%)")
    a.set_title(f"{tag}: Fourier of each series' ripple"); a.grid(alpha=.25); a.legend(frameon=False,fontsize=9)
    for idx,d in enumerate(R[tag]["peaks"][:3]): a.annotate(f"{d['dlambda_nm']:.1f} nm\n({d['period_cm1']:.0f} cm⁻¹, n·d {d['nd_um']:.0f} µm)",(d["dlambda_nm"],d["amp_pct"]),xytext=[(10,-4),(25,-70),(10,4)][idx],textcoords="offset points",fontsize=9,arrowprops=dict(arrowstyle="-",color="0.5",lw=.6))
plt.tight_layout(); plt.savefig("/home/claude/outputs/ripple_all_spectra.png",dpi=130)
