"""Can a 1-5 C temperature change of the collection fibre (SMA) or of the spectrometer CCD explain the RA20 blank differences?
Effects (per +1 K), applied to the measured average blank of 27 Nov:
 F1 fibre: silica Raman in the collection fibre, Bose-Einstein factor (n+1), on the fibre share of the background (WERS model, upper bound: whole fibre term)
 F2 SMA: coupling into the spectrometer, achromatic, -0.2 %/K (assumed; thermal expansion of SMA mount / focus)
 F3 fibre: 780HP bend-loss edge moving with temperature: loss tilt 0.05 %/K at 1000 nm, rising with wavelength (assumed)
 C1 CCD QE: silicon absorption rises with T near the band edge (d ln alpha/dT, Green 2008), depletion depth from the model's S16010 QE curve
 C2 CCD dark current: doubles every 6.5 K (flat offset; removed by the per-series dark, so only drifts inside a series matter)
 C3 spectrometer: thermal wavelength drift 0.02 nm/K (assumed typical; 0.01-0.05)
Outputs: change in counts at 450 / 1125 / 3000 cm-1, correlation with the observed blank differences, and the glucose error through
the 27 Nov PLS (5 components, trained on all averaged series)."""
import sys, numpy as np, json
sys.path.insert(0,"/home/claude/wers_particles"); import wers_sim as W
from numpy.polynomial import legendre as Lg
from sklearn.cross_decomposition import PLSRegression
from load import load
x,S=load(); S=[s for s in S if not s["ipa"]]; k=(x>350)&(x<3500); xs=x[k]; lam=1e7/(1e7/785-xs)
M=np.array([s["Y"][np.abs(s["Y"]-np.median(s["Y"],0)).max(1)<3000][:,k].mean(0) for s in S]); y=np.array([s["conc"] for s in S]); b=y==0
ref=M[b].mean(0); Dobs=M[b]-ref
U=(xs-xs.mean())/(np.ptp(xs)/2); BAS=np.column_stack([Lg.legval(U,np.eye(9)[j]) for j in range(9)]); flat=lambda v: v-BAS@np.linalg.lstsq(BAS,v,rcond=None)[0]
# model share of the fibre background (collection-side upper bound)
p=W.get_params("inspek_tm150",background="physics"); p.update(P_laser=0.077,t=3.0)
o,_=W.simulate(p,W.build_mixture([],"water"),realise=False); f_fib=np.interp(xs,o["shift_cm1"],o["bg_fibre_e"]/o["total_e"])
T=283.0+0*xs  # fibre near room temperature: use 295 K
Tf=295.0; xe=1.4388*xs/Tf; n=1/np.expm1(xe)
eff={}
eff["F1 fibre Raman (Bose factor)"]=ref*f_fib*(n*xe/Tf)                     # d ln(n+1)/dT = n*x/T
eff["F2 SMA coupling, -0.2 %/K"]=ref*(-0.002)
eff["F3 fibre bend-loss tilt"]=ref*(-0.0005*np.exp((lam-1000)/40))           # 0.05 %/K at 1000 nm, x2.7 per 40 nm
# CCD QE temperature coefficient
lt=np.array([800,850,900,950,1000,1050,1100.]); al=np.array([850,535,306,157,64,16.3,3.5]); cT=np.array([0.0026,0.0029,0.0033,0.0045,0.0059,0.0082,0.014])
QE=np.interp(lam,W.QE_S16010[:,0],W.QE_S16010[:,1]); a_=np.exp(np.interp(lam,lt,np.log(al))); c_=np.interp(lam,lt,cT)
dep=0.55/64.0  # cm: alpha*d = 0.55 at 1000 nm from QE 0.38 vs 0.9 plateau
ad=a_*dep; eff["C1 CCD QE (silicon absorption)"]=ref*(ad*np.exp(-ad)/(-np.expm1(-ad)))*c_
dark_I=(1650-1116)/2.25*3.0; eff["C2 CCD dark current (flat)"]=0*xs+dark_I*np.log(2)/6.5
dR=np.gradient(ref,xs); dnu=1e7/lam**2*0.02; eff["C3 spectrometer drift 0.02 nm/K"]=-dR*dnu
# glucose through the PLS
pls=PLSRegression(5,scale=False).fit(M/1e4,y); g0=pls.predict(ref[None]/1e4).ravel()[0]
pc1=np.linalg.svd(Dobs,full_matrices=False)[2][0]; nar=np.array([flat(v) for v in Dobs]); pcn=np.linalg.svd(nar,full_matrices=False)[2][0]
at=lambda v,c: v[np.argmin(abs(xs-c))]
res={}
print(f"observed blank differences (27 Nov): at 450 cm-1 +-600..2200, at 1125 +-250..440, at 3000 +-40..60 counts; narrow part 40-120 rms")
for name,e in eff.items():
    r={}
    for dT in (1,3,5):
        P=ref+dT*e; r[dT]=dict(c450=float(at(dT*e,450)),c1125=float(at(dT*e,1125)),c3000=float(at(dT*e,3000)),narrow_rms=float(flat(dT*e).std()),dglu=float(pls.predict(P[None]/1e4).ravel()[0]-g0))
    cc=abs(np.corrcoef(e,pc1)[0,1]); ccn=abs(np.corrcoef(flat(e),pcn)[0,1]) if flat(e).std()>0 else 0
    res[name]=dict(per_dT=r,corr_with_observed_PC1=float(cc),corr_narrow=float(ccn))
    print(f"{name:34s} |corr| with observed baseline change {cc:.2f}, narrow {ccn:.2f}")
    for dT in (1,3,5):
        q=r[dT]; print(f"     dT={dT} K: d(450) {q['c450']:+8.1f}  d(1125) {q['c1125']:+7.1f}  d(3000) {q['c3000']:+6.1f}  narrow rms {q['narrow_rms']:6.1f}  glucose error {q['dglu']:+6.2f} g/L")
json.dump(res,open("temp_test.json","w"),indent=1)
np.savez("temp_effects.npz",xs=xs,ref=ref,Dobs=Dobs,**{k.split()[0]:v for k,v in eff.items()})
print("fibre share of background (model): at 450 %.2f, 1125 %.2f, 3000 %.2f"%(at(f_fib,450),at(f_fib,1125),at(f_fib,3000)))
