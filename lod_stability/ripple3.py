import numpy as np, glob
from scipy.ndimage import gaussian_filter1d
from load import load
DS={"RA20 27 Nov":"x/dataset_2026-11-30_raman.csv","RA08 10 Dec":glob.glob("z/*.csv")[0]}
for tag,p in DS.items():
    x,S=load(p); B=[s for s in S if not s["ipa"] and s["conc"]==0]
    M=np.mean([s["Y"][np.abs(s["Y"]-np.median(s["Y"],0)).max(1)<3000].mean(0) for s in B],0)
    sig=50/np.median(np.diff(x)[(x[1:]>1500)&(x[1:]<2900)]); q=M/gaussian_filter1d(M,sig,mode="nearest")-1
    print(tag)
    for c in (1300,1550,1800,2050,2300,2550,2800,3050):
        lo,hi=c-250,c+250; g=np.arange(lo,hi,1.0); v=np.interp(g,x,q); w=np.hanning(len(g)); NF=32*len(g)
        F=np.abs(np.fft.rfft((v-v.mean())*w,n=NF))*2/w.sum(); per=1/np.where(np.fft.rfftfreq(NF,1.0)>0,np.fft.rfftfreq(NF,1.0),np.nan)
        s=(per>38)&(per<62); j=np.nanargmax(np.where(s,F,np.nan)); lam=1e7/(1e7/785-c)
        print(f"   {lo}-{hi} cm-1 (~{lam:.0f} nm): strongest 38-62 cm-1 component {per[j]:.1f} cm-1 = {lam**2*1e-7*per[j]:.2f} nm, amplitude {100*F[j]:.2f} %, signal {np.interp(c,x,M):.0f} counts")
