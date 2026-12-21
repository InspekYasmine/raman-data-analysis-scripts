import numpy as np, glob
from scipy.ndimage import gaussian_filter1d
from load import load
DS={"RA20 27 Nov":"x/dataset_2026-11-30_raman.csv","RA20 26 Nov":glob.glob("y/*.csv")[0],"RA08 10 Dec":glob.glob("z/*.csv")[0]}
LO,HI=1550,2700; grid=np.arange(LO,HI,1.0); win=np.hanning(len(grid)); NF=16*len(grid); f=np.fft.rfftfreq(NF,1.0); per=1/np.where(f>0,f,np.nan)
def rip(x,Y):
    sig=50/np.median(np.diff(x)[(x[1:]>LO)&(x[1:]<HI)]); sm=gaussian_filter1d(Y,sig,axis=-1,mode="nearest"); q=Y/sm-1
    return np.array([np.interp(grid,x,v) for v in np.atleast_2d(q)])
for tag,p in DS.items():
    x,S=load(p)
    W=[s for s in S if not s["ipa"]]; B=[s for s in W if s["conc"]==0]; I=[s for s in S if s["ipa"]]
    mean=lambda s: s["Y"][np.abs(s["Y"]-np.median(s["Y"],0)).max(1)<3000].mean(0)
    qB=rip(x,np.array([mean(s) for s in B])); qm=qB.mean(0)
    # noise floor of a series-mean ripple: split each blank series into odd/even acquisitions
    nz=[]
    for s in B:
        Y=s["Y"]; a=rip(x,Y[0::2].mean(0))[0]; b=rip(x,Y[1::2].mean(0))[0]; nz.append(np.std(a-b)/2)   # SD of the mean of all = (odd-even)/2
    nonsh=[np.std(v-qm) for v in qB]
    print(f"{tag}: blanks only: ripple rms {100*np.std(qm):.2f} %; blank-to-blank non-shared rms {100*np.median(nonsh):.3f} % (noise floor {100*np.median(nz):.3f} %) -> excess {100*np.sqrt(max(np.median(nonsh)**2-np.median(nz)**2,0)):.3f} %")
    j=np.nanargmin(abs(per-(49.9 if "RA20" in tag else 46.9)))
    cf=lambda q: np.fft.rfft((q-q.mean())*win,n=NF)[j]*2/win.sum()
    cw=cf(qm)
    for s in I:
        qi=rip(x,mean(s))[0]; ci=cf(qi)
        print(f"   {s['name'][9:40]}: corr with water ripple {np.corrcoef(qi,qm)[0,1]:.2f}; at {per[j]:.1f} cm-1 amplitude {100*abs(ci):.2f} % vs water {100*abs(cw):.2f} %, phase diff {np.degrees(np.angle(ci/cw)):+.0f} deg; ripple rms {100*np.std(qi):.2f} %")
