import pandas as pd, numpy as np, re
def load(path="x/dataset_2026-11-30_raman.csv"):
    d=pd.read_csv(path,sep=";"); cols=[c for c in d.columns if c.replace('.','',1).isdigit()]; x=np.array(cols,float)
    S=[]
    for ser,g in d.groupby("Series",sort=False):
        dk=g[g.measurement_type=="dark"][cols].values.astype(float); L=g[g.measurement_type!="dark"]
        Y=L[cols].values.astype(float)-dk.mean(0)
        m=re.search(r"_(\d+(?:[.,]\d+)?)(\(d\))?gL(\((\w+)\))?_",ser)
        S.append(dict(name=ser,Y=Y,t=pd.to_datetime(L.Date).values,it=float(L.detector_integration_time.iloc[0]),
                      conc=float(m.group(1).replace(",",".")) if m else np.nan, rep=("d" if m and (m.group(2) or m.group(4)=="d") else (m.group(4) if m else None)), ipa="IPA" in ser))
    return x,S
