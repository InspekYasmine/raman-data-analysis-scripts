"""
cho_hump_tracker.py — Topic 06 (Cytiva CHO trial: RA62/RC16 hump)
Purpose : load InSpek dataset CSV exports (';'-separated, 9 metadata cols, 2048 Raman-shift
          cols, then Series, Date), dark-subtract per series, convert to counts/s with the
          integration time INFERRED FROM THE DARK LEVEL (the exported detector_integration_time
          is wrong for some series, e.g. 1.0 for the 6 s IPA and 10 s water runs on 18 Dec),
          and track the broad-background ("hump") level over time.
Inputs  : dataset_<date>_raman_<PROBE>.csv
Outputs : <out>/<PROBE>_hump.csv  (one row per acquisition: Series, Date, tint_used,
          hump levels in several bands, n saturated pixels), plus helper arrays for plotting.
Deps    : numpy, pandas
Date    : 2026-12-19
Example : python3 cho_hump_tracker.py data/dataset_2026-12-18_raman_RA62.csv out/
Notes   : dark(t) calibrated on this detector: 1 s -> ~1146, 6 s -> ~2295, 10 s -> ~3212 counts
          (slope ~229.6 counts/s, offset ~916). Hump bands avoid the strong water/IPA peaks.
"""
import sys, os, numpy as np, pandas as pd

DARK_OFFSET, DARK_SLOPE = 916.0, 229.6          # counts, counts/s (fit on 1/6/10 s darks)
BANDS = {"b550_700": (550, 700), "b1000_1300": (1000, 1300), "b1500_1650": (1500, 1650),
         "b2300_2600": (2300, 2600)}

def load(path):
    df = pd.read_csv(path, sep=";", low_memory=False)
    df["Date"] = pd.to_datetime(df.Date, format="ISO8601")
    num = [c for c in df.columns[:2100] if c.replace(".", "", 1).isdigit()]
    x = np.array(num, float)
    Y = df[num].to_numpy(float)
    meta = df[["Series", "sequence", "measurement_type", "detector_integration_time", "Date"]].copy()
    return x, Y, meta

def process(x, Y, meta):
    out, rows, tints, darks = [], [], [], []
    for s, idx in meta.groupby("Series", sort=False).groups.items():
        m = meta.loc[idx]
        d = m[m.measurement_type == "dark"]; r = m[m.measurement_type == "raw"]
        if len(d) == 0 or len(r) == 0: continue
        dk = Y[d.index].mean(0)
        t = round((dk.mean() - DARK_OFFSET) / DARK_SLOPE)   # integer seconds
        for i in r.index:
            out.append((Y[i] - dk) / t); rows.append(i); tints.append(t); darks.append(dk.mean())
    M = meta.loc[rows].reset_index(drop=True)
    M["tint_used"] = tints; M["tint_exported"] = M.pop("detector_integration_time")
    M["nsat"] = (Y[rows] >= 65535).sum(1)
    S = np.array(out)
    for k, (a, b) in BANDS.items():
        M[k] = np.median(S[:, (x >= a) & (x <= b)], axis=1)
    return S, M

if __name__ == "__main__":
    path, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    x, Y, meta = load(path)
    S, M = process(x, Y, meta)
    probe = os.path.basename(path).split("_")[-1].replace(".csv", "")
    M.to_csv(os.path.join(outdir, f"{probe}_hump.csv"), index=False)
    np.save(os.path.join(outdir, f"{probe}_S.npy"), S); np.save(os.path.join(outdir, "x.npy"), x)
    print(probe, S.shape, "tints used:", sorted(set(M.tint_used)))
