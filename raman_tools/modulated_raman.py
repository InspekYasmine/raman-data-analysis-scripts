#!/usr/bin/env python3
"""modulated_raman.py - shifted-excitation (modulated) Raman analysis.

Usage:  python modulated_raman.py                      (file dialog + menu)
        python modulated_raman.py data.csv -a all
        python modulated_raman.py data.csv -a pca integrate --int-range 500 2000
Outputs PNG figures, loadings/scores/reconstructed CSV and a summary in <file>_modulated/.
Requires: numpy, scipy, matplotlib (pandas only for row-per-acquisition CSV files).
"""
# ======================================================================
# Spectrum loader shared by modulated_raman.py and raman_stability.py
# Supported inputs
#   * Wasatch ENLIGHTEN CSV export (column-per-spectrum, metadata rows on top)
#   * Device JSON export ({"spectra": [...], "context": {...}}) with dark frame
#   * Semicolon CSV (one row per acquisition, numeric column headers = axis,
#     'measurement_type' dark/raw rows)
#   * Generic CSV: first column = axis, other columns = spectra
# ======================================================================
import csv, json, os, re
import numpy as np

def _to_float(s):
    try: return float(s)
    except (TypeError, ValueError): return None

def nu_from_wl(wl, lam0):  return 1e7 / lam0 - 1e7 / np.asarray(wl, float)
def wl_from_nu(nu, lam0):  return 1e7 / (1e7 / lam0 - np.asarray(nu, float))

def _empty():
    return dict(source=None, fmt=None, wl=None, nu=None, spectra=None, dark=None,
                labels=None, laser_nm=None, laser_per_spectrum=None,
                laser_temp=None, times=None, roi=None, meta={}, notes=[])

# ---------------------------------------------------------------- ENLIGHTEN
def _load_enlighten(path, field="Processed"):
    rows = list(csv.reader(open(path, newline="", encoding="utf-8-sig")))
    meta = {}
    hdr = None
    for k, r in enumerate(rows):
        if r and r[0].strip() == "Pixel":
            hdr = k; break
        if r and r[0].strip() and len(r) > 2:
            meta[r[0].strip()] = [c.strip() for c in r[2:]]
    if hdr is None:
        raise ValueError("ENLIGHTEN header row 'Pixel,...' not found")
    names = [c.strip() for c in rows[hdr]]
    labels_row = [c.strip() for c in rows[hdr - 1]] if hdr > 0 else [""] * len(names)
    data = np.array([[_to_float(c) for c in r[:len(names)]] for r in rows[hdr + 1:]
                     if r and _to_float(r[0]) is not None], float)
    d = _empty(); d.update(fmt="ENLIGHTEN CSV", meta=meta)
    low = [n.lower() for n in names]
    cols = [i for i, n in enumerate(names) if n.lower() == field.lower()]
    if not cols:  # fall back to anything that is not an axis column
        cols = [i for i, n in enumerate(low) if n not in ("pixel", "wavelength", "wavenumber")]
    d["spectra"] = data[:, cols].T
    d["labels"] = [labels_row[i] if i < len(labels_row) and labels_row[i] else f"spectrum {j+1}"
                   for j, i in enumerate(cols)]
    lw = meta.get("Laser Wavelength", [])
    d["laser_nm"] = _to_float(lw[0]) if lw else None
    if "wavelength" in low: d["wl"] = data[:, low.index("wavelength")]
    if "wavenumber" in low: d["nu"] = data[:, low.index("wavenumber")]
    pix = data[:, low.index("pixel")] if "pixel" in low else np.arange(len(data))
    rs, re_ = meta.get("ROI Pixel Start", [None])[0], meta.get("ROI Pixel End", [None])[0]
    if rs is not None and _to_float(rs) is not None:
        d["roi"] = (pix >= _to_float(rs)) & (pix <= _to_float(re_ if re_ else pix.max()))
    d["times"] = meta.get("Timestamp")
    # excitation wavelength encoded in the label, e.g. "35degC_784" or "25degC_785.2"
    lp = []
    for lab in d["labels"]:
        nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", lab)]
        cand = [x for x in nums if d["laser_nm"] and abs(x - d["laser_nm"]) < 25]
        lp.append(cand[-1] if cand else None)
    if all(v is not None for v in lp) and len(set(lp)) > 1:
        d["laser_per_spectrum"] = lp
    temps = []
    for lab in d["labels"]:
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*deg", lab, re.I)
        temps.append(float(m.group(1)) if m else None)
    if all(t is not None for t in temps): d["laser_temp"] = temps
    return d

# --------------------------------------------------------------------- JSON
def _load_json(path):
    J = json.load(open(path, encoding="utf-8"))
    ctx = J.get("context", {})
    sp = sorted(J["spectra"], key=lambda s: s.get("sequence", 0))
    sp = [s for s in sp if not s.get("is_deleted")]
    d = _empty(); d["fmt"] = "device JSON"
    d["spectra"] = np.array([s["intensities"] for s in sp], float)
    d["times"] = [s.get("created_at") for s in sp]
    d["labels"] = [f"#{s.get('sequence', i+1)}" for i, s in enumerate(sp)]
    specs = ctx.get("spectrometers", [])
    if specs and specs[0].get("wavenumbers"): d["nu"] = np.array(specs[0]["wavenumbers"], float)
    if specs and specs[0].get("wavelengths"): d["wl"] = np.array(specs[0]["wavelengths"], float)
    lasers = ctx.get("lasers", [])
    if lasers: d["laser_nm"] = lasers[0].get("wavelength")
    acq = {a.get("batch"): a for a in ctx.get("acquisition_settings", [])}
    darks = {k.get("id"): k for k in ctx.get("dark_calibrations", [])}
    # dark frame belonging to the acquisition settings of the first batch
    a0 = acq.get(sp[0].get("batch")) or (list(acq.values())[0] if acq else {})
    dk = darks.get(a0.get("dark_calibration")) or (list(darks.values())[0] if darks else None)
    if dk and dk.get("intensities") and len(dk["intensities"]) == d["spectra"].shape[1]:
        d["dark"] = np.array(dk["intensities"], float)
        d["meta"]["dark_created_at"] = dk.get("created_at")
        if dk.get("integration_time") and a0.get("integration_time") and \
           abs(dk["integration_time"] - a0["integration_time"]) > 1e-9:
            d["notes"].append(f"dark integration time {dk['integration_time']} s differs from "
                              f"acquisition {a0['integration_time']} s")
    temps = [acq.get(s.get("batch"), {}).get("laser_temp_setpoint") for s in sp]
    if all(t is not None for t in temps): d["laser_temp"] = temps
    b = ctx.get("batches", [])
    d["meta"].update({k: a0.get(k) for k in ("integration_time", "laser_power_setpoint",
                     "laser_temp_setpoint", "laser_tec_active", "n_acquisitions")})
    if b: d["meta"]["batch_name"] = b[0].get("name")
    return d

# ----------------------------------------------------------- semicolon rows
def _load_rows(path, delim):
    import pandas as pd
    df = pd.read_csv(path, sep=delim)
    xcols = [c for c in df.columns if _to_float(c) is not None]
    d = _empty(); d["fmt"] = "row-per-acquisition CSV"
    if "measurement_type" in df.columns:
        dark = df[df.measurement_type.astype(str).str.lower() == "dark"]
        df = df[df.measurement_type.astype(str).str.lower() != "dark"]
        if len(dark): d["dark"] = dark[xcols].astype(float).mean(0).values
    d["spectra"] = df[xcols].astype(float).values
    d["nu"] = np.array([float(c) for c in xcols])
    d["notes"].append("axis taken from numeric column headers and assumed to be Raman shift (cm-1)")
    if "sequence" in df.columns: d["labels"] = [f"#{s}" for s in df["sequence"]]
    for c in ("Date", "date", "timestamp"):
        if c in df.columns: d["times"] = list(df[c]); break
    for c in ("laser_tec_target_temperature", "laser_temp_setpoint"):
        if c in df.columns and df[c].notna().all(): d["laser_temp"] = list(df[c].astype(float))
    if "Series" in df.columns: d["meta"]["batch_name"] = str(df["Series"].iloc[0])
    return d

# ------------------------------------------------------------ generic CSV
def _load_generic(path, delim):
    A = np.genfromtxt(path, delimiter=delim, skip_header=1)
    A = A[~np.isnan(A).any(1)]
    head = open(path, encoding="utf-8-sig").readline().strip().split(delim)
    d = _empty(); d["fmt"] = "generic CSV"
    x = A[:, 0]; d["spectra"] = A[:, 1:].T
    d["labels"] = head[1:] if len(head) == A.shape[1] else None
    if "wavel" in head[0].lower() or (x.min() > 300 and x.max() < 1200 and "cm" not in head[0].lower()):
        d["wl"] = x
    else:
        d["nu"] = x
    return d

# ---------------------------------------------------------------- dispatch
def load_spectra(path, laser_nm=None, field="Processed"):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        d = _load_json(path)
    else:
        first = open(path, encoding="utf-8-sig").readline()
        delim = ";" if first.count(";") > first.count(",") else ","
        if first.startswith("ENLIGHTEN") or "Measurement ID" in open(path, encoding="utf-8-sig").read(4000):
            d = _load_enlighten(path, field)
        elif "measurement_type" in first or sum(_to_float(c) is not None for c in first.split(delim)) > 2:
            d = _load_rows(path, delim)
        else:
            d = _load_generic(path, delim)
    d["source"] = path
    if laser_nm: d["laser_nm"] = laser_nm
    if d["labels"] is None: d["labels"] = [f"spectrum {i+1}" for i in range(len(d["spectra"]))]
    lam0 = d["laser_nm"]
    if d["wl"] is None and d["nu"] is not None and lam0: d["wl"] = wl_from_nu(d["nu"], lam0)
    if d["nu"] is None and d["wl"] is not None and lam0: d["nu"] = nu_from_wl(d["wl"], lam0)
    if d["nu"] is None and d["wl"] is None:
        raise ValueError("no spectral axis found")
    if d["nu"] is None:
        d["notes"].append("laser wavelength unknown: Raman-shift axis unavailable (use --laser)")
    return d

def dark_subtract(d):
    if d["dark"] is not None:
        return d["spectra"] - d["dark"][None, :], True
    return d["spectra"].copy(), False
# ======================================================================
# Modulated (shifted-excitation) Raman analysis
# ======================================================================
import argparse, sys, os
import matplotlib
if __name__ == "__main__" and not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from scipy import sparse
from scipy.sparse.linalg import spsolve

ANALYSES = {"spectra": "raw spectra vs wavelength and vs Raman shift",
            "pca": "PC1 = modulated (derivative-like) Raman spectrum",
            "integrate": "integrate PC1 -> fluorescence-free Raman spectrum",
            "pcs": "all principal components side by side",
            "all": "everything above"}

def als_baseline(y, lam=1e6, p=0.01, n_iter=10):
    """Asymmetric least squares baseline (Eilers & Boelens 2005)."""
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2), format="csc")
    P = lam * D.dot(D.T)
    w = np.ones(L)
    for _ in range(n_iter):
        W = sparse.diags(w, 0, format="csc")
        z = spsolve(W + P, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z

def pca_svd(A):
    """Mean-centre rows of A, SVD. Returns mean, scores T=U*S, singular values S, loadings Vt."""
    mu = A.mean(0)
    U, S, Vt = np.linalg.svd(A - mu, full_matrices=False)
    return mu, U * S, S, Vt

def measure_excitation_shift(wl, Y, hp_window=51, n_peaks=6, search_px=25, skip=None):
    """Relative excitation shift per spectrum in cm-1 (absolute wavenumber 1/lambda).
    Tracks the strongest narrow bands: a laser shift dk moves every Raman band by the
    same dk in absolute wavenumber, while fluorescence / filter edge / etalon stay put.
    Returns (shift per spectrum, list of tracked band wavelengths)."""
    k = 1e7 / wl
    w = min(hp_window | 1, (Y.shape[1] // 2) * 2 - 1)
    hp = Y - savgol_filter(Y, w, 2, axis=1)
    m = hp.mean(0)
    lo = skip if skip is not None else int(0.05 * len(m))
    valid = np.zeros(len(m), bool); valid[lo:len(m) - search_px] = True
    pk, pr = find_peaks(np.where(valid, m, m.min()), prominence=0, distance=2 * search_px)
    prom = pr["prominences"]
    keep = np.argsort(prom)[::-1][:n_peaks]
    pk = [pk[i] for i in keep if prom[i] > 0.15 * prom.max()]
    shifts, used = [], []
    for p in pk:
        a, b = max(p - search_px, 1), min(p + search_px, len(m) - 2)
        cen = []
        for y in hp:
            j = a + int(np.argmax(y[a:b]))
            y0, y1, y2 = y[j - 1], y[j], y[j + 1]
            den = y0 - 2 * y1 + y2
            f = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            f = float(np.clip(f, -1, 1))
            cen.append(np.interp(j + f, np.arange(len(k)), k))
        cen = np.array(cen); shifts.append(cen - cen.mean()); used.append(wl[p])
    if not shifts:
        return np.zeros(len(Y)), []
    shifts = np.array(shifts)
    sh = np.median(shifts, axis=0)          # median over bands: robust to one mis-tracked band
    return sh - sh.mean(), used

def filter_edge(nu, mean):
    """Raman shift where the long-pass edge ends (mean first reaches 50% of max in first 30%)."""
    n = max(5, int(0.3 * len(nu)))
    seg = mean[:n]; thr = 0.5 * mean.max()
    idx = np.argmax(seg >= thr) if (seg >= thr).any() else 0
    return nu[idx]

def run(d, analyses, outdir, int_range=None, excitation="auto", sg=9, als_lam=1e6,
        als_p=0.01, force=False, show=False):
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(d["source"]))[0]
    log = []
    def say(s=""):
        print(s); log.append(s)

    Y, dark_used = dark_subtract(d)
    keep = d["roi"] if d["roi"] is not None else np.ones(Y.shape[1], bool)
    Y = Y[:, keep]
    wl = d["wl"][keep] if d["wl"] is not None else None
    nu = d["nu"][keep] if d["nu"] is not None else None
    labels = d["labels"]; N, M = Y.shape
    lam0 = d["laser_nm"]
    x = nu if nu is not None else wl
    if nu is not None:
        xlab = "Raman shift (cm$^{-1}$)" + (f", λex = {lam0:.1f} nm" if lam0 else "")
    else:
        xlab = "Wavelength (nm)"

    say(f"File: {d['source']}  [{d['fmt']}]")
    say(f"{N} spectra × {M} pixels" + (" (ROI applied)" if d['roi'] is not None else "")
        + ("; dark subtracted" if dark_used else ""))
    for n_ in d["notes"]: say("note: " + n_)
    if N < 2: sys.exit("Need at least 2 spectra taken at different excitation wavelengths.")
    if M < 50: sys.exit(f"Only {M} points per spectrum - this is not a full spectrum export. "
                        "The modulated method needs full spectra (hundreds of pixels).")

    # --- does the excitation actually change? ---------------------------
    same_exc = bool(d["laser_temp"]) and len(set(d["laser_temp"])) == 1 and not d["laser_per_spectrum"]
    if same_exc:
        say(f"WARNING: all spectra share the same laser temperature ({d['laser_temp'][0]}). "
            "The modulated method needs different excitation wavelengths; "
            "for repeated identical acquisitions use raman_stability.py instead.")
    dk = None
    if wl is not None:
        edge_px = None
        if nu is not None:
            e = filter_edge(np.sort(nu), Y.mean(0)[np.argsort(nu)]) + 100
            edge_px = int(np.argmin(np.abs(nu - e)))
        dk, tracked = measure_excitation_shift(wl, Y, skip=edge_px)
        say("Bands tracked for the shift estimate (nm): " + ", ".join(f"{t:.1f}" for t in tracked))
        px = np.median(np.abs(np.diff(1e7 / wl)))
        say("Measured relative excitation shift (cm-1, absolute wavenumber): "
            + ", ".join(f"{l}: {v:+.2f}" for l, v in zip(labels, dk)))
        say(f"  total span {np.ptp(dk):.2f} cm-1 = {np.ptp(dk)/px:.2f} pixel "
            f"≈ {np.ptp(dk)*lam0**2*1e-7:.3f} nm in laser wavelength")
        small = np.ptp(dk) < 0.1 * px
        if small:
            say("WARNING: excitation shift < 0.1 pixel - PC1 will be mostly noise.")
        if d["laser_per_spectrum"]:
            lab = np.array(d["laser_per_spectrum"], float)
            dk_lab = 1e7 / lab - np.mean(1e7 / lab)
            r = np.corrcoef(dk, dk_lab)[0, 1] if np.ptp(dk_lab) > 0 else 0
            say(f"  labelled excitation implies span {np.ptp(dk_lab):.2f} cm-1; "
                f"correlation with measured = {r:+.2f}")
            if r < 0:
                say("  WARNING: labelled excitation wavelengths run OPPOSITE to the measured band shifts "
                    "- temperature/wavelength labels may be swapped or wrong.")
            elif np.ptp(dk_lab) > 0 and not 0.5 < np.ptp(dk) / np.ptp(dk_lab) < 2:
                say("  WARNING: measured and labelled tuning ranges differ by more than 2x.")
    else:
        small = False

    # --- PCA on the detector axis ----------------------------------------
    Yn = Y / Y.sum(1, keepdims=True) * M            # area normalisation
    mu, T, S, Vt = pca_svd(Yn)
    ev = S**2 / np.sum(S**2)
    order = np.argsort(x)
    xs, sidx = x[order], order

    pc1 = Vt[0] * np.abs(T[:, 0]).max()
    # sign convention: choose sign so that the integrated spectrum has positive peaks
    edge = filter_edge(xs, mu[sidx]) if nu is not None else xs[0]
    if int_range is None:
        lo = edge + 200 if nu is not None else xs[0]
        int_range = (lo, xs[-1])
    im = (xs >= int_range[0]) & (xs <= int_range[1])
    def reconstruct(sig):
        s = savgol_filter(sig[sidx], sg, 2) if sg > 2 else sig[sidx]
        I = np.cumsum(s[im] * np.gradient(xs[im]))
        b = als_baseline(I, als_lam, als_p)
        return s, I, b, I - b
    s, I, b, R = reconstruct(pc1)
    if -R.min() > R.max():
        pc1, T[:, 0], Vt[0] = -pc1, -T[:, 0], -Vt[0]
        s, I, b, R = reconstruct(pc1)
    say(f"PCA (area-normalised, mean-centred): variance = "
        + ", ".join(f"PC{i+1} {100*v:.3g}%" for i, v in enumerate(ev)))
    say("PC1 scores: " + ", ".join(f"{l}: {t:+.3g}" for l, t in zip(labels, T[:, 0])))
    if dk is not None and N > 2:
        say(f"  |corr(PC1 score, measured shift)| = {abs(np.corrcoef(T[:,0], dk)[0,1]):.2f} "
            "(close to 1 -> PC1 is the modulation component)")
    small = small or same_exc
    if dk is not None and N > 3 and abs(np.corrcoef(T[:, 0], dk)[0, 1]) < 0.5:
        say("WARNING: PC1 does not follow the measured band shift - PC1 is not a modulation component.")
        small = True
    say(f"Note: with N = {N} spectra only N-1 = {N-1} components are non-zero.")

    pk, _ = find_peaks(R, prominence=0.08 * R.max(), distance=10)
    xi = xs[im]
    if len(pk):
        say("Reconstructed Raman bands (cm-1, rel. intensity): "
            + ", ".join(f"{xi[p]:.0f} ({R[p]/R.max():.2f})" for p in pk))

    cols = ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd", "#8c564b"]
    cmap = [cols[i % len(cols)] for i in range(N)] if N <= 6 else plt.cm.viridis(np.linspace(0, 1, N))
    figs = []
    want = set(ANALYSES) - {"all"} if "all" in analyses else set(analyses)

    if "spectra" in want:
        fig, ax = plt.subplots(2 if wl is not None and lam0 else 1, 1, figsize=(12, 8.5), squeeze=False)
        ax = ax[:, 0]
        exc = None
        if lam0 and wl is not None:
            if excitation == "labels" or (excitation == "auto" and d["laser_per_spectrum"]):
                exc = list(map(float, d["laser_per_spectrum"])) if d["laser_per_spectrum"] else [lam0]*N
                tag = "label"
            elif excitation == "measured" and dk is not None:
                exc = list(1e7 / (1e7 / lam0 + dk)); tag = "measured"
            else:
                exc = [lam0] * N; tag = "nominal"
        for i in range(N):
            ax[0].plot(wl if wl is not None else x, Y[i], c=cmap[i], lw=.9, label=labels[i])
            if exc is not None:
                ax[1].plot(nu_from_wl(wl, exc[i]), Y[i], c=cmap[i], lw=.9,
                           label=f"{labels[i]} (λex = {exc[i]:.2f} nm)")
        ax[0].set_xlabel("Wavelength (nm)" if wl is not None else xlab); ax[0].set_title("Spectra vs detector axis")
        if exc is not None:
            ax[1].set_xlabel(f"Raman shift (cm$^{{-1}}$), {tag} excitation per spectrum")
            ax[1].set_title("Spectra vs Raman shift")
        for a in ax: a.set_ylabel("Intensity (counts)"); a.legend(fontsize=8); a.grid(alpha=.3)
        fig.suptitle(f"{stem}", fontsize=12); fig.tight_layout()
        figs.append(("spectra", fig))

    if "pca" in want:
        fig, ax = plt.subplots(3, 1, figsize=(12, 11), gridspec_kw=dict(height_ratios=[1, 1, 1.2]))
        for i in range(N): ax[0].plot(xs, Yn[i][sidx], c=cmap[i], lw=.8, label=labels[i])
        ax[0].set_title("Input: area-normalised spectra (stationary fluorescence + shifting Raman bands)")
        ax[0].legend(fontsize=8); ax[0].set_ylabel("Norm. intensity")
        ax[1].plot(xs, mu[sidx], c="gray", lw=.8, label="mean (removed before PCA)"); ax[1].legend()
        ax[1].set_title("Mean spectrum"); ax[1].set_ylabel("Norm. intensity")
        ax[2].plot(xs, pc1[sidx], c="#f4a3a3", lw=.6, label="PC1 loading (raw)")
        ax[2].plot(xs, s, c="#d62728", lw=1.4, label=f"PC1 loading (Savitzky–Golay {sg} pt)")
        ax[2].axhline(0, c="k", lw=.5)
        for p in pk: ax[2].axvline(xi[p], c="k", ls=":", lw=.7)
        ax[2].set_title(f"Modulated Raman spectrum = PC1 ({100*ev[0]:.0f}% of variance), fluorescence-free")
        ax[2].set_ylabel("PC1 loading (a.u.)"); ax[2].legend()
        for a in ax: a.set_xlabel(xlab); a.grid(alpha=.3); a.set_xlim(max(xs[0], edge - 50), xs[-1])
        fig.tight_layout(); figs.append(("pca_modulated", fig))

    if "integrate" in want:
        if small and not force:
            say("Integration skipped: no usable excitation modulation, PC1 is not a derivative spectrum "
                "(use --force to override).")
        else:
            fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
            ax[0].plot(xi, s[im], c="#d62728", lw=1); ax[0].axhline(0, c="k", lw=.5)
            ax[0].set_title("PC1 (modulated Raman spectrum)"); ax[0].set_ylabel("a.u.")
            ax[1].plot(xi, I, c="#555", lw=1, label="cumulative integral")
            ax[1].plot(xi, b, "--", c="orange", lw=1, label="ALS baseline (integration drift)")
            ax[1].legend(); ax[1].set_title("Raw integral"); ax[1].set_ylabel("a.u.")
            ax[2].plot(xi, R, c="#1f77b4", lw=1.2); ax[2].axhline(0, c="k", lw=.5)
            for p in pk:
                ax[2].annotate(f"{xi[p]:.0f}", (xi[p], R[p]), xytext=(0, 5), textcoords="offset points",
                               ha="center", fontsize=9)
            ax[2].set_title("Reconstructed fluorescence-free Raman spectrum (integral − baseline)")
            ax[2].set_ylabel("Raman intensity (a.u.)"); ax[2].set_xlabel(xlab)
            for a in ax: a.grid(alpha=.3)
            fig.tight_layout(); figs.append(("integrated", fig))

    if "pcs" in want:
        K = min(N, 6)
        fig, ax = plt.subplots(K, 1, figsize=(12, 3 * K), sharex=True, squeeze=False); ax = ax[:, 0]
        pcol = ["#d62728", "#2ca02c", "#7f3fbf", "#1f77b4", "#ff7f0e", "#8c564b"]
        for k in range(K):
            v = (Vt[k] * S[k])[sidx]
            ax[k].plot(xs, v, c=pcol[k], lw=.5, alpha=.4)
            ax[k].plot(xs, savgol_filter(v, sg, 2) if sg > 2 else v, c=pcol[k], lw=1.2)
            ax[k].axhline(0, c="k", lw=.5); ax[k].grid(alpha=.3); ax[k].set_ylabel("loading × σ")
            null = " — numerically zero (rank = N−1)" if k >= N - 1 else ""
            ax[k].set_title(f"PC{k+1}: {100*ev[k]:.3g}% of variance, σ = {S[k]:.3g}; scores = "
                            + ", ".join(f"{t:.2g}" for t in T[:, k]) + null, fontsize=10)
        ax[-1].set_xlabel(xlab); ax[-1].set_xlim(max(xs[0], edge - 50), xs[-1])
        fig.tight_layout(); figs.append(("PCs", fig))

    # --- save --------------------------------------------------------------
    for name, fig in figs:
        p = os.path.join(outdir, f"{stem}_{name}.png"); fig.savefig(p, dpi=150); say(f"saved {p}")
    import csv as _csv
    with open(os.path.join(outdir, f"{stem}_loadings.csv"), "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["x"] + (["wavelength_nm"] if wl is not None else []) + ["mean_norm"]
                   + [f"PC{k+1}" for k in range(N)])
        for j in sidx:
            w.writerow([x[j]] + ([wl[j]] if wl is not None else []) + [mu[j]] + list(Vt[:, j] * S))
    with open(os.path.join(outdir, f"{stem}_reconstructed.csv"), "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["x", "PC1_smoothed", "integral", "baseline", "raman"])
        for row in zip(xi, s[im], I, b, R): w.writerow(row)
    with open(os.path.join(outdir, f"{stem}_scores.csv"), "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["label"] + [f"PC{k+1}" for k in range(N)] + (["measured_shift_cm-1"] if dk is not None else []))
        for i in range(N):
            w.writerow([labels[i]] + list(T[i]) + ([dk[i]] if dk is not None else []))
    open(os.path.join(outdir, f"{stem}_summary.txt"), "w").write("\n".join(log) + "\n")
    print(f"tables + summary written to {outdir}")
    if show: plt.show()
    return dict(ev=ev, scores=T, loadings=Vt, peaks=xi[pk], shift=dk)

def _pick_file():
    try:
        import tkinter as tk; from tkinter import filedialog
        r = tk.Tk(); r.withdraw()
        p = filedialog.askopenfilename(title="Choose spectra file",
                                       filetypes=[("Spectra", "*.csv *.json"), ("All", "*.*")])
        r.destroy(); return p
    except Exception:
        return input("Path to .csv or .json file: ").strip().strip('"')

def _pick_analysis(options):
    keys = list(options)
    print("Choose analysis:")
    for i, k in enumerate(keys, 1): print(f"  {i}. {k:10s} {options[k]}")
    c = input(f"Number(s) [default {len(keys)} = all]: ").strip()
    if not c: return ["all"]
    return [keys[int(t) - 1] for t in c.replace(",", " ").split()]

def main():
    ap = argparse.ArgumentParser(description="Modulated / shifted-excitation Raman: PCA + integration")
    ap.add_argument("file", nargs="?", help="ENLIGHTEN .csv, device .json, or generic csv")
    ap.add_argument("-a", "--analysis", nargs="+", choices=list(ANALYSES))
    ap.add_argument("-o", "--out", help="output folder (default: <file>_modulated next to the file)")
    ap.add_argument("--laser", type=float, help="nominal laser wavelength in nm (overrides file)")
    ap.add_argument("--int-range", type=float, nargs=2, metavar=("LO", "HI"),
                    help="Raman-shift range for integration (default: filter edge+200 to end)")
    ap.add_argument("--excitation", choices=["auto", "labels", "nominal", "measured"], default="auto",
                    help="excitation per spectrum for the Raman-shift plot")
    ap.add_argument("--field", default="Processed", help="ENLIGHTEN column to use (Processed/Raw/...)")
    ap.add_argument("--sg", type=int, default=9, help="Savitzky-Golay window (odd, 0 = off)")
    ap.add_argument("--als-lam", type=float, default=1e6); ap.add_argument("--als-p", type=float, default=0.01)
    ap.add_argument("--force", action="store_true", help="integrate even if the shift looks too small")
    ap.add_argument("--show", action="store_true", help="open the figures on screen")
    a = ap.parse_args()
    f = a.file or _pick_file()
    if not f: sys.exit("no file chosen")
    an = a.analysis or _pick_analysis(ANALYSES)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(f)),
                                os.path.splitext(os.path.basename(f))[0] + "_modulated")
    d = load_spectra(f, a.laser, a.field)
    run(d, an, out, a.int_range, a.excitation, a.sg, a.als_lam, a.als_p, a.force,
        a.show or (a.file is None))

if __name__ == "__main__":
    main()
