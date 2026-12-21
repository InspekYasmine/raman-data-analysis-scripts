#!/usr/bin/env python3
"""raman_stability.py - stability of repeated Raman acquisitions (intensity spread + wavelength shift).

Usage:  python raman_stability.py                      (file dialog + menu)
        python raman_stability.py data.json            (overview figure)
        python raman_stability.py data.json -a all --range 300 3300
Outputs PNG figures, per-acquisition/loadings CSV and a summary in <file>_stability/.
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
# Stability analysis of repeated acquisitions (intensity spread + wavelength shift)
# ======================================================================
import argparse, sys, os
import matplotlib
if __name__ == "__main__" and not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from datetime import datetime

ANALYSES = {"overview": "one combined figure (spectra, intensity, shift, PCA, scores)",
            "intensity": "total-count drift and per-region change",
            "shift": "fitted spectral shift per acquisition with error bars",
            "pca": "raw and area-normalised PCA: loadings, scores, variance vs noise floor",
            "all": "overview + every individual figure"}

def pca_svd(A):
    mu = A.mean(0)
    U, S, Vt = np.linalg.svd(A - mu, full_matrices=False)
    return mu, U * S, S, Vt

def filter_edge(x, mean):
    n = max(5, int(0.3 * len(x)))
    seg = mean[:n]; thr = 0.5 * mean.max()
    return x[np.argmax(seg >= thr)] if (seg >= thr).any() else x[0]

def remove_cosmic_rays(Y, z_thr=7.0, widths=(1, 3, 5, 9)):
    """Flag narrow positive outliers relative to the (intensity-scaled) median spectrum.
    Matched box filters of several widths catch both 1-pixel and few-pixel hits."""
    tot = Y.sum(1); med = np.median(Y, 0)
    ref = med[None, :] * (tot / np.median(tot))[:, None]
    r = Y - ref
    lp = savgol_filter(r, 51 if Y.shape[1] > 60 else (Y.shape[1] // 2) * 2 - 1, 2, axis=1)
    hp = r - lp
    mask = np.zeros_like(Y, bool); hits = []
    for w in widths:
        box = np.apply_along_axis(lambda v: np.convolve(v, np.ones(w) / w, "same"), 1, hp)
        mad = np.median(np.abs(box), 1, keepdims=True) * 1.4826 + 1e-12
        z = box / mad
        for i, j in np.argwhere(z > z_thr):
            a, b = max(j - w // 2 - 2, 0), min(j + w // 2 + 3, Y.shape[1])
            if not mask[i, a:b].any():
                hits.append((i, j, float(z[i, j]), float(hp[i, j])))
            mask[i, a:b] = True
    # a cosmic ray hits one spectrum only: drop candidates that recur (within 10 px) in >= 2 spectra
    if hits:
        H = np.array([(h[0], h[1]) for h in hits])
        good = []
        for h in hits:
            near = np.abs(H[:, 1] - h[1]) <= 10
            if len(set(H[near, 0])) == 1: good.append(h)
        rej = [h for h in hits if h not in good]
        for i, j, _, _ in rej:
            a, b = max(j - 8, 0), min(j + 9, Y.shape[1]); mask[i, a:b] = False
        hits = good
    Yc = np.where(mask, ref + lp, Y)
    # merge hits that belong to the same event
    ev = []
    for h in sorted(hits):
        if ev and ev[-1][0] == h[0] and abs(ev[-1][1] - h[1]) < 12:
            if h[2] > ev[-1][2]: ev[-1] = h
        else:
            ev.append(h)
    return Yc, mask, ev

def _parse_times(ts):
    out = []
    for t in ts or []:
        try: out.append(datetime.fromisoformat(str(t).replace("Z", "+00:00")))
        except Exception: return None
    return out or None

def run(d, analyses, outdir, xrange=None, z_thr=7.0, show=False):
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(d["source"]))[0]
    log = []
    def say(s=""):
        print(s); log.append(s)

    Y, dark_used = dark_subtract(d)
    keep = d["roi"] if d["roi"] is not None else np.ones(Y.shape[1], bool)
    Y = Y[:, keep]
    x = d["nu"][keep] if d["nu"] is not None else d["wl"][keep]
    is_nu = d["nu"] is not None
    lam0 = d["laser_nm"]
    xlab = ("Raman shift (cm$^{-1}$)" + (f", λex = {lam0:.1f} nm" if lam0 else "")) if is_nu else "Wavelength (nm)"
    unit = "cm$^{-1}$" if is_nu else "nm"; unit_t = "cm-1" if is_nu else "nm"
    order = np.argsort(x); x = x[order]; Y = Y[:, order]
    N, M = Y.shape; n = np.arange(1, N + 1)
    title = d["meta"].get("batch_name") or stem

    say(f"File: {d['source']}  [{d['fmt']}]  series: {title}")
    say(f"{N} acquisitions × {M} pixels" + ("; dark subtracted" if dark_used else "; NO dark frame found"))
    for k in ("integration_time", "laser_power_setpoint", "laser_temp_setpoint", "laser_tec_active"):
        if d["meta"].get(k) is not None: say(f"  {k}: {d['meta'][k]}")
    for n_ in d["notes"]: say("note: " + n_)
    if N < 3: sys.exit("Need at least 3 repeated acquisitions.")
    if M < 50: sys.exit(f"Only {M} points per spectrum - not a full spectrum export; "
                        "stability PCA / shift fitting needs full spectra.")
    times = _parse_times(d["times"])
    if times:
        dur = (times[-1] - times[0]).total_seconds()
        say(f"  series duration {dur:.0f} s ({dur/(N-1):.2f} s per acquisition)")
        dc = d["meta"].get("dark_created_at")
        if dc:
            try:
                dt = (datetime.fromisoformat(dc.replace("Z", "+00:00")) - times[0]).total_seconds()
                say(f"  dark frame recorded {dt:+.0f} s relative to first acquisition"
                    + ("  <- recorded AFTER the series; dark drift enters the intensity trend" if dt > dur else ""))
            except Exception: pass
    dup = [(i + 1, j + 1) for i in range(N) for j in range(i + 1, N) if np.array_equal(d["spectra"][i], d["spectra"][j])]
    if dup: say(f"WARNING: identical acquisitions (duplicated frames?): {dup}")

    # ---- analysis range ------------------------------------------------
    mean0 = Y.mean(0)
    if xrange is None:
        lo = filter_edge(x, mean0) + (20 if is_nu else 1)
        above = np.where(mean0 > 0.02 * mean0.max())[0]
        hi = x[above[-1]] if len(above) else x[-1]
        xrange = (lo, hi)
    m = (x >= xrange[0]) & (x <= xrange[1])
    say(f"Analysis range: {xrange[0]:.0f}–{xrange[1]:.0f} {unit_t}")

    # ---- cosmic rays ------------------------------------------------------
    if N >= 5:
        Yc, cmask, events = remove_cosmic_rays(Y, z_thr)
    else:
        Yc, cmask, events = Y.copy(), np.zeros_like(Y, bool), []
        say("Cosmic-ray removal skipped (needs >= 5 acquisitions for a robust median).")
    if events:
        say("Cosmic rays removed: " + ", ".join(
            f"#{i+1} at {x[j]:.0f} {unit_t} (+{amp:.0f} counts, z={z:.1f})" for i, j, z, amp in events))
    elif N >= 5:
        say("Cosmic rays: none detected")
    A = Yc[:, m]; xs = x[m]

    # ---- intensity spread -------------------------------------------------
    tot = A.sum(1); rel = (tot / tot[0] - 1) * 100
    jitter = np.std(np.diff(tot / tot.mean())) / np.sqrt(2) * 100
    slope = np.polyfit(n, tot / tot.mean() * 100, 1)[0]
    say(f"Intensity: first→last {rel[-1]:+.2f}%, min {rel.min():+.2f}%, max {rel.max():+.2f}%; "
        f"frame-to-frame jitter {jitter:.2f}%; linear trend {slope:+.3f}%/acquisition")
    edges = np.linspace(xs[0], xs[-1], 4)
    k5 = max(1, min(5, N // 3))
    chg = A[-k5:].mean(0) / A[:k5].mean(0) - 1
    reg = []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        kk = (xs >= a_) & (xs <= b_); reg.append((a_, b_, 100 * np.nanmean(chg[kk])))
    say(f"  change last {k5} vs first {k5} by region: "
        + "; ".join(f"{a_:.0f}–{b_:.0f}: {c:+.2f}%" for a_, b_, c in reg))

    # ---- PCA --------------------------------------------------------------
    mu_r, Tr, Sr, Vr = pca_svd(A); evr = Sr**2 / np.sum(Sr**2)
    cr = np.corrcoef(Tr[:, 0], tot)[0, 1]
    say(f"Raw PCA: PC1 {100*evr[0]:.1f}% (corr with total counts {cr:+.4f}), PC2 {100*evr[1]:.1f}%")
    An = A / A.sum(1, keepdims=True) * A.shape[1]
    mu, T, S, Vt = pca_svd(An); ev = S**2 / np.sum(S**2)
    if np.corrcoef(T[:, 0], n)[0, 1] < 0: T[:, 0] *= -1; Vt[0] *= -1
    floor = np.median(ev[min(3, N - 2):N - 1]) if N > 5 else np.nan
    sig = [k for k in range(N - 1) if np.isfinite(floor) and ev[k] > 1.5 * floor]
    dmu = np.gradient(savgol_filter(mu, min(15, (len(mu) // 2) * 2 - 1), 2), xs)
    say(f"Normalised PCA: " + ", ".join(f"PC{k+1} {100*ev[k]:.1f}%" for k in range(min(6, N - 1)))
        + (f"; noise floor ≈ {100*floor:.1f}%" if np.isfinite(floor) else ""))
    for k in range(min(3, N - 1)):
        rt = np.corrcoef(T[:, k], n)[0, 1]
        rd = np.corrcoef(savgol_filter(Vt[k], min(21, (len(xs)//2)*2-1), 2), dmu)[0, 1]
        tag = "above noise" if k in sig else "noise level"
        say(f"  PC{k+1}: {tag}; score-vs-time r = {rt:+.2f}; loading-vs-shift-shape r = {rd:+.2f}")

    # ---- shift fit --------------------------------------------------------
    R = An - mu
    G = np.vstack([dmu] + ([Vt[0]] if 0 in sig else [])).T   # joint fit with slow shape drift
    coef = np.linalg.lstsq(G, R.T, rcond=None)[0]
    shift = -coef[0]; res = R.T - G @ coef
    se = np.sqrt((res**2).sum(0) / (len(xs) - G.shape[1]) * np.linalg.inv(G.T @ G)[0, 0])
    rs = np.corrcoef(shift, n)[0, 1]
    px = np.median(np.abs(np.diff(xs)))
    chi = np.mean((shift / se) ** 2)
    say(f"Shift: σ = {shift.std(ddof=1):.3f} {unit_t} (typ. uncertainty {se.mean():.3f}), "
        f"range {shift.min():+.3f} … {shift.max():+.3f}, trend r = {rs:+.2f}, "
        f"= {shift.std(ddof=1)/px:.3f} pixel; reduced χ² vs zero shift = {chi:.2f}")
    if is_nu and lam0:
        lam_s = 1e7 / (1e7 / lam0 - np.median(xs))
        say(f"  ≈ {shift.std(ddof=1)*lam_s**2*1e-7*1e3:.2f} pm at the detector / "
            f"{shift.std(ddof=1)*lam0**2*1e-7*1e3:.2f} pm in laser wavelength (1σ)")
    if np.abs(shift).max() > 0.5 * px:
        say("  WARNING: shifts exceed 0.5 pixel - the first-order (derivative) fit underestimates them. "
            "This looks like deliberate excitation tuning: use modulated_raman.py (band tracking) instead.")
    verdict = ("no significant shift" if chi < 2 and abs(rs) < 0.5 else "shift detected")
    say(f"  verdict: {verdict}. Caveat: the fit uses the slope of the whole mean spectrum; "
        "a stationary background dilutes a Raman-only shift, so a shift of the Raman bands alone may be "
        "larger than this value.")

    # ---- figures ------------------------------------------------------------
    want = set(ANALYSES) - {"all"} if "all" in analyses else set(analyses)
    cm = plt.cm.viridis(np.linspace(0, 1, N))
    sw = min(21, (len(xs) // 2) * 2 - 1)

    def p_spectra(ax):
        for y, c in zip(Yc, cm): ax.plot(x, y, c=c, lw=.5)
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(1, N))
        ax.figure.colorbar(sm, ax=ax, label="acquisition #", pad=.01)
        meta = d["meta"]; bits = [f"{N} ×"]
        if meta.get("integration_time"): bits.append(f"{meta['integration_time']} s")
        if lam0: bits.append(f"{lam0:g} nm")
        if meta.get("laser_temp_setpoint") is not None: bits.append(f"TEC {meta['laser_temp_setpoint']} °C")
        ax.set_title(f"{title} — " + ", ".join(bits) + (", dark-subtracted" if dark_used else ""))
        ax.set_xlabel(xlab); ax.set_ylabel("counts")
    def p_int(ax):
        ax.plot(n, rel, "ko-", ms=4)
        ax.set_title(f"Intensity spread: total counts ({xrange[0]:.0f}–{xrange[1]:.0f} {unit})")
        ax.set_xlabel("acquisition #"); ax.set_ylabel("change vs #1 (%)")
    def p_shift(ax):
        ax.errorbar(n, shift, yerr=se, fmt="o", ms=4, capsize=2); ax.axhline(0, c="k", lw=.5)
        ax.set_title(f"Fitted spectral shift: σ = {shift.std(ddof=1):.2f} {unit} "
                     f"(≈ 1/{max(1, round(px / max(shift.std(ddof=1), 1e-9)))} pixel)")
        ax.set_xlabel("acquisition #"); ax.set_ylabel(f"shift ({unit})")
    def p_load(ax):
        v1 = Vt[0] * S[0]; v2 = Vt[1] * S[1] if N > 2 else 0 * v1
        off = -1.2 * max(np.abs(savgol_filter(v1, sw, 2)).max(), np.abs(savgol_filter(v2, sw, 2)).max())
        ax.plot(xs, v1, c="#d62728", lw=.3, alpha=.4)
        ax.plot(xs, savgol_filter(v1, sw, 2), c="#d62728", lw=1.3, label=f"PC1 ({100*ev[0]:.1f}%)")
        ax.plot(xs, savgol_filter(v2, sw, 2) + off, c="#2ca02c", lw=1, label=f"PC2 ({100*ev[1]:.1f}%, offset)")
        ax.axhline(0, c="k", lw=.4); ax.axhline(off, c="k", lw=.4)
        a2 = ax.twinx(); a2.plot(xs, dmu, c="gray", lw=.6, alpha=.7)
        a2.set_ylabel("d(mean)/dx — shape of a shift", color="gray")
        ax.legend(loc="upper right"); ax.set_xlabel(xlab); ax.set_ylabel("loading × σ")
        ax.set_title("PCA of area-normalised spectra" + (" (cosmic rays removed)" if events else ""))
    def p_scores(ax):
        ax.plot(n, T[:, 0], "o-", c="#d62728", label="PC1 score")
        if N > 2: ax.plot(n, T[:, 1], "s-", c="#2ca02c", label="PC2 score")
        ax.axhline(0, c="k", lw=.4); ax.legend(); ax.set_xlabel("acquisition #"); ax.set_ylabel("score")

    figs = []
    if "overview" in want:
        fig = plt.figure(figsize=(13, 13)); gs = fig.add_gridspec(4, 2, height_ratios=[1.1, .8, 1, .8])
        axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
               fig.add_subplot(gs[2, :]), fig.add_subplot(gs[3, :])]
        for f_, a_ in zip([p_spectra, p_int, p_shift, p_load, p_scores], axs): f_(a_)
        for a_ in fig.axes: a_.grid(alpha=.3)
        fig.tight_layout(); figs.append(("stability_overview", fig))
    if "intensity" in want:
        fig, ax = plt.subplots(2, 1, figsize=(11, 7))
        p_int(ax[0])
        for i in range(N): ax[1].plot(xs, (A[i] / A[0] - 1) * 100, c=cm[i], lw=.3)
        ax[1].plot(xs, savgol_filter(chg * 100, sw, 2), c="k", lw=1.2, label=f"last {k5} vs first {k5} (smoothed)")
        ax[1].set_ylim(np.percentile((A / A[0] - 1) * 100, [1, 99])); ax[1].legend()
        ax[1].set_xlabel(xlab); ax[1].set_ylabel("change vs #1 (%)"); ax[1].set_title("Where the intensity changes")
        for a_ in ax: a_.grid(alpha=.3)
        fig.tight_layout(); figs.append(("intensity", fig))
    if "shift" in want:
        fig, ax = plt.subplots(figsize=(11, 4.5)); p_shift(ax); ax.grid(alpha=.3)
        fig.tight_layout(); figs.append(("shift", fig))
    if "pca" in want:
        fig, ax = plt.subplots(4, 1, figsize=(12, 13), gridspec_kw=dict(height_ratios=[1, 1, .8, .8]))
        ax[0].plot(xs, savgol_filter(Vr[0] * Sr[0], sw, 2), c="k", lw=1)
        ax[0].set_title(f"Raw PCA — PC1 {100*evr[0]:.1f}% (intensity fluctuation; corr with total counts {cr:+.3f})")
        ax[0].set_xlabel(xlab); ax[0].set_ylabel("loading × σ")
        p_load(ax[1]); p_scores(ax[2])
        K = min(N - 1, 15)
        ax[3].bar(np.arange(1, K + 1), 100 * ev[:K], color=["#d62728" if k in sig else "gray" for k in range(K)])
        if np.isfinite(floor): ax[3].axhline(100 * floor, c="k", ls="--", lw=.8, label="noise floor")
        ax[3].set_xlabel("component"); ax[3].set_ylabel("% variance (normalised PCA)"); ax[3].legend()
        ax[3].set_title("Variance per component (red = above 1.5× noise floor)")
        for a_ in fig.axes: a_.grid(alpha=.3)
        fig.tight_layout(); figs.append(("pca", fig))

    for name, fig in figs:
        p = os.path.join(outdir, f"{stem}_{name}.png"); fig.savefig(p, dpi=140); say(f"saved {p}")
    import csv as _csv
    with open(os.path.join(outdir, f"{stem}_per_acquisition.csv"), "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["acquisition", "label", "time", "total_counts", "change_vs_first_pct",
                    f"shift_{unit_t}", f"shift_se_{unit_t}", "PC1_norm", "PC2_norm", "PC1_raw", "cosmic_ray_pixels"])
        for i in range(N):
            w.writerow([i + 1, d["labels"][i], d["times"][i] if d["times"] else "", tot[i], rel[i],
                        shift[i], se[i], T[i, 0], T[i, 1] if N > 2 else "", Tr[i, 0], int(cmask[i].sum())])
    with open(os.path.join(outdir, f"{stem}_loadings.csv"), "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["x", "mean_norm", "PC1_norm", "PC2_norm", "PC1_raw", "shift_shape"])
        for j in range(len(xs)):
            w.writerow([xs[j], mu[j], Vt[0, j] * S[0], Vt[1, j] * S[1] if N > 2 else "", Vr[0, j] * Sr[0], dmu[j]])
    open(os.path.join(outdir, f"{stem}_summary.txt"), "w").write("\n".join(log) + "\n")
    print(f"tables + summary written to {outdir}")
    if show: plt.show()
    return dict(shift=shift, se=se, rel=rel, ev=ev, events=events)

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
    c = input("Number(s) [default 1 = overview]: ").strip()
    if not c: return ["overview"]
    return [keys[int(t) - 1] for t in c.replace(",", " ").split()]

def main():
    ap = argparse.ArgumentParser(description="Stability of repeated Raman acquisitions: intensity spread + shift")
    ap.add_argument("file", nargs="?", help="device .json, ENLIGHTEN .csv, or row-per-acquisition csv")
    ap.add_argument("-a", "--analysis", nargs="+", choices=list(ANALYSES))
    ap.add_argument("-o", "--out", help="output folder (default: <file>_stability next to the file)")
    ap.add_argument("--laser", type=float, help="laser wavelength in nm (overrides file)")
    ap.add_argument("--range", type=float, nargs=2, metavar=("LO", "HI"), dest="xrange",
                    help="axis range used for the analysis (default: filter edge to 2%% signal level)")
    ap.add_argument("--cosmic-z", type=float, default=7.0, help="cosmic-ray threshold (robust z)")
    ap.add_argument("--field", default="Processed", help="ENLIGHTEN column to use")
    ap.add_argument("--show", action="store_true", help="open the figures on screen")
    a = ap.parse_args()
    f = a.file or _pick_file()
    if not f: sys.exit("no file chosen")
    an = a.analysis or _pick_analysis(ANALYSES)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(f)),
                                os.path.splitext(os.path.basename(f))[0] + "_stability")
    d = load_spectra(f, a.laser, a.field)
    run(d, an, out, a.xrange, a.cosmic_z, a.show or (a.file is None))

if __name__ == "__main__":
    main()
