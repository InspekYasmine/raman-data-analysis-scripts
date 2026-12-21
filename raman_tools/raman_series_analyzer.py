#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raman Series Analyzer
=====================

Stability / baseline analysis of repeated Raman acquisitions taken with fixed settings.

Input  : one or more CSV files (one spectrum per row, numeric wavenumber column headers,
         optional 'measurement_type' column with a 'dark' row, optional 'Date' column),
         or ZIP files containing such CSVs. Several files = several series, compared together.
Output : a results table (side panel) + graphs opened as pop-up windows (zoom / pan / save),
         and an export of all tables and figures to a folder.

Methodology (per series)
  1. Dark subtraction (mean of the 'dark' rows, if any).
  2. Cosmic-ray removal: each pixel is compared with a running median over neighbouring
     acquisitions; points above z x robust noise are replaced (pixels that "fire" in many
     acquisitions are treated as real and kept).
  3. Signal vs time: total counts in the analysis range and in three equal sub-regions,
     as % change vs the first minute.
  4. Baseline: asymmetric least squares (ALS) baseline per spectrum; tracks baseline area,
     baseline-corrected Raman band area, the low-wavenumber band, baseline slope
     (region B / region A) and the residual offset in the filter-blocked region.
  5. Spectral shift: each spectrum fitted as a*mean + c*d(mean)/dx + k -> shift = -c/a,
     with standard error, reduced chi-square vs zero shift, size in pixels and pm.
  6. PCA of area-normalised spectra (shape changes independent of overall intensity).

Usage
  GUI      : python raman_series_analyzer.py [files...]
  Headless : python raman_series_analyzer.py data.zip other.csv --out results_folder
             [--set als_lambda=1e7 --set cosmic_z=8 ...]

Requires : Python 3.9+, numpy, scipy, pandas, matplotlib, tkinter (GUI only).
"""
from __future__ import annotations

import argparse
import io
import os
import queue
import re
import sys
import threading
import traceback
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.linalg import solveh_banded
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

import matplotlib
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import matplotlib.dates as mdates

APP_TITLE = "Raman Series Analyzer"
VERSION = "1.0"

# --------------------------------------------------------------------------------------
# Parameters (shown in the side panel)
# --------------------------------------------------------------------------------------
# key, label, group, default, type, help
PARAMS = [
    ("an_lo", "Analysis range from (cm⁻¹)", "Spectral ranges", 327.0, float,
     "Lower edge of the range used for total signal, shift fit and PCA (just above the filter edge)."),
    ("an_hi", "Analysis range to (cm⁻¹)", "Spectral ranges", 3224.0, float,
     "Upper edge of the analysis range (where the signal is still well above noise)."),
    ("bl_lo", "Baseline metrics from (cm⁻¹)", "Spectral ranges", 550.0, float,
     "Baseline / Raman-band areas are computed from here (ALS cannot follow the steep filter edge)."),
    ("bl_hi", "Baseline metrics to (cm⁻¹)", "Spectral ranges", 3224.0, float, ""),
    ("low_lo", "Low-ν band from (cm⁻¹)", "Spectral ranges", 327.0, float,
     "Strong low-wavenumber band next to the filter edge, tracked separately (total counts)."),
    ("low_hi", "Low-ν band to (cm⁻¹)", "Spectral ranges", 550.0, float, ""),
    ("blk_hi", "Blocked region below (cm⁻¹)", "Spectral ranges", 280.0, float,
     "Region blocked by the filter: residual offset here = stray light or dark mismatch."),
    ("sa_lo", "Slope region A from (cm⁻¹)", "Spectral ranges", 600.0, float,
     "Baseline slope = baseline area in region B / region A."),
    ("sa_hi", "Slope region A to (cm⁻¹)", "Spectral ranges", 1200.0, float, ""),
    ("sb_lo", "Slope region B from (cm⁻¹)", "Spectral ranges", 1300.0, float, ""),
    ("sb_hi", "Slope region B to (cm⁻¹)", "Spectral ranges", 2200.0, float, ""),
    ("als_lambda", "ALS smoothness λ", "Baseline (ALS)", 1e6, float,
     "Higher = stiffer baseline. 1e5-1e7 typical for 2048-pixel spectra."),
    ("als_p", "ALS asymmetry p", "Baseline (ALS)", 0.005, float,
     "Weight of points above the baseline (0.001-0.05). Lower = baseline sits lower under peaks."),
    ("als_iter", "ALS iterations", "Baseline (ALS)", 10, int, ""),
    ("als_presmooth", "Pre-smoothing window (pixels)", "Baseline (ALS)", 11, int,
     "Savitzky-Golay window applied before the baseline fit (odd number, 0 = none)."),
    ("cr_z", "Cosmic-ray threshold (z)", "Cosmic rays", 7.0, float,
     "Point flagged if it exceeds the running median by z x robust noise."),
    ("cr_win", "Running-median window (acq.)", "Cosmic rays", 5, int, ""),
    ("cr_recur", "Keep pixels flagged in more than (%)", "Cosmic rays", 2.0, float,
     "A pixel flagged in more than this % of acquisitions is treated as a real feature."),
    ("smooth_s", "Rolling mean window (s)", "Time", 60.0, float, "Smoothing of the time traces."),
    ("ref_s", "Reference window (s)", "Time", 60.0, float,
     "Changes are given vs the mean of the first (and last) window of this length."),
    ("tz", "Time zone for clock times", "Time", "Europe/Paris", str, ""),
    ("laser_nm", "Laser wavelength (nm, 0 = from file)", "Other", 0.0, float,
     "Used to convert shifts to pm. 0 = read from the file (785 if absent)."),
]
DEFAULTS = {k: d for k, _, _, d, _, _ in PARAMS}

SERIES_COLORS = ["#08306b", "#e08a00", "#2e8b57", "#b2182b", "#7a4fb5", "#6b6b6b"]
REGION_COLORS = ["#2a6fdb", "#e08a00", "#2e8b57"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#c6dbef", "#08306b"])
DIV_CMAP = LinearSegmentedColormap.from_list("div", ["#2166ac", "#e6e6e6", "#b2182b"])
TXT = "#333333"


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_inputs(paths):
    """Return a list of series (SimpleNamespace) from CSV and/or ZIP paths."""
    out = []
    for p in paths:
        if p.lower().endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                members = [n for n in sorted(z.namelist())
                           if n.lower().endswith((".csv", ".txt"))
                           and not n.startswith("__MACOSX")
                           and not os.path.basename(n).startswith("._")]
                if not members:
                    raise ValueError(f"{os.path.basename(p)}: no CSV file inside the ZIP")
                for n in members:
                    label = os.path.basename(p) + (f" / {os.path.basename(n)}" if len(members) > 1 else "")
                    out.append(parse_csv(z.read(n), label))
        else:
            with open(p, "rb") as f:
                out.append(parse_csv(f.read(), os.path.basename(p)))
    # chronological order when absolute times are known
    if all(s.t0 is not None for s in out):
        out.sort(key=lambda s: s.t0)
    _dedupe_names(out)
    return out


def _dedupe_names(series):
    seen = {}
    for s in series:
        base = s.name
        if base in seen:
            seen[base] += 1
            s.name = f"{base} ({seen[base]})"
        else:
            seen[base] = 1


def parse_csv(raw: bytes, name: str):
    text = raw.decode("utf-8-sig", errors="replace")
    first = text.split("\n", 1)[0]
    sep = max([";", ",", "\t"], key=first.count)
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [str(c).strip() for c in df.columns]

    num_cols, xs = [], []
    for c in df.columns:
        try:
            v = float(c)
        except ValueError:
            continue
        num_cols.append(c)
        xs.append(v)
    if len(num_cols) < 50:
        raise ValueError(
            f"{name}: expected one spectrum per row with numeric wavenumber column headers "
            f"(found {len(num_cols)} numeric columns). Export the series as one row per acquisition.")
    x = np.array(xs)
    order = np.argsort(x)
    x = x[order]

    if "measurement_type" in df.columns:
        mtype = df["measurement_type"].astype(str).str.lower()
    else:
        mtype = pd.Series(["raw"] * len(df), index=df.index)
    is_dark = mtype.str.contains("dark").to_numpy()
    data = df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)[:, order]
    good = ~np.all(np.isnan(data), axis=1)
    is_dark = is_dark & good
    is_raw = (~is_dark) & good
    if is_raw.sum() < 2:
        raise ValueError(f"{name}: fewer than 2 spectra found")

    raw_idx = np.where(is_raw)[0]
    dark_idx = np.where(is_dark)[0]
    dark = np.nanmean(data[dark_idx], axis=0) if len(dark_idx) else None
    if len(dark_idx) == 0:
        dark_pos = "none"
    elif dark_idx.max() < raw_idx.min():
        dark_pos = "before series"
    elif dark_idx.min() > raw_idx.max():
        dark_pos = "after series"
    else:
        dark_pos = "during series"

    Y = np.nan_to_num(data[raw_idx])
    raw = df.iloc[raw_idx]

    times = None
    if "Date" in df.columns:
        t = pd.to_datetime(raw["Date"], utc=True, errors="coerce")
        if t.notna().all():
            times = pd.DatetimeIndex(t)
            o = np.argsort(times.values)
            times, Y, raw = times[o], Y[o], raw.iloc[o]
    if times is not None:
        tmin = (times - times[0]).total_seconds().to_numpy() / 60.0
    else:
        dt = 1.0
        if "detector_integration_time" in raw.columns:
            v = pd.to_numeric(raw["detector_integration_time"], errors="coerce").dropna()
            if len(v):
                dt = float(v.iloc[0])
        tmin = np.arange(len(Y)) * dt / 60.0

    def meta(col):
        if col in raw.columns:
            v = pd.to_numeric(raw[col], errors="coerce").dropna()
            if len(v):
                return float(v.iloc[0])
        return None

    settings = {
        "laser_nm": meta("laser_excitation_wavelength_nm"),
        "power": meta("laser_target_power"),
        "integration": meta("detector_integration_time"),
        "tec": meta("laser_tec_target_temperature"),
    }
    label = None
    if "Series" in raw.columns:
        u = raw["Series"].dropna().unique()
        if len(u) == 1:
            label = str(u[0])

    stem = re.sub(r"^[0-9a-f]{8}-", "", os.path.splitext(name)[0])  # drop upload hash prefixes
    t0 = times[0] if times is not None else None
    return SimpleNamespace(name=stem, source=name, label=label, x=x, Y=Y, dark=dark,
                           dark_pos=dark_pos, n_dark=len(dark_idx), times=times, tmin=tmin,
                           t0=t0, settings=settings)


# --------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------
def remove_cosmics(S, x, P):
    """Replace cosmic-ray spikes using a running median over acquisitions."""
    n = len(S)
    events = []
    if n < 5:
        return S, events, np.zeros(n, int)
    win = max(3, int(P["cr_win"]) | 1)
    med = median_filter(S, size=(win, 1), mode="nearest")
    resid = S - med
    d = np.diff(S, axis=0)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0) / np.sqrt(2)
    sigma = np.maximum(sigma, 1e-9)
    flag = resid > P["cr_z"] * sigma
    recurring = flag.mean(axis=0) * 100 > P["cr_recur"]
    flag[:, recurring] = False
    # widen each hit by one pixel on both sides (spike wings)
    wide = flag.copy()
    wide[:, 1:] |= flag[:, :-1]
    wide[:, :-1] |= flag[:, 1:]
    wide[:, recurring] = False
    S = S.copy()
    S[wide] = med[wide]
    per_acq = flag.sum(axis=1)
    for i in np.where(per_acq > 0)[0]:
        cols = np.where(flag[i])[0]
        groups = np.split(cols, np.where(np.diff(cols) > 2)[0] + 1)
        for g in groups:
            j = g[np.argmax(resid[i, g])]
            events.append((i, x[j], resid[i, j], resid[i, j] / sigma[j]))
    return S, events, per_acq


def _dtd_banded(L, lam):
    d0 = np.full(L, 6.0); d0[[0, -1]] = 1; d0[[1, -2]] = 5
    d1 = np.full(L, -4.0); d1[[0, -2]] = -2; d1[-1] = 0
    d2 = np.ones(L); d2[-2:] = 0
    return lam * np.vstack([d0, d1, d2])


def als_baselines(S, P, progress=None):
    """Asymmetric least squares baseline (Eilers & Boelens) for every spectrum."""
    n, L = S.shape
    base = _dtd_banded(L, float(P["als_lambda"]))
    p = float(P["als_p"])
    win = int(P["als_presmooth"])
    Ys = savgol_filter(S, win | 1, 2, axis=1) if win >= 5 else S
    B = np.empty_like(S)
    for i in range(n):
        y = Ys[i]
        w = np.ones(L)
        for _ in range(int(P["als_iter"])):
            ab = base.copy()
            ab[0] += w
            z = solveh_banded(ab, w * y, lower=True, check_finite=False)
            w = np.where(y > z, p, 1 - p)
        B[i] = z
        if progress and i % 50 == 0:
            progress(i / n)
    return B


def analyse(s, P, progress=lambda f, m: None):
    x = s.x
    S = s.Y - (s.dark if s.dark is not None else 0.0)
    n = len(S)
    tmin = s.tmin
    dt_s = float(np.median(np.diff(tmin)) * 60) if n > 1 else 1.0
    nref = int(np.clip(round(P["ref_s"] / max(dt_s, 1e-6)), 1, max(1, n // 4)))
    nroll = int(max(1, round(P["smooth_s"] / max(dt_s, 1e-6))))

    progress(0.02, "removing cosmic rays")
    S, events, cr_per_acq = remove_cosmics(S, x, P)

    def rng(lo, hi):
        m = (x >= lo) & (x <= hi)
        if m.sum() < 3:
            raise ValueError(f"Range {lo:g}–{hi:g} cm⁻¹ contains fewer than 3 points")
        return m

    an = rng(P["an_lo"], P["an_hi"])
    bl = rng(P["bl_lo"], P["bl_hi"])
    low = rng(P["low_lo"], P["low_hi"])
    blk = x < P["blk_hi"]
    sa = rng(P["sa_lo"], P["sa_hi"])
    sb = rng(P["sb_lo"], P["sb_hi"])
    edges = np.linspace(P["an_lo"], P["an_hi"], 4)
    regions = [(edges[k], edges[k + 1]) for k in range(3)]

    progress(0.08, "fitting baselines")
    B = als_baselines(S, P, progress=lambda f: progress(0.08 + 0.72 * f, "fitting baselines"))
    R = S - B

    progress(0.82, "metrics, shift fit, PCA")
    M = pd.DataFrame({"acquisition": np.arange(1, n + 1), "time_min": tmin})
    if s.times is not None:
        M["time_utc"] = s.times.astype(str)
    M["total_counts"] = S[:, an].sum(1)
    for k, (lo, hi) in enumerate(regions):
        M[f"region{k+1}_{lo:.0f}_{hi:.0f}"] = S[:, (x >= lo) & (x < hi if k < 2 else x <= hi)].sum(1)
    M["baseline_area"] = B[:, bl].sum(1)
    M["raman_band_area"] = R[:, bl].sum(1)
    M["low_band_total"] = S[:, low].sum(1)
    M["baseline_slope_B_over_A"] = B[:, sb].sum(1) / np.maximum(B[:, sa].sum(1), 1e-9)
    M["blocked_offset_per_pixel"] = S[:, blk].mean(1) if blk.sum() else np.nan

    # spectral shift
    xa = x[an]
    Sa = S[:, an]
    mean_s = savgol_filter(Sa.mean(0), 7, 2) if len(xa) > 9 else Sa.mean(0)
    dm = np.gradient(mean_s, xa)
    X = np.column_stack([mean_s, dm, np.ones_like(mean_s)])
    XtXi = np.linalg.inv(X.T @ X)
    coef = XtXi @ X.T @ Sa.T
    res = Sa.T - X @ coef
    s2 = (res ** 2).sum(0) / max(len(xa) - 3, 1)
    a, c = coef[0], coef[1]
    shift = -c / a
    shift_se = np.sqrt(s2 * XtXi[1, 1]) / np.abs(a)
    M["shift_cm-1"] = shift
    M["shift_se_cm-1"] = shift_se
    M["cosmic_ray_pixels"] = cr_per_acq

    # PCA of area-normalised spectra
    Sn = Sa / Sa.sum(1, keepdims=True)
    C = Sn - Sn.mean(0)
    U, sv, Vt = np.linalg.svd(C, full_matrices=False)
    ev = sv ** 2 / (sv ** 2).sum() * 100
    k = min(3, len(sv))
    load = Vt[:k] * sv[:k, None] / np.sqrt(n)
    scores = U[:, :k] * np.sqrt(n)
    for j in range(k):
        if np.abs(load[j].max()) < np.abs(load[j].min()):
            load[j] *= -1
            scores[:, j] *= -1
        M[f"PC{j+1}_score"] = scores[:, j]

    laser = P["laser_nm"] or s.settings.get("laser_nm") or 785.0
    pix = float(np.median(np.abs(np.diff(xa))))
    out = SimpleNamespace(series=s, P=dict(P), x=x, S=S, B=B, R=R, M=M, events=events,
                          tmin=tmin, dt_s=dt_s, nref=nref, nroll=nroll, regions=regions,
                          masks=dict(an=an, bl=bl, low=low, blk=blk, sa=sa, sb=sb),
                          shift=shift, shift_se=shift_se, dm=dm, xa=xa, pca_ev=ev, pca_load=load,
                          pca_scores=scores, laser_nm=laser, pix=pix)
    out.summary = summarise(out)
    progress(1.0, "done")
    return out


def _roll(v, n):
    return pd.Series(np.asarray(v, float)).rolling(n, center=True, min_periods=1).mean().to_numpy()


def _corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def summarise(r):
    """Ordered list of (section, metric, value_str, numeric_value)."""
    s, M, n, nr = r.series, r.M, len(r.M), r.nref
    rows = []

    def add(sec, name, val, fmt="{:.2f}"):
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            rows.append((sec, name, "–", np.nan))
        elif isinstance(val, str):
            rows.append((sec, name, val, np.nan))
        else:
            rows.append((sec, name, fmt.format(val), float(val)))

    def pct(v):
        v = np.asarray(v, float)
        return (v / v[:nr].mean() - 1) * 100

    def end_pct(v):
        v = np.asarray(v, float)
        return (v[-nr:].mean() / v[:nr].mean() - 1) * 100

    def jitter(v):
        v = np.asarray(v, float)
        return np.std(np.diff(v)) / np.sqrt(2) / v.mean() * 100

    tz = r.P["tz"]
    sec = "Series"
    if s.times is not None:
        try:
            t0, t1 = s.times[0].tz_convert(tz), s.times[-1].tz_convert(tz)
            add(sec, "Start (local)", t0.strftime("%Y-%m-%d %H:%M:%S"))
            add(sec, "End (local)", t1.strftime("%H:%M:%S"))
        except Exception:
            add(sec, "Start (UTC)", str(s.times[0]))
    add(sec, "Acquisitions", n, "{:.0f}")
    add(sec, "Duration (min)", r.tmin[-1], "{:.1f}")
    add(sec, "Time per acquisition (s)", r.dt_s, "{:.2f}")
    st = s.settings
    add(sec, "Laser (nm)", st.get("laser_nm"), "{:g}")
    add(sec, "Laser power (setpoint)", st.get("power"), "{:g}")
    add(sec, "Integration time", st.get("integration"), "{:g}")
    add(sec, "TEC setpoint (°C)", st.get("tec"), "{:g}")
    add(sec, "Dark frame", f"{s.n_dark} row(s), {s.dark_pos}" if s.n_dark else "none (not subtracted)")

    tot = M["total_counts"].to_numpy()
    rt = _roll(pct(tot), r.nroll)
    sec = "Total signal (analysis range)"
    add(sec, "Frame-to-frame jitter (%)", jitter(tot), "{:.3f}")
    add(sec, "End vs first minute (%)", end_pct(tot), "{:+.2f}")
    add(sec, "Min (rolling) vs first minute (%)", rt.min(), "{:+.2f}")
    add(sec, "Max (rolling) vs first minute (%)", rt.max(), "{:+.2f}")
    t_min_at = r.tmin[int(np.argmin(rt))]
    add(sec, "Time of minimum (min)", t_min_at, "{:.1f}")
    half = r.tmin >= r.tmin[-1] / 2
    if half.sum() > 5:
        slope = np.polyfit(r.tmin[half], pct(tot)[half], 1)[0] * 10
        add(sec, "Trend over 2nd half (%/10 min)", slope, "{:+.2f}")
    for k, (lo, hi) in enumerate(r.regions):
        col = M.columns[4 + k] if "time_utc" in M.columns else M.columns[3 + k]
        add(sec, f"Region {lo:.0f}–{hi:.0f}: end vs first min (%)", end_pct(M[col]), "{:+.2f}")

    sec = "Baseline"
    bl, rb = M["baseline_area"].to_numpy(), M["raman_band_area"].to_numpy()
    add(sec, "Baseline share of signal (%)", bl.mean() / (bl.mean() + rb.mean()) * 100, "{:.1f}")
    add(sec, "Baseline area: end vs first min (%)", end_pct(bl), "{:+.2f}")
    add(sec, "Baseline area: jitter (%)", jitter(bl), "{:.3f}")
    rb_ = _roll(pct(bl), r.nroll)
    add(sec, "Baseline area: range (rolling, %)", f"{rb_.min():+.2f} … {rb_.max():+.2f}")
    add(sec, "Baseline slope B/A: end vs first min (%)", end_pct(M["baseline_slope_B_over_A"]), "{:+.2f}")
    bsd = (r.B[:, r.masks["bl"]].std(0) / np.maximum(r.B[:, r.masks["bl"]].mean(0), 1) * 100)
    add(sec, "Baseline SD over time, median (%)", float(np.median(bsd)), "{:.2f}")
    add(sec, "Raman band area: end vs first min (%)", end_pct(rb), "{:+.2f}")
    add(sec, "Raman band area: jitter (%)", jitter(rb), "{:.2f}")
    add(sec, "Corr. baseline vs Raman bands (rolling)",
        _corr(_roll(bl, r.nroll), _roll(rb, r.nroll)), "{:+.2f}")
    low = M["low_band_total"].to_numpy()
    add(sec, "Low-ν band: end vs first min (%)", end_pct(low), "{:+.2f}")
    rl = _roll(pct(low), r.nroll)
    add(sec, "Low-ν band: range (rolling, %)", f"{rl.min():+.2f} … {rl.max():+.2f}")
    off = M["blocked_offset_per_pixel"].to_numpy()
    if np.isfinite(off).all():
        add(sec, "Blocked-region offset, start (counts/px)", off[:nr].mean(), "{:.1f}")
        add(sec, "Blocked-region offset, end (counts/px)", off[-nr:].mean(), "{:.1f}")
        add(sec, "Corr. blocked offset vs low-ν band",
            _corr(_roll(off, r.nroll), _roll(low, r.nroll)), "{:+.2f}")

    sec = "Spectral shift"
    sh, se = r.shift, r.shift_se
    chi2 = float(np.mean((sh / se) ** 2))
    add(sec, "SD of fitted shift (cm⁻¹)", float(np.std(sh)), "{:.3f}")
    add(sec, "Typical fit uncertainty (cm⁻¹)", float(np.median(se)), "{:.3f}")
    add(sec, "Range (cm⁻¹)", f"{sh.min():+.3f} … {sh.max():+.3f}")
    add(sec, "SD in pixels", float(np.std(sh)) / r.pix, "{:.3f}")
    pm = (r.laser_nm * 1e-7) ** 2 * float(np.std(sh)) * 1e10
    add(sec, f"SD as laser shift (pm @ {r.laser_nm:g} nm)", pm, "{:.1f}")
    add(sec, "Reduced χ² vs zero shift", chi2, "{:.2f}")
    add(sec, "Corr. with time", _corr(sh, r.tmin), "{:+.2f}")
    add(sec, "Verdict", "shift detected" if chi2 > 2 else "no significant shift")

    sec = "Shape (PCA, area-normalised)"
    for j in range(min(3, len(r.pca_ev))):
        add(sec, f"PC{j+1} variance (%) · corr with time",
            f"{r.pca_ev[j]:.1f} · r = {_corr(r.pca_scores[:, j], r.tmin):+.2f}")
    add(sec, "Corr. PC1 score vs fitted shift", _corr(r.pca_scores[:, 0], sh), "{:+.2f}")

    sec = "Data quality"
    add(sec, "Cosmic rays removed", len(r.events), "{:.0f}")
    add(sec, "Acquisitions with cosmic rays", int((M["cosmic_ray_pixels"] > 0).sum()), "{:.0f}")
    dup = int(pd.DataFrame(r.series.Y).duplicated().sum())
    add(sec, "Duplicated spectra", dup, "{:.0f}")
    gaps = np.diff(r.tmin) * 60
    add(sec, "Largest gap between acquisitions (s)", float(gaps.max()) if len(gaps) else None, "{:.1f}")
    if r.events:
        big = sorted(r.events, key=lambda e: -e[2])[:3]
        add(sec, "Largest cosmic rays", "; ".join(f"#{i+1} @ {xx:.0f} cm⁻¹ (+{a:.0f})" for i, xx, a, _ in big))
    return rows


# --------------------------------------------------------------------------------------
# Figures (each returns a matplotlib Figure)
# --------------------------------------------------------------------------------------
def _style(ax):
    ax.grid(alpha=0.25, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _new_fig(w=12, h=8):
    return Figure(figsize=(w, h), dpi=100, layout="constrained")


def _title(fig, r, what):
    fig.suptitle(f"{what} — {r.series.name}", x=0.01, ha="left", fontsize=12)


def _spectra_lines(ax, x, Z, tmin, maxlines=400, lw=0.5, alpha=0.6):
    idx = np.unique(np.linspace(0, len(Z) - 1, min(maxlines, len(Z))).astype(int))
    segs = [np.column_stack([x, Z[i]]) for i in idx]
    norm = Normalize(0, max(tmin[-1], 1e-9))
    lc = LineCollection(segs, colors=SEQ_CMAP(norm(tmin[idx])), linewidths=lw, alpha=alpha)
    ax.add_collection(lc)
    ax.set_xlim(x.min(), x.max())
    lo, hi = np.percentile(Z[idx], 0.05), np.percentile(Z[idx], 99.95)
    pad = (hi - lo) * 0.05
    ax.set_ylim(lo - pad, hi + pad)
    return norm


def _time_colorbar(fig, ax, norm):
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=SEQ_CMAP)
    fig.colorbar(sm, ax=ax, pad=0.01).set_label("Time since start (min)")


def fig_overview(r):
    fig = _new_fig(13, 10.5)
    gs = fig.add_gridspec(4, 2, height_ratios=[1.2, 1, 1, 1])
    x, S, t, M = r.x, r.S, r.tmin, r.M
    ax = fig.add_subplot(gs[0, :])
    norm = _spectra_lines(ax, x, S, t)
    ax.axvspan(r.P["an_lo"], r.P["an_hi"], color="#f2f2f2", zorder=-1, lw=0)
    ax.set_xlabel("Raman shift (cm⁻¹)"); ax.set_ylabel("Counts (dark-subtracted)")
    ax.set_title(f"All {len(S)} spectra (shaded = analysis range)", loc="left", fontsize=10)
    _time_colorbar(fig, ax, norm); _style(ax)

    tot = M["total_counts"].to_numpy(); p = (tot / tot[:r.nref].mean() - 1) * 100
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, p, ".", ms=2, color="#9ecae1"); ax.plot(t, _roll(p, r.nroll), color="#08306b", lw=2)
    ax.axhline(0, color="#888", lw=0.6)
    ax.set_title("Total signal vs first minute (%)", loc="left", fontsize=10); _style(ax)

    ax = fig.add_subplot(gs[1, 1])
    _region_traces(ax, r)
    ax.set_title("By spectral region (%, rolling mean)", loc="left", fontsize=10); _style(ax)

    ax = fig.add_subplot(gs[2, 0])
    ax.errorbar(t, r.shift, yerr=r.shift_se, fmt=".", ms=2, lw=0.4, color="#2a6fdb", alpha=0.6)
    ax.plot(t, _roll(r.shift, r.nroll), color="#08306b", lw=1.5)
    ax.axhline(0, color="#888", lw=0.6)
    ax.set_title(f"Fitted spectral shift (cm⁻¹), SD = {np.std(r.shift):.3f}", loc="left", fontsize=10)
    _style(ax)

    ax = fig.add_subplot(gs[2, 1])
    _baseline_traces(ax, r, labels_right=False)
    ax.set_title("Baseline vs Raman bands (%, rolling mean)", loc="left", fontsize=10); _style(ax)

    ax = fig.add_subplot(gs[3, 0])
    off = M["blocked_offset_per_pixel"].to_numpy()
    ax.plot(t, off, ".", ms=2, color="#bbbbbb"); ax.plot(t, _roll(off, r.nroll), color=TXT, lw=1.8)
    ax.set_title(f"Offset in blocked region < {r.P['blk_hi']:g} cm⁻¹ (counts/px)", loc="left", fontsize=10)
    ax.set_xlabel("Time since start (min)"); _style(ax)

    ax = fig.add_subplot(gs[3, 1])
    for j, col in enumerate(["#b2182b", "#2e8b57"][: r.pca_scores.shape[1]]):
        ax.plot(t, _roll(r.pca_scores[:, j], r.nroll), color=col, lw=1.8,
                label=f"PC{j+1} ({r.pca_ev[j]:.1f}%)")
    ax.axhline(0, color="#888", lw=0.6); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Shape change: PCA scores (normalised spectra)", loc="left", fontsize=10)
    ax.set_xlabel("Time since start (min)"); _style(ax)
    _title(fig, r, "Overview")
    return fig


def _region_traces(ax, r, label_end=True):
    t, M = r.tmin, r.M
    cols = [c for c in M.columns if c.startswith("region")]
    for k, c in enumerate(cols):
        v = M[c].to_numpy(); p = (v / v[:r.nref].mean() - 1) * 100
        lo, hi = r.regions[k]
        ax.plot(t, _roll(p, r.nroll), color=REGION_COLORS[k], lw=1.8, label=f"{lo:.0f}–{hi:.0f} cm⁻¹")
    ax.axhline(0, color="#888", lw=0.6)
    ax.legend(frameon=False, fontsize=8)


def _baseline_traces(ax, r, labels_right=True):
    t, M = r.tmin, r.M
    items = [("baseline_area", "#b35c00", f"Baseline area {r.P['bl_lo']:g}–{r.P['bl_hi']:g}"),
             ("raman_band_area", "#2e8b57", f"Raman band area {r.P['bl_lo']:g}–{r.P['bl_hi']:g}"),
             ("low_band_total", "#2a6fdb", f"Low-ν band {r.P['low_lo']:g}–{r.P['low_hi']:g} (total)"),
             ("baseline_slope_B_over_A", "#7a4fb5", "Baseline slope (B / A)")]
    for col, c, lab in items:
        v = M[col].to_numpy(); p = (v / v[:r.nref].mean() - 1) * 100
        y = _roll(p, r.nroll)
        ax.plot(t, y, color=c, lw=1.8, label=lab)
        if labels_right:
            ax.text(t[-1] + (t[-1] - t[0]) * 0.01, y[-1], lab, fontsize=8, va="center", color=TXT)
    ax.axhline(0, color="#888", lw=0.6)
    if labels_right:
        ax.set_xlim(t[0], t[-1] + (t[-1] - t[0]) * 0.32)
    else:
        ax.legend(frameon=False, fontsize=7.5, loc="best", ncol=2)


def fig_spectra(r):
    s = r.series
    fig = _new_fig(12, 11)
    axs = fig.subplots(3, 1, height_ratios=[1, 1, 1.1])
    x, t = r.x, r.tmin
    norm = _spectra_lines(axs[0], x, s.Y, t)
    if s.dark is not None:
        axs[0].plot(x, s.dark, color="#555", lw=1, label="Dark")
        axs[0].legend(frameon=False, loc="upper right")
        lo = min(axs[0].get_ylim()[0], np.percentile(s.dark, 1))
        axs[0].set_ylim(lo, axs[0].get_ylim()[1])
    axs[0].set_title(f"Raw spectra (all {len(s.Y)} acquisitions)" + (" + dark" if s.dark is not None else ""),
                     loc="left")
    _time_colorbar(fig, axs[0], norm)
    norm = _spectra_lines(axs[1], x, r.S, t)
    axs[1].set_title("Dark-subtracted, cosmic rays removed", loc="left")
    _time_colorbar(fig, axs[1], norm)
    D = r.S - r.S.mean(0)
    v = np.percentile(np.abs(D[:, r.masks["an"]]), 99)
    im = axs[2].pcolormesh(x, t, D, shading="nearest", rasterized=True, vmin=-v, vmax=v, cmap=DIV_CMAP)
    fig.colorbar(im, ax=axs[2], pad=0.01).set_label("Counts vs mean spectrum")
    axs[2].set_title("Deviation from mean spectrum vs time", loc="left")
    axs[2].set_ylabel("Time since start (min)")
    for a in axs:
        a.set_xlabel("Raman shift (cm⁻¹)"); _style(a)
    axs[0].set_ylabel("Counts"); axs[1].set_ylabel("Counts")
    _title(fig, r, "Spectra")
    return fig


def fig_signal(r):
    fig = _new_fig(12, 8)
    axs = fig.subplots(2, 1, sharex=True)
    t, tot = r.tmin, r.M["total_counts"].to_numpy()
    axs[0].plot(t, tot, ".", ms=2, color="#9ecae1", label="Each acquisition")
    axs[0].plot(t, _roll(tot, r.nroll), color="#08306b", lw=2, label=f"Rolling mean ({r.P['smooth_s']:g} s)")
    axs[0].set_ylabel("Integrated counts")
    axs[0].legend(frameon=False, loc="best")
    axs[0].set_title(f"Dark-subtracted signal, {r.P['an_lo']:g}–{r.P['an_hi']:g} cm⁻¹", loc="left")
    _region_traces(axs[1], r)
    axs[1].set_ylabel("Change vs first window (%)")
    axs[1].set_title("By spectral region (rolling mean)", loc="left")
    axs[1].set_xlabel("Time since start (min)")
    for a in axs:
        _style(a)
    _title(fig, r, "Signal vs time")
    return fig


def fig_baseline(r):
    fig = _new_fig(12, 13)
    axs = fig.subplots(4, 1, height_ratios=[1, 0.75, 1, 0.7])
    x, S, B, R, t = r.x, r.S, r.B, r.R, r.tmin
    a = axs[0]
    a.plot(x, S.mean(0), color="#08306b", lw=1, label="Mean spectrum")
    a.fill_between(x, B.min(0), B.max(0), color="#e08a00", alpha=0.35, lw=0, label="Baseline, min–max")
    a.plot(x, B.mean(0), color="#b35c00", lw=1.2, label="Mean baseline")
    a.plot(x, R.mean(0), color="#2e8b57", lw=0.9, label="Baseline-corrected")
    a.axvspan(r.P["bl_lo"], r.P["bl_hi"], color="#f4f4f4", zorder=-1, lw=0)
    a.set_title(f"Baseline model (ALS, λ={r.P['als_lambda']:g}, p={r.P['als_p']:g}); "
                f"shaded = baseline-metrics range", loc="left")
    a.set_ylabel("Counts"); a.set_xlabel("Raman shift (cm⁻¹)"); a.legend(frameon=False, fontsize=8)
    bl = r.masks["bl"]
    a = axs[1]
    a.plot(x[bl], B[:, bl].std(0) / np.maximum(B[:, bl].mean(0), 1) * 100, color="#b35c00", lw=1.2,
           label="Baseline")
    a.plot(x[bl], S[:, bl].std(0) / np.maximum(S[:, bl].mean(0), 1) * 100, color="#08306b", lw=0.6,
           alpha=0.7, label="Signal (incl. noise)")
    a.set_ylim(0, None); a.set_ylabel("SD over time (%)"); a.set_xlabel("Raman shift (cm⁻¹)")
    a.set_title("Variability per wavenumber", loc="left"); a.legend(frameon=False, fontsize=8)
    a.set_xlim(axs[0].get_xlim())
    a = axs[2]
    _baseline_traces(a, r)
    a.set_ylabel("Change vs first window (%)"); a.set_title("Baseline vs Raman bands over time", loc="left")
    a = axs[3]
    off = r.M["blocked_offset_per_pixel"].to_numpy()
    a.plot(t, off, ".", ms=2, color="#bbbbbb"); a.plot(t, _roll(off, r.nroll), color=TXT, lw=2)
    a.set_ylabel("Counts / pixel"); a.set_xlabel("Time since start (min)")
    a.set_xlim(axs[2].get_xlim())
    a.set_title(f"Residual offset in blocked region (< {r.P['blk_hi']:g} cm⁻¹)", loc="left")
    for a in axs:
        _style(a)
    _title(fig, r, "Baseline variability")
    return fig


def fig_shift(r):
    fig = _new_fig(12, 7.5)
    axs = fig.subplots(2, 1, height_ratios=[1.3, 1])
    t = r.tmin
    a = axs[0]
    a.errorbar(t, r.shift, yerr=r.shift_se, fmt=".", ms=3, lw=0.5, color="#2a6fdb", alpha=0.6,
               label="Each acquisition ± 1 SE")
    a.plot(t, _roll(r.shift, r.nroll), color="#08306b", lw=2, label="Rolling mean")
    a.axhline(0, color="#888", lw=0.6); a.legend(frameon=False, fontsize=8)
    pm = (r.laser_nm * 1e-7) ** 2 * np.std(r.shift) * 1e10
    a.set_title(f"Fitted shift: SD = {np.std(r.shift):.3f} cm⁻¹ ≈ {np.std(r.shift)/r.pix:.3f} px "
                f"≈ {pm:.1f} pm @ {r.laser_nm:g} nm", loc="left")
    a.set_ylabel("Shift (cm⁻¹)"); a.set_xlabel("Time since start (min)")
    a = axs[1]
    tot = r.M["total_counts"].to_numpy()
    sc = a.scatter((tot / tot[:r.nref].mean() - 1) * 100, r.shift, c=t, cmap=SEQ_CMAP, s=6)
    fig.colorbar(sc, ax=a, pad=0.01).set_label("Time (min)")
    a.set_xlabel("Total signal vs first window (%)"); a.set_ylabel("Shift (cm⁻¹)")
    a.set_title(f"Shift vs intensity (r = {_corr(tot, r.shift):+.2f})", loc="left")
    for a in axs:
        _style(a)
    _title(fig, r, "Spectral shift")
    return fig


def fig_pca(r):
    fig = _new_fig(12, 8.5)
    axs = fig.subplots(2, 1)
    a = axs[0]
    cols = ["#b2182b", "#2e8b57", "#7a4fb5"]
    k = r.pca_load.shape[0]
    span = np.abs(r.pca_load).max() * 2.2
    for j in range(k):
        a.plot(r.xa, r.pca_load[j] - j * span, color=cols[j], lw=1.2,
               label=f"PC{j+1} ({r.pca_ev[j]:.1f}%)" + (", offset" if j else ""))
        a.axhline(-j * span, color="#aaa", lw=0.5)
    a2 = a.twinx()
    a2.plot(r.xa, r.dm, color="#999", lw=0.7)
    a2.set_ylabel("d(mean)/dx — shape of a pure shift", color="#888")
    a.set_ylabel("Loading"); a.set_xlabel("Raman shift (cm⁻¹)"); a.legend(frameon=False, fontsize=8, loc="upper right")
    a.set_title("Loadings (grey = what a spectral shift would look like)", loc="left")
    a = axs[1]
    for j in range(k):
        a.plot(r.tmin, r.pca_scores[:, j], ".", ms=2, color=cols[j], alpha=0.35)
        a.plot(r.tmin, _roll(r.pca_scores[:, j], r.nroll), color=cols[j], lw=1.8,
               label=f"PC{j+1}: r(time) = {_corr(r.pca_scores[:, j], r.tmin):+.2f}")
    a.axhline(0, color="#888", lw=0.6); a.legend(frameon=False, fontsize=8)
    a.set_xlabel("Time since start (min)"); a.set_ylabel("Score")
    a.set_title("Scores", loc="left")
    for a in axs:
        _style(a)
    _title(fig, r, "PCA of area-normalised spectra")
    return fig


def fig_cosmics(r):
    fig = _new_fig(12, 7)
    axs = fig.subplots(2, 1, height_ratios=[1, 1.3], sharex=True)
    axs[0].plot(r.x, r.series.Y.mean(0) - (r.series.dark if r.series.dark is not None else 0),
                color="#08306b", lw=0.8)
    axs[0].set_ylabel("Mean counts")
    axs[0].set_title(f"{len(r.events)} cosmic rays removed (threshold z = {r.P['cr_z']:g})", loc="left")
    if r.events:
        ev = np.array([(i, xx, amp) for i, xx, amp, _ in r.events])
        for xx in ev[:, 1]:
            axs[0].axvline(xx, color="#b2182b", lw=0.5, alpha=0.5)
        sc = axs[1].scatter(ev[:, 1], r.tmin[ev[:, 0].astype(int)], s=10 + 60 * ev[:, 2] / ev[:, 2].max(),
                            c=ev[:, 2], cmap=LinearSegmentedColormap.from_list("r", ["#fcbba1", "#99000d"]))
        fig.colorbar(sc, ax=axs[1], pad=0.01).set_label("Amplitude (counts)")
    axs[1].set_ylabel("Time since start (min)"); axs[1].set_xlabel("Raman shift (cm⁻¹)")
    axs[1].set_ylim(0, max(r.tmin[-1], 1e-6))
    for a in axs:
        _style(a)
    _title(fig, r, "Cosmic rays")
    return fig


def fig_compare(results, P):
    """Several series on a common clock-time axis; % relative to the first minute of the first series."""
    fig = _new_fig(14, 12)
    axs = fig.subplots(4, 2).ravel()
    ref_r = results[0]
    clock = all(r.series.times is not None for r in results)
    tz = P["tz"]
    items = [("total_counts", "Total signal (analysis range)", "pct"),
             ("baseline_area", "Baseline area", "pct"),
             ("raman_band_area", "Raman band area (baseline-corrected)", "pct"),
             ("low_band_total", "Low-ν band (total)", "pct"),
             ("baseline_slope_B_over_A", "Baseline slope (B / A)", "pct"),
             ("blocked_offset_per_pixel", "Blocked-region offset (counts/px)", "abs")]
    for a, (col, lab, kind) in zip(axs, items):
        ref = ref_r.M[col].to_numpy()[:ref_r.nref].mean()
        for i, r in enumerate(results):
            v = r.M[col].to_numpy()
            y = (v / ref - 1) * 100 if kind == "pct" else v
            tt = r.series.times.tz_convert(tz).tz_localize(None) if clock else r.tmin
            a.plot(tt, _roll(y, r.nroll), color=SERIES_COLORS[i % len(SERIES_COLORS)], lw=1.8)
        if kind == "pct":
            a.axhline(0, color="#888", lw=0.6)
            a.set_ylabel("% vs 1st series, 1st window")
        else:
            a.set_ylabel("Counts / pixel")
        a.set_title(lab, loc="left", fontsize=10)
        if clock:
            a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            a.set_xlabel(f"Clock time ({tz})")
        else:
            a.set_xlabel("Time since series start (min)")
    a = axs[6]
    m0 = ref_r.S.mean(0)
    mm = ref_r.masks["an"]
    for i, r in enumerate(results[1:], start=1):
        if r.x.shape == ref_r.x.shape and np.allclose(r.x, ref_r.x):
            d = (r.S.mean(0) / np.maximum(m0, 1) - 1) * 100
            a.plot(r.x[mm], savgol_filter(d, 9, 2)[mm], color=SERIES_COLORS[i % 6], lw=1)
    a.axhline(0, color="#888", lw=0.6)
    a.set_title("Mean spectrum vs 1st series (%)", loc="left", fontsize=10); a.set_xlabel("Raman shift (cm⁻¹)")
    a = axs[7]
    if ref_r.series.dark is not None:
        for i, r in enumerate(results[1:], start=1):
            if r.series.dark is not None and r.x.shape == ref_r.x.shape:
                a.plot(r.x, r.series.dark - ref_r.series.dark, color=SERIES_COLORS[i % 6], lw=0.5)
    a.set_title("Dark frame minus 1st series dark (counts)", loc="left", fontsize=10)
    a.set_xlabel("Raman shift (cm⁻¹)")
    for a in axs:
        _style(a)
    handles = [Line2D([], [], color=SERIES_COLORS[i % 6], lw=2) for i in range(len(results))]
    labels = []
    for r in results:
        s = r.series
        if s.times is not None:
            t0, t1 = s.times[0].tz_convert(tz), s.times[-1].tz_convert(tz)
            labels.append(f"{s.name} ({t0:%H:%M}–{t1:%H:%M}, {len(s.Y)} acq.)")
        else:
            labels.append(f"{s.name} ({len(s.Y)} acq.)")
    fig.legend(handles, labels, loc="outside upper right", frameon=False, ncol=min(3, len(results)), fontsize=9)
    fig.suptitle("Series comparison (rolling means)", x=0.01, ha="left", fontsize=12)
    return fig


PLOTS = [  # key, button label, function, per-series?
    ("overview", "Overview", fig_overview, True),
    ("spectra", "All spectra", fig_spectra, True),
    ("signal", "Signal vs time", fig_signal, True),
    ("baseline", "Baseline", fig_baseline, True),
    ("shift", "Spectral shift", fig_shift, True),
    ("pca", "PCA (shape)", fig_pca, True),
    ("cosmics", "Cosmic rays", fig_cosmics, True),
    ("compare", "Compare series", None, False),
]


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------
def _safe(name):
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", name).strip() or "series"


def summary_table(results):
    keys, sections = [], {}
    for r in results:
        for sec, name, _, _ in r.summary:
            if (sec, name) not in sections:
                sections[(sec, name)] = True
                keys.append((sec, name))
    df = pd.DataFrame({"Section": [k[0] for k in keys], "Metric": [k[1] for k in keys]})
    for r in results:
        d = {(sec, name): val for sec, name, val, _ in r.summary}
        df[r.series.name] = [d.get(k, "") for k in keys]
    return df


def export_all(results, P, folder, log=print):
    os.makedirs(folder, exist_ok=True)
    summary_table(results).to_csv(os.path.join(folder, "summary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([(k, P[k]) for k in DEFAULTS], columns=["parameter", "value"]).to_csv(
        os.path.join(folder, "parameters.csv"), index=False)
    for r in results:
        stem = _safe(r.series.name)
        r.M.to_csv(os.path.join(folder, f"{stem}_per_acquisition.csv"), index=False)
        for key, _, fn, per in PLOTS:
            if per:
                fig = fn(r)
                fig.savefig(os.path.join(folder, f"{stem}_{key}.png"), dpi=150)
                log(f"saved {stem}_{key}.png")
    if len(results) > 1:
        fig_compare(results, P).savefig(os.path.join(folder, "comparison.png"), dpi=150)
        log("saved comparison.png")


# --------------------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------------------
def run_gui(initial_files, autorun=False):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    class Tooltip:
        def __init__(self, widget, text):
            self.w, self.text, self.tip = widget, text, None
            widget.bind("<Enter>", self.show); widget.bind("<Leave>", self.hide)

        def show(self, _):
            if not self.text:
                return
            self.tip = tk.Toplevel(self.w); self.tip.wm_overrideredirect(True)
            x, y = self.w.winfo_rootx() + 20, self.w.winfo_rooty() + self.w.winfo_height() + 2
            self.tip.wm_geometry(f"+{x}+{y}")
            tk.Label(self.tip, text=self.text, background="#ffffe0", relief="solid", borderwidth=1,
                     wraplength=320, justify="left", font=("TkDefaultFont", 9)).pack()

        def hide(self, _):
            if self.tip:
                self.tip.destroy(); self.tip = None

    class App:
        def __init__(self, root):
            self.root = root
            root.title(f"{APP_TITLE} {VERSION}")
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            root.geometry(f"{min(1400, int(sw * 0.9))}x{min(860, int(sh * 0.85))}")
            self.series, self.results, self.q = [], [], queue.Queue()
            self.busy = False
            style = ttk.Style(root)
            try:
                style.theme_use("clam")
            except tk.TclError:
                pass
            style.configure("Section.TLabel", font=("TkDefaultFont", 10, "bold"))
            style.configure("Big.TButton", padding=(10, 6))
            style.configure("Treeview", rowheight=22)

            # ---- top bar
            top = ttk.Frame(root, padding=(8, 6)); top.pack(fill="x")
            self.btn_open = ttk.Button(top, text="Open CSV / ZIP…", command=self.open_files, style="Big.TButton")
            self.btn_add = ttk.Button(top, text="Add series…", command=lambda: self.open_files(add=True))
            self.btn_clear = ttk.Button(top, text="Clear", command=self.clear)
            self.btn_run = ttk.Button(top, text="▶  Run analysis", command=self.run, style="Big.TButton")
            self.btn_export = ttk.Button(top, text="Export results…", command=self.export)
            for b in (self.btn_open, self.btn_add, self.btn_clear, self.btn_run, self.btn_export):
                b.pack(side="left", padx=3)
            self.auto_open = tk.BooleanVar(value=True)
            ttk.Checkbutton(top, text="Open graphs after analysis", variable=self.auto_open).pack(side="left", padx=12)
            self.status = tk.StringVar(value="Open one or more CSV / ZIP files to start.")
            self.prog = ttk.Progressbar(top, length=180, mode="determinate", maximum=1.0)
            self.prog.pack(side="right", padx=4)
            ttk.Label(top, textvariable=self.status, foreground="#555").pack(side="right", padx=6)

            pw = ttk.PanedWindow(root, orient="horizontal"); pw.pack(fill="both", expand=True, padx=6, pady=(0, 6))

            # ---- left: parameters
            left = ttk.Frame(pw); pw.add(left, weight=0)
            ttk.Label(left, text="Parameters", style="Section.TLabel").pack(anchor="w", padx=6, pady=(4, 2))
            canvas = tk.Canvas(left, width=380, highlightthickness=0)
            sb = ttk.Scrollbar(left, orient="vertical", command=canvas.yview)
            inner = ttk.Frame(canvas)
            inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
            canvas.create_window((0, 0), window=inner, anchor="nw")
            canvas.configure(yscrollcommand=sb.set)
            canvas.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
            canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units")
                            if str(e.widget).startswith(str(canvas)) else None)
            self.vars, group = {}, None
            row = 0
            for key, label, grp, default, typ, hlp in PARAMS:
                if grp != group:
                    group = grp
                    ttk.Label(inner, text=grp, style="Section.TLabel").grid(row=row, column=0, columnspan=2,
                                                                            sticky="w", padx=6, pady=(10, 2))
                    row += 1
                lab = ttk.Label(inner, text=label)
                lab.grid(row=row, column=0, sticky="w", padx=(10, 4), pady=1)
                v = tk.StringVar(value=self._fmt(default))
                e = ttk.Entry(inner, textvariable=v, width=13)
                e.grid(row=row, column=1, sticky="w", padx=2, pady=1)
                Tooltip(lab, hlp); Tooltip(e, hlp)
                self.vars[key] = v
                row += 1
            ttk.Button(inner, text="Reset to defaults", command=self.reset_params).grid(
                row=row, column=0, columnspan=2, sticky="w", padx=10, pady=10)

            # ---- right: series list, plot buttons, results table
            right = ttk.Frame(pw); pw.add(right, weight=1)
            ttk.Label(right, text="Loaded series", style="Section.TLabel").pack(anchor="w", padx=4, pady=(4, 2))
            cols = ("start", "n", "dur", "settings", "dark", "source")
            self.tree_s = ttk.Treeview(right, columns=cols, show="headings", height=4, selectmode="browse")
            for c, h, w in zip(cols, ["Start", "Acq.", "Duration", "Settings", "Dark", "File"],
                               [140, 60, 80, 260, 140, 320]):
                self.tree_s.heading(c, text=h); self.tree_s.column(c, width=w, anchor="w", stretch=c == "source")
            self.tree_s.pack(fill="x", padx=4)

            pf = ttk.Frame(right, padding=(0, 8)); pf.pack(fill="x")
            ttk.Label(pf, text="Graphs:", style="Section.TLabel").pack(side="left", padx=(4, 8))
            self.plot_btns = []
            for key, lab, fn, per in PLOTS:
                b = ttk.Button(pf, text=lab, command=lambda k=key: self.show_plot(k))
                b.pack(side="left", padx=2)
                self.plot_btns.append(b)
            ttk.Label(right, text="(per-series graphs use the series selected above)",
                      foreground="#777").pack(anchor="w", padx=6)

            hdr = ttk.Frame(right); hdr.pack(fill="x", pady=(6, 2))
            ttk.Label(hdr, text="Results", style="Section.TLabel").pack(side="left", padx=4)
            ttk.Button(hdr, text="Copy table", command=self.copy_table).pack(side="right", padx=4)
            tf = ttk.Frame(right); tf.pack(fill="both", expand=True, padx=4)
            self.tree_r = ttk.Treeview(tf, columns=("metric",), show="headings")
            ysb = ttk.Scrollbar(tf, orient="vertical", command=self.tree_r.yview)
            xsb = ttk.Scrollbar(tf, orient="horizontal", command=self.tree_r.xview)
            self.tree_r.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
            self.tree_r.grid(row=0, column=0, sticky="nsew"); ysb.grid(row=0, column=1, sticky="ns")
            xsb.grid(row=1, column=0, sticky="ew")
            tf.rowconfigure(0, weight=1); tf.columnconfigure(0, weight=1)
            self.tree_r.tag_configure("section", background="#e8eef7", font=("TkDefaultFont", 9, "bold"))
            self._set_state()
            if initial_files:
                root.after(200, lambda: self._load(initial_files, add=False))

        # ---------- helpers
        @staticmethod
        def _fmt(v):
            if isinstance(v, float):
                return f"{v:g}"
            return str(v)

        def reset_params(self):
            for k, v in DEFAULTS.items():
                self.vars[k].set(self._fmt(v))

        def read_params(self):
            P = {}
            for key, label, _, default, typ, _ in PARAMS:
                txt = self.vars[key].get().strip()
                try:
                    P[key] = typ(float(txt)) if typ in (int, float) else (txt or default)
                except ValueError:
                    raise ValueError(f"'{label}': '{txt}' is not a number")
            for a, b, lab in [("an_lo", "an_hi", "Analysis range"), ("bl_lo", "bl_hi", "Baseline metrics range"),
                              ("low_lo", "low_hi", "Low-ν band"), ("sa_lo", "sa_hi", "Slope region A"),
                              ("sb_lo", "sb_hi", "Slope region B")]:
                if P[a] >= P[b]:
                    raise ValueError(f"{lab}: 'from' must be smaller than 'to'")
            if not 0 < P["als_p"] < 0.5:
                raise ValueError("ALS asymmetry p must be between 0 and 0.5")
            if P["als_lambda"] <= 0:
                raise ValueError("ALS λ must be positive")
            try:
                pd.Timestamp.now(tz=P["tz"])
            except Exception:
                raise ValueError(f"Unknown time zone '{P['tz']}'")
            return P

        def _set_state(self):
            has_s, has_r = bool(self.series), bool(self.results)
            st = lambda on: ["!disabled"] if on and not self.busy else ["disabled"]
            self.btn_run.state(st(has_s)); self.btn_export.state(st(has_r))
            self.btn_add.state(st(True)); self.btn_open.state(st(True)); self.btn_clear.state(st(has_s))
            for (key, *_), b in zip(PLOTS, self.plot_btns):
                b.state(st(has_r and (key != "compare" or len(self.results) > 1)))

        def selected_result(self):
            sel = self.tree_s.selection()
            idx = self.tree_s.index(sel[0]) if sel else 0
            return self.results[min(idx, len(self.results) - 1)]

        # ---------- loading
        def open_files(self, add=False):
            paths = filedialog.askopenfilenames(
                title="Select Raman series (CSV or ZIP)",
                filetypes=[("CSV or ZIP", "*.csv *.zip *.txt"), ("All files", "*.*")])
            if paths:
                self._load(list(paths), add=add)

        def _load(self, paths, add):
            self.busy = True; self._set_state()
            self.status.set("Loading…"); self.prog.configure(mode="indeterminate"); self.prog.start(12)

            def work():
                try:
                    self.q.put(("loaded", (load_inputs(paths), add)))
                except Exception as e:
                    self.q.put(("error", f"Could not read the file(s):\n\n{e}"))
            threading.Thread(target=work, daemon=True).start()
            self.root.after(100, self._poll)

        def clear(self):
            self.series, self.results = [], []
            self.tree_s.delete(*self.tree_s.get_children()); self._fill_results()
            self.status.set("Cleared."); self._set_state()

        def _fill_series(self):
            self.tree_s.delete(*self.tree_s.get_children())
            tz = self.vars["tz"].get().strip() or "UTC"
            for s in self.series:
                try:
                    start = s.times[0].tz_convert(tz).strftime("%Y-%m-%d %H:%M") if s.times is not None else "–"
                except Exception:
                    start = str(s.times[0]) if s.times is not None else "–"
                st = s.settings
                parts = []
                if st["laser_nm"]: parts.append(f"{st['laser_nm']:g} nm")
                if st["power"] is not None: parts.append(f"P {st['power']:g}")
                if st["integration"] is not None: parts.append(f"{st['integration']:g} s int.")
                if st["tec"] is not None: parts.append(f"TEC {st['tec']:g} °C")
                self.tree_s.insert("", "end", values=(start, len(s.Y), f"{s.tmin[-1]:.1f} min",
                                                      ", ".join(parts) or "–",
                                                      f"{s.n_dark}, {s.dark_pos}" if s.n_dark else "none",
                                                      s.source))
            kids = self.tree_s.get_children()
            if kids:
                self.tree_s.selection_set(kids[0])

        # ---------- analysis
        def run(self):
            try:
                P = self.read_params()
            except ValueError as e:
                messagebox.showerror("Parameters", str(e)); return
            self.busy = True; self._set_state()
            self.prog.stop(); self.prog.configure(mode="determinate", value=0)
            series = list(self.series)

            def work():
                out = []
                try:
                    N = len(series)
                    for i, s in enumerate(series):
                        out.append(analyse(s, P, progress=lambda f, m, i=i, s=s:
                                           self.q.put(("progress", ((i + f) / N, f"{s.name}: {m}")))))
                    self.q.put(("analysed", (out, P)))
                except Exception as e:
                    self.q.put(("error", f"Analysis failed:\n\n{e}\n\n{traceback.format_exc(limit=3)}"))
            threading.Thread(target=work, daemon=True).start()
            self.root.after(100, self._poll)

        def _poll(self):
            done = False
            try:
                while True:
                    kind, payload = self.q.get_nowait()
                    if kind == "progress":
                        f, msg = payload; self.prog.configure(value=f); self.status.set(msg)
                    elif kind == "loaded":
                        ser, add = payload
                        self.series = (self.series + ser) if add else ser
                        if all(s.t0 is not None for s in self.series):
                            self.series.sort(key=lambda s: s.t0)
                        _dedupe_names(self.series)
                        self.results = []
                        self._fill_series(); self._fill_results()
                        self.status.set(f"{len(self.series)} series loaded — set parameters and press Run.")
                        done = True
                        if autorun:
                            self.root.after(300, self.run)
                    elif kind == "analysed":
                        self.results, self.P = payload
                        self._fill_results()
                        self.status.set(f"Analysis done ({len(self.results)} series).")
                        done = True
                        if self.auto_open.get():
                            self.root.after(50, self._auto_open)
                    elif kind == "error":
                        messagebox.showerror(APP_TITLE, payload); self.status.set("Error — see message.")
                        done = True
            except queue.Empty:
                pass
            if done:
                self.busy = False; self.prog.stop()
                self.prog.configure(mode="determinate", value=1.0 if self.results else 0); self._set_state()
            else:
                self.root.after(100, self._poll)

        def _auto_open(self):
            if len(self.results) > 1:
                self.show_plot("compare")
            for r in self.results[:3]:
                self.popup(fig_overview(r), f"Overview — {r.series.name}")

        def _fill_results(self):
            t = self.tree_r
            t.delete(*t.get_children())
            names = [r.series.name for r in self.results]
            cols = ["metric"] + [f"s{i}" for i in range(len(names))]
            t.configure(columns=cols)
            t.heading("metric", text="Metric"); t.column("metric", width=300, anchor="w", stretch=False)
            for i, n in enumerate(names):
                t.heading(f"s{i}", text=n); t.column(f"s{i}", width=210, anchor="w", stretch=True)
            if not self.results:
                return
            df = summary_table(self.results)
            sec = None
            for _, rowv in df.iterrows():
                if rowv["Section"] != sec:
                    sec = rowv["Section"]
                    t.insert("", "end", values=[sec] + [""] * len(names), tags=("section",))
                t.insert("", "end", values=["   " + rowv["Metric"]] + [rowv[n] for n in names])

        def copy_table(self):
            if not self.results:
                return
            txt = summary_table(self.results).to_csv(sep="\t", index=False)
            self.root.clipboard_clear(); self.root.clipboard_append(txt)
            self.status.set("Results table copied (tab-separated: paste into Excel, Notion, …).")

        # ---------- plots
        def show_plot(self, key):
            if not self.results:
                return
            self.root.config(cursor="watch"); self.root.update_idletasks()
            try:
                if key == "compare":
                    fig, title = fig_compare(self.results, self.P), "Series comparison"
                else:
                    r = self.selected_result()
                    fn = dict((k, f) for k, _, f, _ in PLOTS)[key]
                    lab = dict((k, l) for k, l, _, _ in PLOTS)[key]
                    fig, title = fn(r), f"{lab} — {r.series.name}"
                self.popup(fig, title)
            except Exception as e:
                messagebox.showerror(APP_TITLE, f"Could not draw the graph:\n\n{e}")
            finally:
                self.root.config(cursor="")

        def popup(self, fig, title):
            win = tk.Toplevel(self.root)
            win.title(title)
            w_in, h_in = fig.get_size_inches()
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            W, H = int(min(w_in * 100, sw * 0.92)), int(min(h_in * 100 + 40, sh * 0.88))
            n_open = len([c for c in self.root.winfo_children() if isinstance(c, tk.Toplevel)])
            win.geometry(f"{W}x{H}+{40 + 30 * (n_open % 8)}+{30 + 30 * (n_open % 8)}")
            canvas = FigureCanvasTkAgg(fig, master=win)
            tb = NavigationToolbar2Tk(canvas, win, pack_toolbar=False)
            tb.update()
            tb.pack(side="bottom", fill="x")
            canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
            canvas.draw()
            win.bind("<Escape>", lambda e: win.destroy())

        # ---------- export
        def export(self):
            if not self.results:
                return
            folder = filedialog.askdirectory(title="Choose a folder for the results")
            if not folder:
                return
            self.root.config(cursor="watch"); self.status.set("Exporting…"); self.root.update()
            try:
                export_all(self.results, self.P, folder,
                           log=lambda m: (self.status.set(m), self.root.update_idletasks()))
                self.status.set(f"Exported to {folder}")
                messagebox.showinfo(APP_TITLE, f"Summary table, per-acquisition CSVs and all graphs saved in:\n{folder}")
            except Exception as e:
                messagebox.showerror(APP_TITLE, f"Export failed:\n\n{e}")
            finally:
                self.root.config(cursor="")

    root = tk.Tk()
    App(root)
    root.mainloop()


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=APP_TITLE)
    ap.add_argument("files", nargs="*", help="CSV or ZIP files (each CSV = one series)")
    ap.add_argument("--run", action="store_true", help="GUI: start the analysis right after loading the files")
    ap.add_argument("--out", help="headless mode: analyse the files and write everything to this folder")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a parameter, e.g. --set als_lambda=1e7 (keys: " + ", ".join(DEFAULTS) + ")")
    a = ap.parse_args()
    if a.out:
        if not a.files:
            ap.error("give at least one file with --out")
        matplotlib.use("Agg")
        P = dict(DEFAULTS)
        types = {k: t for k, _, _, _, t, _ in PARAMS}
        for kv in a.set:
            k, v = kv.split("=", 1)
            if k not in P:
                ap.error(f"unknown parameter {k}")
            P[k] = types[k](float(v)) if types[k] in (int, float) else v
        series = load_inputs(a.files)
        results = []
        for s in series:
            print(f"analysing {s.name} ({len(s.Y)} acquisitions)…")
            results.append(analyse(s, P))
        export_all(results, P, a.out)
        print(summary_table(results).to_string(index=False))
    else:
        run_gui(a.files, autorun=a.run)


if __name__ == "__main__":
    main()
