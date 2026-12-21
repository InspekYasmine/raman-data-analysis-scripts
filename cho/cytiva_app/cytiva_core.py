"""
cytiva_core.py — Topic 06 (Cytiva CHO trial). Analysis core used by cytiva_app.py.

Purpose : load InSpek Raman dataset exports (any mix of CSVs, folders and nested zips),
          clean them (dark subtraction, integration time check, cosmic rays), and run the
          analyses of the Cytiva project: background/hump tracking, cleaning-step detection,
          stability (spread, drift, laser shift, PCA) and glucose/lactate tracking against
          reference (offline analyser) values, with univariate or PLS models and recalibration.
Inputs  : dataset_<date>_raman_<PROBE>.csv files (';'-separated: 9 metadata columns, 2048
          Raman-shift columns, then Series and Date), alone or inside zips/folders.
          Optional reference workbook: the "Cytiva data" sheet (Date & Time, Gluc (g/L),
          Lactate (g/L), Antifoam addition ...) or the InSpek reference template sheet.
Outputs : python objects (pandas DataFrames, numpy arrays); the UI does plots and exports.
Deps    : numpy, pandas, scipy, scikit-learn, openpyxl
Date    : 2026-12-19
Example : python3 -c "import cytiva_core as c; d=c.load_any('data.zip'); print(d.summary())"
Notes   : - Exported detector_integration_time is wrong for some series (18 Dec IPA 6 s and
            water 10 s exported as 1 s). The integration time is checked against the dark
            level (default detector: dark = 916 + 229.6·t counts) and the series name.
          - Spectra 'Date' is UTC. Reference times are local (Europe/Paris by default).
          - Built from topic 08 load.py (dark per series, Legendre baseline, PLS, LoD)
            and topic 09 raman_stability.py (spread, drift, shift, PCA).
"""
from __future__ import annotations
import io, os, re, zipfile, hashlib
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from scipy.ndimage import median_filter
from scipy import sparse
from scipy.sparse.linalg import spsolve

DARK_OFFSET, DARK_SLOPE = 916.0, 229.6     # counts, counts/s — RA62/RC16 OCU2indust detector
SAT_LEVEL = 65535
META_COLS = ["Series", "sequence", "measurement_type", "detector_integration_time",
             "detector_n_total_acquisitions", "laser_excitation_wavelength_nm",
             "laser_target_power", "Date"]

# ----------------------------------------------------------------------------- loading
def _iter_csv_sources(src, name="upload"):
    """Yield (name, bytes) of every CSV inside a path / zip bytes / folder (recursive)."""
    if isinstance(src, (bytes, bytearray)):
        if src[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(src)) as z:
                for n in z.namelist():
                    if n.endswith("/") or "__MACOSX" in n: continue
                    low = n.lower()
                    if low.endswith(".zip"):
                        yield from _iter_csv_sources(z.read(n), n)
                    elif low.endswith(".csv"):
                        yield n, z.read(n)
        elif name.lower().endswith(".csv"):
            yield name, bytes(src)
        return
    p = str(src)
    if os.path.isdir(p):
        for root, _, files in os.walk(p):
            for f in sorted(files):
                fp = os.path.join(root, f)
                if f.lower().endswith((".csv", ".zip")):
                    yield from _iter_csv_sources(open(fp, "rb").read(), fp)
    elif os.path.isfile(p):
        yield from _iter_csv_sources(open(p, "rb").read(), p)


def _probe_from_name(name, df):
    m = re.search(r"raman_([A-Za-z]+\d+)", os.path.basename(name))
    if m: return m.group(1).upper()
    m = re.search(r"_(R[A-Z]\d{2})_", os.path.basename(name))
    return m.group(1) if m else os.path.splitext(os.path.basename(name))[0]


def read_dataset_csv(name, raw: bytes):
    """Parse one InSpek dataset CSV. Returns (probe, meta DataFrame, x, Y float32) or None."""
    nl = raw.find(b"\n")
    head = raw[: nl if nl > 0 else len(raw)].decode("utf-8-sig", "replace").rstrip("\r")
    sep = ";" if head.count(";") > head.count(",") else ","
    cols = head.split(sep)
    if not ("Series" in cols and "Date" in cols and "measurement_type" in cols):
        return None
    num = [c for c in cols if re.fullmatch(r"-?\d+(\.\d+)?", c.strip())]
    df = pd.read_csv(io.BytesIO(raw), sep=sep, low_memory=False,
                     dtype={c: np.float32 for c in num})
    x = np.array(num, float)
    Y = df[num].to_numpy(np.float32)
    meta = df[[c for c in META_COLS if c in df.columns]].copy()
    meta["Date"] = pd.to_datetime(meta.Date, format="ISO8601", utc=True)
    meta["file"] = os.path.basename(name)
    return _probe_from_name(name, df), meta, x, Y


def _despike_dark(dk):
    """Remove cosmic rays from a single dark frame (they would print as negative spikes)."""
    med = median_filter(dk, 7, mode="nearest")
    r = dk - med
    s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    out = dk.copy(); bad = np.abs(r) > 6 * s
    out[bad] = med[bad]
    return out


def _tint_from_name(s):
    m = re.search(r"_(\d+(?:[.,]\d+)?)\s*(?:sec|s)(?:_|$)", s, flags=re.I)
    return float(m.group(1).replace(",", ".")) if m else np.nan


def classify_series(s):
    u = s.upper()
    if "IPA" in u: return "IPA"
    if "WATER" in u or "H2O" in u: return "water"
    if "CALIB" in u: return "calibration"
    if "BEFOREINOC" in u or "PREINOC" in u: return "pre-inoculation"
    if "CHO" in u or "CELL" in u or "CULTURE" in u: return "culture"
    if "LIVE" in u: return "live"
    return "other"


@dataclass
class Probe:
    name: str
    x: np.ndarray
    S: np.ndarray            # dark-subtracted counts/s, float32, one row per acquisition
    M: pd.DataFrame          # per-acquisition metadata (Series, Date, kind, tint, nsat, ...)
    series: pd.DataFrame     # per-series table (tint checks, kind, times)


@dataclass
class Dataset:
    probes: dict = field(default_factory=dict)
    skipped: list = field(default_factory=list)
    files: list = field(default_factory=list)

    def summary(self):
        rows = []
        for p, d in self.probes.items():
            rows.append(dict(probe=p, acquisitions=len(d.M), series=len(d.series),
                             start=d.M.Date.min(), end=d.M.Date.max(),
                             kinds=", ".join(f"{k}:{v}" for k, v in d.M.kind.value_counts().items())))
        return pd.DataFrame(rows)


def build_dataset(sources, dark_offset=DARK_OFFSET, dark_slope=DARK_SLOPE,
                  tint_mode="auto", cosmic_k=12.0):
    """sources: iterable of (name, bytes). Merges files per probe, removes duplicate
    acquisitions (same probe, Series, Date), dark-subtracts per series and converts to c/s."""
    parts, ds = {}, Dataset()
    for name, raw in sources:
        r = read_dataset_csv(name, raw)
        if r is None: ds.skipped.append(name); continue
        probe, meta, x, Y = r
        ds.files.append(f"{name} → {probe} ({len(meta)} rows)")
        parts.setdefault(probe, []).append((meta, x, Y))
    for probe, lst in parts.items():
        x = lst[0][1]
        metas, Ys = [], []
        for meta, xx, Y in lst:
            if len(xx) != len(x) or np.max(np.abs(xx - x)) > 1e-3:
                Y = np.array([np.interp(x, xx, y) for y in Y], np.float32)
            metas.append(meta); Ys.append(Y)
        meta = pd.concat(metas, ignore_index=True); Y = np.vstack(Ys)
        keep = ~meta.duplicated(subset=["Series", "measurement_type", "Date"])
        meta, Y = meta[keep].reset_index(drop=True), Y[keep.values]
        order = np.argsort(meta.Date.values, kind="stable")
        meta, Y = meta.iloc[order].reset_index(drop=True), Y[order]
        ds.probes[probe] = _process_probe(probe, x, meta, Y, dark_offset, dark_slope,
                                          tint_mode, cosmic_k)
    return ds


def _process_probe(probe, x, meta, Y, a, b, tint_mode, cosmic_k):
    out, rows, srows, flags, sats = [], [], [], [], []
    for s, idx in meta.groupby("Series", sort=False).groups.items():
        m = meta.loc[idx]
        d = m[m.measurement_type == "dark"]; r = m[m.measurement_type != "dark"]
        if len(r) == 0: continue
        if len(d):
            dk = _despike_dark(np.median(Y[d.index], 0) if len(d) > 2 else Y[d.index].mean(0))
        else:
            dk = None
        t_meta = float(r.detector_integration_time.dropna().iloc[0]) if r.detector_integration_time.notna().any() else np.nan
        t_name = _tint_from_name(s)
        t_dark = (dk.mean() - a) / b if dk is not None else np.nan
        if tint_mode == "metadata" or np.isnan(t_dark):
            t = t_meta if not np.isnan(t_meta) else t_name
        elif tint_mode == "dark":
            t = round(t_dark, 1)
        else:  # auto: candidate closest to the dark-derived value, else the dark value
            cands = [c for c in (t_meta, t_name) if not np.isnan(c) and c > 0]
            best = min(cands, key=lambda c: abs(c - t_dark)) if cands else np.nan
            t = best if (not np.isnan(best) and abs(best - t_dark) <= max(0.6, 0.15 * best)) else round(t_dark, 1)
        if dk is None:
            dk = np.full(Y.shape[1], a + b * t, np.float32)
        Yr = Y[r.index].astype(np.float32)
        sat = (Yr >= SAT_LEVEL).sum(1)
        Sr = (Yr - dk) / t
        # cosmic rays: acquisition max deviation from series median, in robust units
        if len(Sr) >= 3:
            med = np.median(Sr, 0)
            dev = Sr - med
            dev = dev - median_filter(dev, size=(1, 9), mode="nearest")   # narrow features only
            noise = 1.4826 * np.median(np.abs(dev), 0)
            noise = np.maximum(noise, np.median(noise)) + 1e-6           # floor: flat/saturated pixels
            z = dev / noise
            z[Yr >= SAT_LEVEL] = 0
            z = np.max(z, 1)
            cos = z > cosmic_k
        else:
            cos = np.zeros(len(Sr), bool)
        out.append(Sr); rows.extend(r.index); flags.extend(cos)
        mr = m.loc[r.index]
        srows.append(dict(Series=s, kind=classify_series(s), n=len(r), start=mr.Date.min(),
                          end=mr.Date.max(), tint_exported=t_meta, tint_name=t_name,
                          tint_from_dark=round(t_dark, 2) if not np.isnan(t_dark) else np.nan,
                          tint_used=t, max_saturated_px=int(sat.max()), n_cosmic=int(cos.sum()),
                          tint_flag=(not np.isnan(t_meta) and abs(t - t_meta) > 1e-6)))
        sats.append(sat)
    S = np.vstack(out).astype(np.float32)
    M = meta.loc[rows, ["Series", "Date", "file"]].reset_index(drop=True)
    sat = np.concatenate(sats)
    M["kind"] = M.Series.map(classify_series)
    M["nsat"] = sat
    M["cosmic"] = flags
    ser = pd.DataFrame(srows)
    M = M.merge(ser[["Series", "tint_used"]], on="Series", how="left")
    order = np.argsort(M.Date.values, kind="stable")
    return Probe(probe, x, S[order], M.iloc[order].reset_index(drop=True), ser)



def load_any(*srcs, **kw):
    def gen():
        for s in srcs:
            if isinstance(s, tuple): yield from _iter_csv_sources(s[1], s[0])
            else: yield from _iter_csv_sources(s, str(s))
    return build_dataset(gen(), **kw)


# ----------------------------------------------------------------------------- helpers
def band_median(x, S, lo, hi):
    k = (x >= lo) & (x <= hi)
    return np.median(S[:, k], 1)


def band_area_linear_bg(x, S, lo, hi, edge=8.0):
    """Area of a band above a straight line joining the mean levels at both band edges."""
    k = (x >= lo) & (x <= hi)
    kl = (x >= lo - edge) & (x < lo + 1e-9) if np.any((x >= lo - edge) & (x < lo)) else (x >= lo) & (x <= lo + edge)
    kr = (x > hi - 1e-9) & (x <= hi + edge) if np.any((x > hi) & (x <= hi + edge)) else (x <= hi) & (x >= hi - edge)
    yl, yr = S[:, kl].mean(1), S[:, kr].mean(1)
    xl, xr = x[kl].mean(), x[kr].mean()
    xb = x[k]
    base = yl[:, None] + (yr - yl)[:, None] * (xb - xl)[None, :] / (xr - xl)
    dx = np.gradient(xb)
    return ((S[:, k] - base) * dx).sum(1)


def bin_time(M, S, rule="30min", mask=None, how="median"):
    """Time-bin acquisitions. Returns (times, spectra, n per bin)."""
    m = M if mask is None else M[mask]
    if len(m) == 0: return pd.DatetimeIndex([]), np.empty((0, S.shape[1])), np.array([])
    g = m.Date.dt.floor(rule)
    T, out, n = [], [], []
    for t, idx in m.groupby(g).groups.items():
        blk = S[idx]
        out.append(np.median(blk, 0) if how == "median" else blk.mean(0)); T.append(t); n.append(len(idx))
    return pd.DatetimeIndex(T), np.array(out), np.array(n)


def legendre_baseline(x, y, order=8, lo=350, hi=3500):
    k = (x >= lo) & (x <= hi)
    u = 2 * (x[k] - x[k].min()) / (x[k].max() - x[k].min()) - 1
    V = np.polynomial.legendre.legvander(u, order)
    coef, *_ = np.linalg.lstsq(V, y[..., k].T, rcond=None)
    out = np.full_like(y, np.nan, dtype=float)
    out[..., k] = y[..., k] - (V @ coef).T
    return out


def als_baseline(y, lam=1e5, p=0.01, niter=10):
    """Asymmetric least squares baseline (Eilers). y 1-D."""
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2))
    DD = lam * D.dot(D.T)
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        z = spsolve((W + DD).tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def preprocess(x, Y, lo=400, hi=1800, baseline="als", order=8, lam=1e5, p=0.01,
               norm="none", deriv=0, smooth=0):
    """Crop, remove the broad background, optional normalisation / derivative.
    Returns (xc, Yp)."""
    from scipy.signal import savgol_filter
    k = (x >= lo) & (x <= hi)
    xc, Yc = x[k], np.atleast_2d(Y)[:, k].astype(float)
    if baseline == "als":
        Yc = np.array([y - als_baseline(y, lam, p) for y in Yc])
    elif baseline == "legendre":
        u = 2 * (xc - xc.min()) / (xc.max() - xc.min()) - 1
        V = np.polynomial.legendre.legvander(u, order)
        coef, *_ = np.linalg.lstsq(V, Yc.T, rcond=None)
        Yc = Yc - (V @ coef).T
    if smooth and smooth >= 5:
        Yc = savgol_filter(Yc, smooth | 1, 2, axis=1)
    if deriv:
        Yc = savgol_filter(Yc, max(smooth | 1, 9), 2, deriv=deriv, axis=1)
    if norm == "snv":
        Yc = (Yc - Yc.mean(1, keepdims=True)) / (Yc.std(1, keepdims=True) + 1e-12)
    elif norm == "area":
        Yc = Yc / (np.abs(Yc).sum(1, keepdims=True) + 1e-12) * Yc.shape[1]
    return xc, Yc


# ----------------------------------------------------------------------------- events
def detect_steps(t, v, window=6, thr_pct=8.0):
    """Steps in a level time series: relative change between the medians of the
    `window` points before and after each point. Returns DataFrame of steps > thr_pct."""
    v = pd.Series(np.asarray(v, float), index=pd.DatetimeIndex(t))
    before = v.rolling(window, min_periods=max(2, window // 2)).median()
    after = v[::-1].rolling(window, min_periods=max(2, window // 2)).median()[::-1]
    rel = 100 * (after.shift(-1) - before) / before
    cand = rel[rel.abs() > thr_pct]
    steps, last = [], None
    for ti, r in cand.items():
        if last is not None and (ti - last) < pd.Timedelta(hours=1) and abs(r) <= abs(steps[-1]["change_pct"]):
            continue
        if last is not None and (ti - last) < pd.Timedelta(hours=1): steps.pop()
        steps.append(dict(time=ti, change_pct=round(float(r), 1),
                          before=round(float(before[ti]), 1), after=round(float(after.shift(-1)[ti]), 1)))
        last = ti
    return pd.DataFrame(steps)


# ----------------------------------------------------------------------------- stability
def stability(x, S, t, lo=400, hi=3000, peak=None):
    """Spread, drift, PCA and laser shift for a block of acquisitions (same conditions)."""
    k = (x >= lo) & (x <= hi)
    tot = S[:, k].sum(1)
    hours = (pd.DatetimeIndex(t) - pd.DatetimeIndex(t)[0]).total_seconds() / 3600
    res = dict(n=len(S), mean_total=float(tot.mean()), cv_total_pct=float(100 * tot.std() / tot.mean()))
    if len(S) > 2 and hours.max() > 0:
        sl = np.polyfit(hours, tot, 1)[0]
        res["drift_pct_per_h"] = float(100 * sl / tot.mean())
        res["detrended_cv_pct"] = float(100 * np.std(tot - np.polyval(np.polyfit(hours, tot, 1), hours)) / tot.mean())
    mean = S.mean(0)
    res["cv_per_pixel"] = 100 * S.std(0) / np.where(np.abs(mean) > 1e-9, mean, np.nan)
    # shot-noise reference: sqrt(counts)/counts with counts = c/s * t is not known here → skip
    A = S[:, k] - S[:, k].mean(0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    ev = s ** 2 / (s ** 2).sum()
    res["pca_explained"] = ev[:5]
    res["pca_scores"] = U[:, :3] * s[:3]
    res["pca_loadings"] = (x[k], Vt[:3])
    res["total"] = tot; res["hours"] = np.asarray(hours)
    if peak is not None:
        res["shift_cm"] = peak_shift(x, S, *peak)
    return res


def peak_shift(x, S, lo, hi, up=20):
    """Sub-pixel shift (cm-1) of a peak window vs the block's first spectrum
    (cross-correlation on an upsampled grid, after removing a linear background)."""
    k = (x >= lo) & (x <= hi)
    xs = x[k]; xf = np.linspace(xs[0], xs[-1], len(xs) * up)
    def prep(y):
        y = y[k]; y = y - np.linspace(y[0], y[-1], len(y))
        return np.interp(xf, xs, y)
    ref = prep(S[0]); dxf = xf[1] - xf[0]
    out = []
    for y in S:
        f = prep(y)
        c = np.correlate(f - f.mean(), ref - ref.mean(), "full")
        i = np.argmax(c)
        if 0 < i < len(c) - 1:
            d = 0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1])
        else: d = 0
        out.append((i + d - (len(ref) - 1)) * dxf)
    return np.array(out)


# ----------------------------------------------------------------------------- references
def read_reference(raw: bytes, sheet=None, tz="Europe/Paris"):
    """Read reference values (offline analyser) from an xlsx/csv. Finds the header row
    automatically. Returns DataFrame with 'time' (UTC) and numeric analyte columns."""
    if raw[:2] == b"PK":
        xl = pd.ExcelFile(io.BytesIO(raw), engine="openpyxl")
        sheets = [sheet] if sheet else xl.sheet_names
        best = None
        for sh in sheets:
            df0 = xl.parse(sh, header=None)
            for i in range(min(15, len(df0))):
                row = [str(v) for v in df0.iloc[i].tolist()]
                if any(re.search(r"date|time", v, re.I) for v in row) and any(re.search(r"gluc", v, re.I) for v in row):
                    df = xl.parse(sh, header=i)
                    if best is None or len(df) > len(best[1]): best = (sh, df)
                    break
        if best is None: raise ValueError("No sheet with a date/time and a glucose column found.")
        sh, df = best
    else:
        df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python"); sh = "csv"
    df.columns = [str(c).strip() for c in df.columns]
    utc_col = [c for c in df.columns if re.search(r"date.*time.*utc|utc", c, re.I)]
    tcol = [c for c in df.columns if re.search(r"date\s*[&_ -]?\s*time|datetime|timestamp", c, re.I)
            and c not in utc_col]
    t_utc = None
    if tcol:
        t = df[tcol[0]].map(_parse_any_time)
    elif utc_col:
        t_utc = pd.to_datetime(df[utc_col[0]], utc=True, errors="coerce")
        t = t_utc.dt.tz_convert(tz).dt.tz_localize(None)
    else:
        dc = [c for c in df.columns if re.search(r"date", c, re.I)][0]
        tc = [c for c in df.columns if re.search(r"time", c, re.I) and c != dc][0]
        t = (df[dc].astype(str).str.slice(0, 10) + " " + df[tc].astype(str)).map(_parse_any_time)
    # tz-aware entries (e.g. '...+01:00') → local wall time
    t = t.map(lambda v: v.tz_convert(tz).tz_localize(None) if isinstance(v, pd.Timestamp) and v.tzinfo else v)
    # ambiguous text dates (12/4/2026 = 4 Dec or 12 Apr?): pick the reading that keeps the
    # sampling times in order and closest to the previous sample
    if tcol:
        raw_t = df[tcol[0]].tolist(); fixed, prev = [], None
        for v, p in zip(raw_t, t.tolist()):
            if isinstance(v, str) and re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}", v.strip()) and pd.notna(p):
                try: alt = pd.to_datetime(v.strip(), format="mixed", dayfirst=False)
                except Exception: alt = p
                cands = [c for c in (p, alt) if pd.notna(c)]
                if prev is not None:
                    ok = [c for c in cands if c >= prev] or cands
                    p = min(ok, key=lambda c: abs((c - prev).total_seconds()))
                else:
                    anchor = [q for w, q in zip(raw_t, t.tolist()) if pd.notna(q) and not (
                        isinstance(w, str) and re.match(r"^(\d{1,2})/(\d{1,2})/", w.strip())
                        and all(int(g) <= 12 for g in re.match(r"^(\d{1,2})/(\d{1,2})/", w.strip()).groups()))]
                    if anchor: p = min(cands, key=lambda c: abs((c - min(anchor)).total_seconds()))
            fixed.append(p)
            if pd.notna(p): prev = p
        t = pd.Series(fixed, index=df.index)
    out = pd.DataFrame({"time_local": t})
    ren = {}
    for c in df.columns:
        lc = c.lower()
        if re.search(r"gluc", lc): ren[c] = "glucose_gL"
        elif re.search(r"lact", lc): ren[c] = "lactate_gL"
        elif re.search(r"^gln|glutamine", lc): ren[c] = "glutamine"
        elif re.search(r"^glu[ _](\(|mm)|glutamate", lc): ren[c] = "glutamate"
        elif re.search(r"antifoam", lc): ren[c] = "antifoam"
        elif re.search(r"viable[ _]cells|viable cell density", lc): ren[c] = "viable_cells"
        elif re.search(r"total[ _]cells", lc): ren[c] = "total_cells"
        elif re.search(r"viability", lc): ren[c] = "viability_pct"
        elif re.search(r"osmol", lc): ren[c] = "osmolality"
        elif re.search(r"^ph$", lc): ren[c] = "pH"
        elif re.search(r"ammon", lc): ren[c] = "ammonium_mM"
        elif re.search(r"after_feed", lc): ren[c] = "after_feed"
    for c, n in ren.items():
        out[n] = pd.to_numeric(df[c], errors="coerce")
    label = [c for c in df.columns if re.search(r"spactacles|spectacles|sample name|^label$|^unnamed: 0$", c, re.I)]
    out["label"] = df[label[0]].astype(str).replace("nan", "") if label else ""
    out = out[out.time_local.notna()].reset_index(drop=True)
    out["time_local"] = pd.to_datetime(out.time_local)
    out["time"] = pd.DatetimeIndex(out.time_local).tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
    out.attrs["sheet"] = sh
    return out


def _parse_any_time(v):
    """Excel datetimes stay as they are; text is read day-first (13/12/2026 11:42)."""
    if isinstance(v, (pd.Timestamp,)) or hasattr(v, "year"):
        return pd.Timestamp(v)
    if v is None or (isinstance(v, float) and np.isnan(v)): return pd.NaT
    s = str(v).strip()
    if not s or s.lower() in ("nan", "nat"): return pd.NaT
    try:
        if re.match(r"^\d{4}-\d{1,2}-\d{1,2}", s):           # ISO: year first, never day-first
            return pd.Timestamp(s)
        return pd.to_datetime(s, dayfirst=True)
    except Exception: return pd.NaT


def feed_events(ref, col="glucose_gL", min_jump=1.0):
    """Feeds = glucose rises between consecutive reference samples."""
    r = ref.dropna(subset=[col]).sort_values("time")
    d = r[col].diff()
    ev = r[d > min_jump][["time", col]].copy()
    ev["jump"] = d[d > min_jump].values
    return ev


# ----------------------------------------------------------------------------- calibration
def match_reference(times, X, ref, col, window_min=15, lag_min=0):
    """For each reference sample, the median spectrum of the bins within ±window of
    (sampling time + lag). Returns (Xr, y, ref rows used)."""
    T = pd.DatetimeIndex(times)
    Xr, y, used = [], [], []
    for i, r in ref.dropna(subset=[col]).iterrows():
        t0 = r.time + pd.Timedelta(minutes=lag_min)
        k = np.abs((T - t0).total_seconds()) <= window_min * 60
        if k.sum() == 0: continue
        Xr.append(np.median(X[k], 0)); y.append(r[col]); used.append(i)
    return np.array(Xr), np.array(y), ref.loc[used]


def fit_predict(Xtr, ytr, Xte, model="pls", ncomp=3, uni_idx=None):
    if model == "univariate":
        a = Xtr[:, uni_idx] if Xtr.ndim > 1 else Xtr
        b = Xte[:, uni_idx] if Xte.ndim > 1 else Xte
        if len(a) < 2: return np.full(len(b), np.nan), None
        c = np.polyfit(a, ytr, 1)
        return np.polyval(c, b), c
    from sklearn.cross_decomposition import PLSRegression
    nc = int(max(1, min(ncomp, len(Xtr) - 1, Xtr.shape[1])))
    if len(Xtr) < 2: return np.full(len(Xte), np.nan), None
    m = PLSRegression(n_components=nc, scale=False).fit(Xtr, ytr)
    return m.predict(Xte).ravel(), m


def calibrate(Xr, y, Xall, mode="loo", model="pls", ncomp=3, n_train=5, uni_idx=None):
    """mode: 'loo'  — leave-one-out on all references, final model on all;
             'first' — train on the first n_train references, predict the rest;
             'rolling' — prospective recalibration: each reference is predicted with a
                         model trained on all earlier ones (needs ≥2 earlier).
    Returns dict with predictions at references, full trace, rmse."""
    n = len(y); pred_ref = np.full(n, np.nan); trace = None
    if mode == "loo":
        for i in range(n):
            tr = np.arange(n) != i
            pred_ref[i] = fit_predict(Xr[tr], y[tr], Xr[i:i + 1], model, ncomp, uni_idx)[0][0]
        trace, mdl = fit_predict(Xr, y, Xall, model, ncomp, uni_idx)
        test = np.ones(n, bool)
    elif mode == "first":
        tr = np.arange(n) < n_train
        p, mdl = fit_predict(Xr[tr], y[tr], Xr, model, ncomp, uni_idx)
        pred_ref = p; trace = fit_predict(Xr[tr], y[tr], Xall, model, ncomp, uni_idx)[0]
        test = ~tr
    else:
        for i in range(2, n):
            pred_ref[i] = fit_predict(Xr[:i], y[:i], Xr[i:i + 1], model, ncomp, uni_idx)[0][0]
        trace, mdl = fit_predict(Xr, y, Xall, model, ncomp, uni_idx)
        test = np.arange(n) >= 2
    ok = test & ~np.isnan(pred_ref)
    rmse = float(np.sqrt(np.mean((pred_ref[ok] - y[ok]) ** 2))) if ok.any() else np.nan
    r2 = float(1 - np.sum((pred_ref[ok] - y[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)) if ok.sum() > 2 else np.nan
    return dict(pred_ref=pred_ref, test=test, trace=trace, rmse=rmse, r2=r2, model=mdl)


def bias_recalibrated_trace(times, trace, ref_times, ref_pred, ref_y):
    """One-point (bias) recalibration: after each reference, shift the trace by the last
    observed error (reference − prediction)."""
    T = pd.DatetimeIndex(times); out = np.array(trace, float).copy()
    order = np.argsort(pd.DatetimeIndex(ref_times).values)
    rt = pd.DatetimeIndex(ref_times)[order]; err = (np.asarray(ref_y) - np.asarray(ref_pred))[order]
    for j, t0 in enumerate(rt):
        t1 = rt[j + 1] if j + 1 < len(rt) else T.max() + pd.Timedelta(seconds=1)
        k = (T >= t0) & (T < t1)
        if not np.isnan(err[j]): out[k] = trace[k] + err[j]
    return out


def file_hash(raw: bytes):
    return hashlib.md5(raw).hexdigest()
