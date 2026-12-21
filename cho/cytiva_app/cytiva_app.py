"""
cytiva_app.py — Topic 06 (Cytiva CHO trial). Browser UI for the Cytiva Raman analyses.

Purpose : upload a zip with all the takes (dataset_<date>_raman_<PROBE>.csv files, any
          number of zips/subfolders, several export days merged and de-duplicated) plus the
          optional reference workbook, then: data check (integration time, outliers,
          saturation), spectra over time, background/hump tracking with feed/antifoam events
          and step detection, stability, and glucose/lactate tracking (univariate band or PLS,
          LOO / first-N / rolling recalibration, bias recalibration). Every table and figure
          can be downloaded.
Inputs  : zip(s) or a local folder/zip path; optional reference .xlsx/.csv
          (the "Cytiva data" sheet: Date & Time, Gluc (g/L), Lactate (g/L), Antifoam ...).
Outputs : interactive plots, CSV downloads.
Deps    : streamlit, plotly, numpy, pandas, scipy, scikit-learn, openpyxl  (+ cytiva_core.py)
Date    : 2026-12-19
Run     : pip install -r requirements.txt
          streamlit run cytiva_app.py --server.maxUploadSize 5000
"""
import io, os, hashlib
import numpy as np, pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import cytiva_core as cc

# Started with "python cytiva_app.py"? Relaunch it through Streamlit (st.stop() and the UI need it).
if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        import sys, subprocess
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__),
                                  "--server.maxUploadSize", "5000"] + sys.argv[1:]))

st.set_page_config(page_title="Cytiva Raman analysis", layout="wide")
TZ_DEFAULT = "Europe/Paris"


# ----------------------------------------------------------------------------- caching
def _key(name, raw):
    h = hashlib.md5(); h.update(raw[:2_000_000]); h.update(raw[-2_000_000:]); h.update(str(len(raw)).encode())
    return f"{name}:{h.hexdigest()}"


@st.cache_resource(show_spinner="Reading and cleaning the spectra…", max_entries=3)
def load_dataset(keys, _blobs, paths, dark_offset, dark_slope, tint_mode, cosmic_k):
    srcs = list(zip(keys, _blobs)) + [p for p in paths]
    return cc.load_any(*[(k.split(":")[0], b) for k, b in zip(keys, _blobs)], *paths,
                       dark_offset=dark_offset, dark_slope=dark_slope,
                       tint_mode=tint_mode, cosmic_k=cosmic_k)


@st.cache_data(show_spinner=False)
def load_reference(raw, tz):
    return cc.read_reference(raw, tz=tz)


@st.cache_data(show_spinner="Binning…", max_entries=20)
def binned(_probe, pkey, rule, kinds, drop_outliers):
    m = _probe.M.kind.isin(kinds)
    if drop_outliers: m &= ~_probe.M.cosmic
    T, B, n = cc.bin_time(_probe.M, _probe.S, rule, mask=m.values)
    return T, B, n


@st.cache_data(show_spinner="Removing the background…", max_entries=20)
def preprocessed(_B, bkey, x, lo, hi, baseline, order, lam, p, norm, deriv, smooth):
    return cc.preprocess(x, _B, lo, hi, baseline, order, lam, p, norm, deriv, smooth)


def dl(df, name, label="Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode(), file_name=name, mime="text/csv",
                       key=f"dl_{name}_{label}")


def _ts(v):
    t = pd.Timestamp(v)
    return t.tz_localize(tz) if t.tzinfo is None else t.tz_convert(tz)


def local(t, tz):
    return pd.DatetimeIndex(t).tz_convert(tz)


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Cytiva Raman analysis")
st.sidebar.caption("Topic 06 · InSpek")
st.sidebar.subheader("1. Spectra")
ups = st.sidebar.file_uploader("Zip(s) or CSV exports with all the takes", type=["zip", "csv"],
                               accept_multiple_files=True)
path_txt = st.sidebar.text_input("…or a local folder / zip path (faster for GB of data)", "")
st.sidebar.subheader("2. Reference values (optional)")
ref_up = st.sidebar.file_uploader("Reference workbook (.xlsx / .csv)", type=["xlsx", "csv"])
ref_path = st.sidebar.text_input("…or a local path to it", "")
with st.sidebar.expander("Settings", expanded=False):
    tz = st.text_input("Local time zone (reference times and plots)", TZ_DEFAULT)
    tint_mode = st.selectbox("Integration time", ["auto", "metadata", "dark"], index=0,
                             help="auto: exported value or the value in the series name, whichever "
                                  "matches the dark level; otherwise the dark level decides.")
    c1, c2 = st.columns(2)
    dark_offset = c1.number_input("Dark offset (counts)", value=cc.DARK_OFFSET)
    dark_slope = c2.number_input("Dark slope (counts/s)", value=cc.DARK_SLOPE)
    cosmic_k = st.number_input("Outlier threshold (robust z)", value=12.0, min_value=4.0)
    drop_outliers = st.checkbox("Leave out flagged acquisitions (cosmic rays, spikes)", True)

blobs = [(u.name, u.getvalue()) for u in (ups or [])]
paths = [p.strip() for p in path_txt.split(";") if p.strip()]
for p in paths:
    if not os.path.exists(p): st.sidebar.error(f"Not found: {p}")
paths = [p for p in paths if os.path.exists(p)]

if not blobs and not paths:
    st.title("Cytiva Raman analysis")
    st.info("Upload a zip with all the takes (left), or give a local path. "
            "Several export days can be mixed: repeated acquisitions are removed. "
            "Add the reference workbook to get glucose/lactate tracking and feed events.")
    st.markdown("""
**What the app does**
- **Data check**: merges exports per probe, dark-subtracts each series, checks the integration time
  against the dark level and the series name, flags spikes and saturated pixels.
- **Spectra over time**: time-binned spectra coloured by time.
- **Background (hump)**: band levels over time, saturation, feed and antifoam events, detected steps,
  before/after ratio (e.g. cleaning).
- **Stability**: spread, drift, per-pixel CV, PCA, peak shift for any block of acquisitions (e.g. IPA).
- **Glucose tracking**: background removal, univariate band or PLS against reference values,
  leave-one-out / first-N / rolling recalibration and bias recalibration.
""")
    st.stop()

keys = tuple(_key(n, b) for n, b in blobs)
ds = load_dataset(keys, [b for _, b in blobs], tuple(paths), dark_offset, dark_slope, tint_mode, cosmic_k)
if not ds.probes:
    st.error("No InSpek dataset CSV found (needs Series, Date and measurement_type columns). "
             f"Skipped: {ds.skipped}")
    st.stop()

ref = None
ref_raw = ref_up.getvalue() if ref_up is not None else (open(ref_path.strip(), "rb").read() if ref_path.strip() and os.path.isfile(ref_path.strip()) else None)
if ref_raw is not None:
    try:
        ref = load_reference(ref_raw, tz)
    except Exception as e:
        st.sidebar.error(f"Reference file not read: {e}")

probes = list(ds.probes)
kinds_all = sorted(set().union(*[set(p.M.kind) for p in ds.probes.values()]))

tabs = st.tabs(["Data check", "Spectra over time", "Background (hump)", "Stability", "Glucose tracking"])


def add_events(fig, row=None, col=None, show_feeds=True, show_af=True, steps=None, legend=False):
    kw = dict(row=row, col=col) if row else {}
    if ref is not None and show_feeds and "glucose_gL" in ref:
        for _, e in cc.feed_events(ref).iterrows():
            fig.add_vline(x=local([e.time], tz)[0], line=dict(color="#2b8a3e", width=1, dash="dot"), **kw)
    if ref is not None and show_af and "antifoam" in ref:
        for _, e in ref[ref.antifoam.fillna(0) > 0].iterrows():
            fig.add_vline(x=local([e.time], tz)[0], line=dict(color="#c92a2a", width=1, dash="dash"), **kw)
    if steps is not None and len(steps):
        for _, s in steps.iterrows():
            fig.add_vline(x=local([s.time], tz)[0], line=dict(color="#868e96", width=1), **kw)
    if legend and ref is not None:
        if show_feeds and "glucose_gL" in ref:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="feed (glucose rise in reference)",
                                     line=dict(color="#2b8a3e", width=1, dash="dot")))
        if show_af and "antifoam" in ref:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="antifoam addition",
                                     line=dict(color="#c92a2a", width=1, dash="dash")))


# ============================================================================= Data check
with tabs[0]:
    st.subheader("What was loaded")
    sm = ds.summary().copy()
    for c in ("start", "end"):
        if c in sm: sm[c] = local(sm[c], tz).strftime("%d %b %Y %H:%M")
    st.dataframe(sm, width="stretch", hide_index=True)
    with st.expander(f"Files read ({len(ds.files)}), skipped ({len(ds.skipped)})"):
        st.write(ds.files); st.write(ds.skipped)
    pr = st.selectbox("Probe", probes, key="dc_probe")
    ser = ds.probes[pr].series.copy()
    flagged = ser[ser.tint_flag]
    if len(flagged):
        st.warning(f"{len(flagged)} series have an exported integration time that does not match "
                   "their dark level / name. The value in **tint_used** is applied.")
        st.dataframe(flagged[["Series", "kind", "n", "tint_exported", "tint_name", "tint_from_dark", "tint_used"]],
                     width="stretch", hide_index=True)
    sat = ser[ser.max_saturated_px > 0]
    if len(sat):
        st.warning(f"{len(sat)} series have saturated pixels (max {sat.max_saturated_px.max()} px). "
                   "Bands in the saturated range are clipped: use a shorter integration time.")
    st.caption("All series")
    ser_show = ser.copy()
    for c in ("start", "end"): ser_show[c] = local(ser_show[c], tz).strftime("%d %b %H:%M")
    st.dataframe(ser_show, width="stretch", hide_index=True, height=300)
    dl(ser, f"{pr}_series.csv")
    if ref is not None:
        st.subheader(f"Reference values (sheet: {ref.attrs.get('sheet')})")
        st.caption("Times read as local time; check the dates (Excel dates and day-first text are both handled).")
        rr = ref.copy(); rr["time_local"] = rr.time_local.dt.strftime("%d %b %Y %H:%M")
        st.dataframe(rr.drop(columns=["time"]), width="stretch", hide_index=True)
        if "glucose_gL" in ref:
            fe = cc.feed_events(ref)
            st.caption(f"Feeds detected from glucose rises: {len(fe)}")

# ============================================================================= Spectra over time
with tabs[1]:
    c1, c2, c3, c4 = st.columns([1, 2, 1, 1])
    sel_p = c1.multiselect("Probes", probes, default=probes, key="sp_p")
    sel_k = c2.multiselect("Measurement kinds", kinds_all, default=[k for k in kinds_all if k == "culture"] or kinds_all, key="sp_k")
    rule = c3.selectbox("One line per", ["30min", "1h", "3h", "6h", "12h", "1D"], index=2, key="sp_rule")
    ymode = c4.selectbox("Scale", ["counts/s", "normalised to a band"], key="sp_y")
    nb = None
    if ymode != "counts/s":
        nb = st.slider("Normalisation band (cm⁻¹)", 300, 3500, (1000, 1300), key="sp_nb")
    cols = st.columns(max(1, len(sel_p)))
    for ax, p in zip(cols, sel_p):
        P = ds.probes[p]
        T, B, n = binned(P, p + str(len(P.M)), rule, tuple(sel_k), drop_outliers)
        if len(T) == 0:
            ax.info(f"{p}: nothing for these kinds."); continue
        if nb: B = B / cc.band_median(P.x, B, *nb)[:, None]
        Tl = local(T, tz)
        cmap = px.colors.sample_colorscale("Blues", list(np.linspace(0.3, 1, len(T))))
        fig = go.Figure()
        for i in range(len(T)):
            fig.add_trace(go.Scattergl(x=P.x, y=B[i], mode="lines", line=dict(color=cmap[i], width=1),
                                       name=Tl[i].strftime("%d %b %H:%M"), showlegend=False,
                                       hovertemplate=f"{Tl[i]:%d %b %H:%M}<br>%{{x:.0f}} cm⁻¹: %{{y:.0f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False,
                                 marker=dict(colorscale=[[0, cmap[0]], [1, cmap[-1]]], cmin=0, cmax=1, color=[0],
                                             colorbar=dict(title="time", tickvals=[0, 1],
                                                           ticktext=[Tl[0].strftime("%d %b"), Tl[-1].strftime("%d %b")]))))
        fig.update_layout(title=f"{p}: {len(T)} lines, darker = later", height=520,
                          xaxis_title="Raman shift (cm⁻¹)", yaxis_title="counts/s" if not nb else "normalised",
                          margin=dict(l=10, r=10, t=40, b=10))
        ax.plotly_chart(fig, width="stretch")
        out = pd.DataFrame(B.T, columns=Tl.strftime("%Y-%m-%d %H:%M")); out.insert(0, "raman_shift", P.x)
        with ax: dl(out, f"{p}_spectra_{rule}.csv")

# ============================================================================= Background
with tabs[2]:
    st.caption("Median level (counts/s) in bands away from strong peaks. Green dotted = feeds (glucose rise in the "
               "reference sheet), red dashed = antifoam addition, grey = steps found in the data.")
    bands_df = st.data_editor(pd.DataFrame({"band": ["550–700", "1000–1300", "1500–1650", "2300–2600"],
                                            "lo": [550, 1000, 1500, 2300], "hi": [700, 1300, 1650, 2600]}),
                              num_rows="dynamic", key="bands", hide_index=True)
    c1, c2, c3, c4 = st.columns(4)
    bk = c1.multiselect("Kinds", kinds_all, default=kinds_all, key="bg_k")
    brule = c2.selectbox("Bin", ["raw", "10min", "30min", "1h"], index=2, key="bg_rule")
    step_thr = c3.number_input("Step threshold (%)", value=5.0, key="bg_thr")
    step_band = c4.selectbox("Band for step detection", bands_df.band.tolist(), index=min(2, len(bands_df) - 1))
    levels = []
    fig = make_subplots(rows=len(probes), cols=1, shared_xaxes=True, subplot_titles=probes, vertical_spacing=0.06)
    allsteps = []
    for r, p in enumerate(probes, 1):
        P = ds.probes[p]
        m = P.M.kind.isin(bk) & (~P.M.cosmic if drop_outliers else True)
        if brule == "raw":
            T, B = P.M.Date[m], P.S[m.values]; kind = P.M.kind[m].values
        else:
            T, B, _ = binned(P, p + str(len(P.M)), brule, tuple(bk), drop_outliers); kind = None
        if len(T) == 0: continue
        Tl = local(T, tz)
        df = pd.DataFrame({"probe": p, "time_local": Tl})
        for i, b in enumerate(bands_df.itertuples()):
            v = cc.band_median(P.x, B, b.lo, b.hi); df[b.band] = v
            fig.add_trace(go.Scattergl(x=Tl, y=v, mode="markers" if brule == "raw" else "lines+markers",
                                       marker=dict(size=3, color=px.colors.qualitative.Safe[i % 10]),
                                       line=dict(width=1, color=px.colors.qualitative.Safe[i % 10]),
                                       name=f"{b.band} cm⁻¹", legendgroup=b.band, showlegend=(r == 1)), row=r, col=1)
        sel = bands_df[bands_df.band == step_band].iloc[0]
        cul = P.M.kind.isin(["culture"]) & (~P.M.cosmic if drop_outliers else True)
        Tc, Bc, _ = binned(P, p + str(len(P.M)), "30min", ("culture",), drop_outliers)
        if len(Tc) > 6:
            stp = cc.detect_steps(Tc, cc.band_median(P.x, Bc, sel.lo, sel.hi), window=4, thr_pct=step_thr)
            if len(stp):
                stp.insert(0, "probe", p); allsteps.append(stp)
                add_events(fig, row=r, col=1, steps=stp)
            else:
                add_events(fig, row=r, col=1)
        levels.append(df)
        fig.update_yaxes(title_text="counts/s", row=r, col=1)
    fig.update_layout(height=330 * len(probes), margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    if levels: dl(pd.concat(levels), "band_levels.csv", "Download band levels")
    st.markdown("**Steps found in the culture data** (30-min medians, 2 h before vs 2 h after)")
    if allsteps:
        S_ = pd.concat(allsteps); S_["time"] = local(S_.time, tz).strftime("%d %b %H:%M")
        if ref is not None and "glucose_gL" in ref:
            fe = cc.feed_events(ref)
            near = []
            for t in pd.concat(allsteps).time:
                d = (fe.time - t).abs().min() if len(fe) else pd.NaT
                near.append(round(d.total_seconds() / 3600, 1) if pd.notna(d) else np.nan)
            S_["hours_to_nearest_feed"] = near
        st.dataframe(S_, width="stretch", hide_index=True)
    else:
        st.write("None above the threshold.")

    st.markdown("**Saturation** (pixels at 65535 per acquisition)")
    fs = go.Figure()
    for p in probes:
        P = ds.probes[p]
        if P.M.nsat.max() == 0: continue
        fs.add_trace(go.Scattergl(x=local(P.M.Date, tz), y=P.M.nsat, mode="markers", marker=dict(size=3), name=p))
    if len(fs.data):
        fs.update_layout(height=260, yaxis_title="saturated pixels", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fs, width="stretch")
    else:
        st.write("No saturated pixels.")

    st.markdown("**Before / after ratio** (e.g. a cleaning): median level in two time windows")
    c1, c2, c3 = st.columns(3)
    rp = c1.selectbox("Probe", probes, key="ba_p")
    P = ds.probes[rp]; Tl = local(P.M.Date, tz)
    tmin, tmax = Tl.min().to_pydatetime(), Tl.max().to_pydatetime()
    w1 = c2.slider("Window A", min_value=tmin, max_value=tmax, value=(tmin, tmin + (tmax - tmin) / 10), format="DD MMM HH:mm", key="ba_w1")
    w2 = c3.slider("Window B", min_value=tmin, max_value=tmax, value=(tmax - (tmax - tmin) / 10, tmax), format="DD MMM HH:mm", key="ba_w2")
    ka = st.multiselect("Kinds in the windows", kinds_all, default=["culture"] if "culture" in kinds_all else kinds_all, key="ba_k")
    ok = P.M.kind.isin(ka).values & ((~P.M.cosmic).values if drop_outliers else True)
    A = ok & (Tl >= _ts(w1[0])) & (Tl <= _ts(w1[1]))
    Bm = ok & (Tl >= _ts(w2[0])) & (Tl <= _ts(w2[1]))
    if A.sum() and Bm.sum():
        sa, sb = np.median(P.S[A], 0), np.median(P.S[Bm], 0)
        rows = [dict(band=b.band, A=round(float(np.median(sa[(P.x >= b.lo) & (P.x <= b.hi)])), 1),
                     B=round(float(np.median(sb[(P.x >= b.lo) & (P.x <= b.hi)])), 1)) for b in bands_df.itertuples()]
        rt = pd.DataFrame(rows); rt["B/A"] = (rt.B / rt.A).round(3); rt["change %"] = (100 * (rt.B / rt.A - 1)).round(1)
        st.dataframe(rt, hide_index=True)
        fr = go.Figure()
        fr.add_trace(go.Scatter(x=P.x, y=sa, name=f"A ({A.sum()} acq.)"))
        fr.add_trace(go.Scatter(x=P.x, y=sb, name=f"B ({Bm.sum()} acq.)"))
        fr.add_trace(go.Scatter(x=P.x, y=sa - sb, name="A − B", line=dict(dash="dot")))
        fr.update_layout(height=380, xaxis_title="Raman shift (cm⁻¹)", yaxis_title="counts/s", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fr, width="stretch")
    else:
        st.write("No acquisitions in one of the windows.")

# ============================================================================= Stability
with tabs[3]:
    st.caption("Pick a block measured under the same conditions (a series, several series, or a time window).")
    c1, c2 = st.columns([1, 3])
    sp = c1.selectbox("Probe", probes, key="st_p")
    P = ds.probes[sp]
    how = c1.radio("Select by", ["series", "time window"], key="st_how")
    if how == "series":
        opts = P.series.Series.tolist()
        default = [s for s in opts if "IPA" in s.upper()][:1] or opts[:1]
        ss = c2.multiselect("Series", opts, default=default, key="st_s")
        msk = P.M.Series.isin(ss).values
    else:
        Tl = local(P.M.Date, tz); tmin, tmax = Tl.min().to_pydatetime(), Tl.max().to_pydatetime()
        w = c2.slider("Window", min_value=tmin, max_value=tmax, value=(tmin, tmin + (tmax - tmin) / 20), format="DD MMM HH:mm", key="st_w")
        sk = c2.multiselect("Kinds", kinds_all, default=["culture"] if "culture" in kinds_all else kinds_all, key="st_k")
        msk = P.M.kind.isin(sk).values & (Tl >= _ts(w[0])) & (Tl <= _ts(w[1]))
    if drop_outliers: msk = msk & ~P.M.cosmic.values
    c3, c4, c5 = st.columns(3)
    rng = c3.slider("Range for totals and PCA (cm⁻¹)", 250, 3600, (400, 3000), key="st_r")
    do_shift = c4.checkbox("Peak shift", True, key="st_sh")
    pk = c5.slider("Peak window (cm⁻¹) — IPA 819, water-free bands…", 250, 3600, (790, 850), key="st_pk")
    if msk.sum() < 3:
        st.info("Select at least 3 acquisitions.")
    else:
        S_ = P.S[msk]; t_ = P.M.Date[msk]
        res = cc.stability(P.x, S_, t_, *rng, peak=pk if do_shift else None)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Acquisitions", res["n"])
        m2.metric("CV of total (%)", f"{res['cv_total_pct']:.2f}")
        m3.metric("Drift (%/h)", f"{res.get('drift_pct_per_h', np.nan):.2f}")
        m4.metric("CV after detrend (%)", f"{res.get('detrended_cv_pct', np.nan):.2f}")
        if do_shift: m5.metric("Peak shift spread, robust SD (cm⁻¹)", f"{1.4826*np.median(np.abs(res['shift_cm']-np.median(res['shift_cm']))):.3f}")
        f = make_subplots(rows=2, cols=2, subplot_titles=["Total counts/s vs time", "CV per pixel (%)",
                                                          "PCA scores (PC1–3)", "PCA loadings"])
        tl = local(t_, tz)
        f.add_trace(go.Scatter(x=tl, y=res["total"], mode="markers+lines", marker=dict(size=4), name="total"), 1, 1)
        f.add_trace(go.Scatter(x=P.x, y=res["cv_per_pixel"], mode="lines", name="CV %"), 1, 2)
        for i in range(3):
            f.add_trace(go.Scatter(x=tl, y=res["pca_scores"][:, i], mode="markers", marker=dict(size=4),
                                   name=f"PC{i+1} ({100*res['pca_explained'][i]:.1f} %)"), 2, 1)
            f.add_trace(go.Scatter(x=res["pca_loadings"][0], y=res["pca_loadings"][1][i], mode="lines",
                                   name=f"PC{i+1} loading", showlegend=False), 2, 2)
        f.update_yaxes(range=[0, np.nanpercentile(res["cv_per_pixel"][(P.x > rng[0]) & (P.x < rng[1])], 99) * 1.2], row=1, col=2)
        f.update_layout(height=700, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(f, width="stretch")
        if do_shift:
            fsh = go.Figure(go.Scatter(x=tl, y=res["shift_cm"], mode="markers+lines", marker=dict(size=4)))
            fsh.update_layout(height=250, yaxis_title="shift vs first (cm⁻¹)", margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fsh, width="stretch")
        out = pd.DataFrame({"time_local": tl, "total": res["total"]})
        if do_shift: out["shift_cm"] = res["shift_cm"]
        for i in range(3): out[f"PC{i+1}"] = res["pca_scores"][:, i]
        dl(out, f"{sp}_stability.csv")

# ============================================================================= Glucose tracking
with tabs[4]:
    if ref is None:
        st.info("Upload the reference workbook (left) to calibrate. Without it you can still follow a "
                "band area over time (univariate trace below).")
    c1, c2, c3, c4 = st.columns(4)
    gp = c1.selectbox("Probe", probes, key="g_p")
    analytes = [c for c in ("glucose_gL", "lactate_gL", "glutamine", "glutamate", "ammonium_mM",
                            "viable_cells", "osmolality") if ref is not None and c in ref.columns]
    an = c2.selectbox("Analyte", analytes or ["glucose_gL"], key="g_an")
    grule = c3.selectbox("Time bin", ["10min", "30min", "1h"], index=1, key="g_rule")
    gk = c4.multiselect("Kinds", kinds_all, default=["culture"] if "culture" in kinds_all else kinds_all, key="g_k")
    with st.expander("Background removal and preprocessing", expanded=True):
        d1, d2, d3, d4, d5 = st.columns(5)
        lo, hi = d1.slider("Range (cm⁻¹)", 300, 3500, (400, 1800), key="g_rng")
        bl = d2.selectbox("Background", ["als", "legendre", "none"], key="g_bl",
                          help="als = asymmetric least squares (follows the hump under the peaks)")
        order = d3.number_input("Legendre order", 1, 20, 8, key="g_ord")
        lam = d3.select_slider("ALS smoothness λ", [1e3, 1e4, 1e5, 1e6, 1e7], value=1e5, key="g_lam")
        pp = d4.select_slider("ALS asymmetry p", [0.001, 0.005, 0.01, 0.05, 0.1], value=0.01, key="g_p_als")
        norm = d4.selectbox("Normalisation", ["none", "snv", "area"], key="g_norm")
        deriv = d5.selectbox("Derivative", [0, 1, 2], key="g_der")
        smooth = d5.number_input("Savitzky–Golay window (0 = off)", 0, 51, 0, key="g_sm")
    P = ds.probes[gp]
    T, B, nbin = binned(P, gp + str(len(P.M)), grule, tuple(gk), drop_outliers)
    if len(T) < 3:
        st.warning("Not enough data for these kinds."); st.stop()
    bkey = f"{gp}{grule}{gk}{drop_outliers}{len(P.M)}"
    xc, X = preprocessed(B, bkey, P.x, lo, hi, bl, order, lam, pp, norm, deriv, smooth)
    Tl = local(T, tz)

    e1, e2, e3 = st.columns(3)
    model = e1.radio("Model", ["univariate band", "PLS"], key="g_model")
    uband = e2.slider("Band for the univariate model / trace (cm⁻¹)", int(lo), int(hi), (1100, 1150), key="g_ub",
                      help="Glucose: 1125 (strongest), 1060, 520. Lactate: 857, 1040.")
    mode_lbl = e3.radio("Validation / recalibration", ["leave-one-out", "train on first N", "rolling (prospective)"], key="g_mode")
    band_trace = cc.band_area_linear_bg(xc, X, *uband)
    Xuse = band_trace[:, None] if model == "univariate band" else X
    f1, f2, f3, f4 = st.columns(4)
    ncomp = f1.number_input("PLS components", 1, 10, 3, key="g_nc", disabled=model != "PLS")
    win = f2.number_input("Match window ± (min)", 5, 240, 30, key="g_win")
    lag = f3.number_input("Lag spectra vs sample (min)", -120, 120, 0, key="g_lag",
                          help="Positive: use spectra taken after the sampling time.")
    ntr = f4.number_input("N (train on first N)", 2, 50, 6, key="g_ntr")

    g1, g2 = st.columns(2)
    show_band = g1.checkbox("Also show the raw band area (right axis)", ref is None, key="g_showband",
                            help="With the univariate model the prediction is this same curve, rescaled.")
    show_ev = g2.checkbox("Show feed / antifoam lines", True, key="g_ev")
    figg = make_subplots(specs=[[{"secondary_y": True}]])
    if show_band or ref is None:
        figg.add_trace(go.Scatter(x=Tl, y=band_trace, mode="lines", line=dict(color="#adb5bd", width=1),
                                  name=f"band area {uband[0]}–{uband[1]} cm⁻¹ (right axis)"), secondary_y=True)
    res = None
    if ref is not None and an in ref:
        Xr, y, used = cc.match_reference(T, Xuse, ref, an, win, lag)
        if len(y) < 3:
            st.warning(f"Only {len(y)} reference samples fall inside the spectra time range (± {win} min).")
        else:
            mode = {"leave-one-out": "loo", "train on first N": "first", "rolling (prospective)": "rolling"}[mode_lbl]
            res = cc.calibrate(Xr, y, Xuse, mode, "univariate" if model == "univariate band" else "pls",
                               ncomp, ntr, uni_idx=0)
            figg.add_trace(go.Scatter(x=Tl, y=res["trace"], mode="lines", line=dict(color="#4dabf7", width=1.2),
                                      name="Raman prediction (model fitted on all references)" if mode != "first"
                                      else f"Raman prediction (model fitted on the first {ntr} references)"))
            biased = cc.bias_recalibrated_trace(T, res["trace"], used.time, res["pred_ref"], y)
            show_bias = st.checkbox("Show bias recalibration (shift by the last reference error)", False, key="g_bias")
            if show_bias:
                figg.add_trace(go.Scatter(x=Tl, y=biased, mode="lines", line=dict(color="#f08c00", width=1, dash="dot"),
                                          name="bias-recalibrated"))
            rl = local(used.time, tz)
            te = res["test"]
            # error bars: reference ↔ validation prediction
            ex, ey = [], []
            for xi, a, b in zip(rl[te], y[te], res["pred_ref"][te]):
                ex += [xi, xi, None]; ey += [a, b, None]
            figg.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#e8590c", width=1),
                                      name="error at each reference", hoverinfo="skip"))
            figg.add_trace(go.Scatter(x=rl, y=y, mode="markers",
                                      marker=dict(size=11, color="#fcc419", symbol="diamond", line=dict(width=1, color="#212529")),
                                      name=f"reference {an} (analyser)"))
            vlab = {"loo": "predicted with that sample left out", "first": "predicted by the first-N model",
                    "rolling": "predicted from earlier samples only"}[mode]
            figg.add_trace(go.Scatter(x=rl[te], y=res["pred_ref"][te], mode="markers",
                                      marker=dict(size=9, color="#e8590c", symbol="circle-open", line=dict(width=2)),
                                      name=f"Raman at reference time, {vlab}"))
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("References used", len(y))
            k2.metric("RMSE validation", f"{res['rmse']:.2f}")
            k3.metric("R² validation", f"{res['r2']:.2f}" if not np.isnan(res['r2']) else "–")
            k4.metric("Reference range", f"{y.min():.2f} – {y.max():.2f}")
    if show_ev: add_events(figg, legend=True)
    figg.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.15))
    figg.update_yaxes(title_text=an, secondary_y=False)
    figg.update_yaxes(title_text="band area", secondary_y=True, showgrid=False, visible=bool(show_band or ref is None))
    st.plotly_chart(figg, width="stretch")
    st.caption("Diamonds = analyser values. Blue = Raman prediction between samples. Open circles = Raman prediction at "
               "each sampling time under the chosen validation; the orange segment is its error. "
               "Green dotted = feed, red dashed = antifoam addition (from the reference sheet).")

    cA, cB = st.columns(2)
    if res is not None:
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=y[res["test"]], y=res["pred_ref"][res["test"]], mode="markers",
                                text=rl[res["test"]].strftime("%d %b %H:%M"), name="validation"))
        mn, mx = float(min(y.min(), np.nanmin(res["pred_ref"]))), float(max(y.max(), np.nanmax(res["pred_ref"])))
        sc.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", line=dict(dash="dot", color="grey"), showlegend=False))
        sc.update_layout(height=380, xaxis_title=f"reference {an}", yaxis_title="predicted", margin=dict(l=10, r=10, t=30, b=10),
                         title="Predicted vs reference")
        cA.plotly_chart(sc, width="stretch")
        if model == "PLS" and res["model"] is not None:
            cf = go.Figure(go.Scatter(x=xc, y=np.ravel(res["model"].coef_), mode="lines"))
            cf.update_layout(height=380, title="PLS regression coefficients", xaxis_title="Raman shift (cm⁻¹)",
                             margin=dict(l=10, r=10, t=30, b=10))
            cB.plotly_chart(cf, width="stretch")
        out = used[["time_local", an]].copy(); out["predicted"] = res["pred_ref"]; out["validation"] = res["test"]
        dl(out, f"{gp}_{an}_at_references.csv", "Download predictions at references")
    fp = go.Figure()
    idx = np.linspace(0, len(X) - 1, min(40, len(X))).astype(int)
    cmap = px.colors.sample_colorscale("Blues", list(np.linspace(0.3, 1, len(idx))))
    for c, i in zip(cmap, idx):
        fp.add_trace(go.Scattergl(x=xc, y=X[i], mode="lines", line=dict(color=c, width=1), showlegend=False,
                                  hovertemplate=f"{Tl[i]:%d %b %H:%M}<extra></extra>"))
    fp.add_vrect(x0=uband[0], x1=uband[1], fillcolor="#ffd43b", opacity=0.25, line_width=0)
    fp.update_layout(height=380, title="Spectra after background removal (darker = later)", xaxis_title="Raman shift (cm⁻¹)",
                     margin=dict(l=10, r=10, t=30, b=10))
    (cB if res is None or model != "PLS" else st).plotly_chart(fp, width="stretch")
    tr = pd.DataFrame({"time_local": Tl, "n_acq": nbin, "band_area": band_trace})
    if res is not None: tr[f"{an}_pred"] = res["trace"]
    dl(tr, f"{gp}_{an}_trace.csv", "Download trace")
