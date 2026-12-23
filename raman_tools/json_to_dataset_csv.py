#!/usr/bin/env python3
"""
json_to_dataset_csv.py — Topic 15 (Raman data and analysis)
Purpose : convert an InSpek device JSON export (version 2.0, e.g. Live_Acquisition.json) into the
          ';'-separated dataset CSV format of the InSpek exports (dataset_<date>_raman.csv), so that
          raman_series_analyzer.py, load.py and the Cytiva tools can read it.
Inputs  : device JSON (or a .zip containing one). Raw spectra: data.raw_measurements[].data;
          dark: context.dark_measurements; axis: context.domains[].values (Raman shift, cm-1);
          settings: context.acquisition_settings[].raman_settings; names: context.probes / samples.
Outputs : <out>.csv with columns sequence;measurement_type;detector_integration_time;
          detector_n_total_acquisitions;detector_time_between_acquisitions;laser_excitation_wavelength_nm;
          laser_target_power;laser_tec_target_temperature;<2048 Raman-shift columns>;Series;Date
          One 'dark' row per dark frame first, then the 'raw' rows sorted by timestamp. Counts are NOT
          dark-subtracted. Date = acquisition timestamp (UTC, ISO 8601). Series = sample name (+ probe).
Deps    : Python 3 standard library only (json, csv, zipfile).
Date    : 2026-12-23
Example : python3 json_to_dataset_csv.py sample_2026-12-23.zip sample_2026-12-23_raman.csv
"""
import csv, io, json, sys, zipfile

def load(path):
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".json"))
            with z.open(name) as f:
                return json.load(io.TextIOWrapper(f, encoding="utf-8"))
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def fmt(v):
    if v is None: return ""
    if isinstance(v, float) and v.is_integer(): return str(int(v))
    return str(v)

def main(src, out):
    d = load(src); C = d.get("context", {}); D = d["data"]
    axis = C["domains"][0]["values"]
    probes = {p["id"]: p["name"] for p in C.get("probes", [])}
    samples = {s["id"]: s["name"] for s in C.get("samples", [])}
    sett = {}
    for a in C.get("acquisition_settings", []):
        for r in a.get("raman_settings", []):
            sett[(a["sample"], r["probe_id"])] = r
    raw = sorted(D["raw_measurements"], key=lambda r: r["timestamp"])
    meta = ["sequence", "measurement_type", "detector_integration_time", "detector_n_total_acquisitions",
            "detector_time_between_acquisitions", "laser_excitation_wavelength_nm", "laser_target_power",
            "laser_tec_target_temperature"]
    def mvals(r):
        s = sett.get((r.get("sample"), r.get("probe")))
        if not s: return [""] * 6
        de, la = s["detector_settings"], s["laser_settings"]
        return [de.get("integration_time"), de.get("n_total_acquisitions"), de.get("time_between_acquisitions"),
                la.get("excitation_wavelength_nm"), la.get("target_power"), la.get("tec_target_temperature")]
    def series(r):
        sn = samples.get(r.get("sample"), "sample"); pn = probes.get(r.get("probe"))
        return f"{sn}" + (f" ({pn})" if pn else "")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(meta + [repr(float(x)) for x in axis] + ["Series", "Date"])
        ser0 = series(raw[0]) if raw else "sample"; m0 = mvals(raw[0]) if raw else [""] * 6
        for k in C.get("dark_measurements", []):
            if k.get("deleted_at"): continue
            w.writerow(["", "dark"] + [fmt(v) for v in m0] + [fmt(v) for v in k["data"]] + [ser0, k["timestamp"]])
        for r in raw:
            if r.get("deleted_at"): continue
            w.writerow([r["sequence"], "raw"] + [fmt(v) for v in mvals(r)] + [fmt(v) for v in r["data"]]
                       + [series(r), r["timestamp"]])
    print(f"{out}: {len(raw)} raw rows, {len(C.get('dark_measurements', []))} dark row(s), {len(axis)} pixels")

if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
