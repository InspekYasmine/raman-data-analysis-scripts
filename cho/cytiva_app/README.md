# Cytiva Raman analysis app (topic 06)

## Run it (once per machine: install)
```
pip install -r requirements.txt
streamlit run cytiva_app.py --server.maxUploadSize 5000
```
(`python cytiva_app.py` also works: it relaunches itself through Streamlit.)
It opens in your browser (http://localhost:8501). Everything runs locally.

## Inputs
- **Spectra**: one or more zips with all the takes, or a local folder/zip path (faster for GB of data).
  Any mix of `dataset_<date>_raman_<PROBE>.csv` exports, nested zips and subfolders works.
  Exports from several days are merged per probe and repeated acquisitions are removed.
  Raw per-take zips with another file format are skipped and listed under "Files read / skipped".
- **Reference values (optional)**: the Cytiva workbook. The app finds the sheet with a date/time
  and a glucose column (the "Cytiva data" sheet). Times are read as Europe/Paris and matched to the
  spectra, which are in UTC. Real Excel dates are kept; text dates are read day-first (13/12/2026).

## Tabs
1. **Data check**: probes, time span, series table. Flags series whose exported integration time
   does not match the dark level (e.g. the 18 Dec IPA 6 s and water 10 s runs exported as 1 s),
   saturated pixels, and spikes/outliers.
2. **Spectra over time**: time-binned medians coloured by time, raw or normalised to a band. CSV export.
3. **Background (hump)**: band levels over time, feed (glucose rise) and antifoam markers,
   automatic step detection with the distance to the nearest feed, saturation, and a before/after
   ratio between two time windows (e.g. a cleaning).
4. **Stability**: any block (series or time window): CV, drift (%/h), detrended CV, CV per pixel,
   PCA scores/loadings, peak shift (e.g. IPA 819 cm⁻¹).
5. **Glucose tracking**: background removal (ALS or Legendre), normalisation, derivative;
   univariate band area or PLS; leave-one-out, train-on-first-N, or rolling (prospective)
   recalibration; optional bias recalibration at each reference. Lactate and other reference
   columns can be chosen too.

## Settings (sidebar)
- Dark model of the RA62/RC16 detector: dark = 916 + 229.6 · t counts. Change it for another detector.
- Integration time: auto (default), metadata, or dark.
- Outlier threshold (robust z of narrow features vs the series median), and whether to leave those out.

## Files
- `cytiva_core.py`: loading and analysis functions (usable without the UI).
- `cytiva_app.py`: the Streamlit UI.
