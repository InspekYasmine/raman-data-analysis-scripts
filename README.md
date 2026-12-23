# Raman data analysis scripts (InSpek topic 15)

Scripts for Raman data from InSpek probes: customer trials, LoD and stability, analysis tools and the Mu-RA reflection map.
The project's living record is the topic file `15_raman-data-analysis.md`; the same scripts are also kept in the bundle `15_raman-data-analysis_scripts.txt`.

| Folder | Contents |
|---|---|
| `cho/` | Cytiva CHO trial: `cho_hump_tracker.py` (dark-subtract, integration time from the dark, hump band levels over time) and the Streamlit app `cytiva_app/` (`streamlit run cytiva_app.py --server.maxUploadSize 5000`) |
| `lod_stability/` | Glucose LoD and spectral stability: dataset loader `load.py`, static ripple FFT `ripple*.py`, temperature test `temp_test.py` (needs `wers_sim.py` from the WERS_model repo) |
| `raman_tools/` | `json_to_dataset_csv.py` (device JSON export → dataset CSV), `raman_series_analyzer.py` (stability / baseline analysis of repeated acquisitions, GUI or headless), `modulated_raman.py` (shifted-excitation PCA), `raman_stability.py` |
| `mu_ra_otdr/` | GDS → reflection sites and distances for GDS_Raman_A_Mu. Run order in `RUN.txt`; run without `python -I`; `modes_otdr.py` needs `wers_modes.py` (WERS_model repo) |

Requirements: Python 3.9+, numpy, scipy, pandas, matplotlib; tkinter for the GUIs; streamlit for the Cytiva app; gdstk, shapely 2, networkx for `mu_ra_otdr/`.

Example: `python raman_tools/raman_series_analyzer.py data.zip --out results`
