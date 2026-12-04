# Learning the Path of the Storm
### Next-day storm position from track history and steering winds

Capstone for AAI-590, M.S. Applied Artificial Intelligence, University of San Diego · Yatharth Vardan

## What's in this repo

Here you'll find the code behind one question: given where a hurricane or typhoon has been over the last day or so,
how close can a model get to where it will be tomorrow? Storm positions come from the global IBTrACS archive. After
cleaning, I compare a few simple forecasts (keep moving the same way, a linear model, XGBoost) with recurrent
networks (LSTM and GRU), score them on recent seasons the models never saw, and measure the miss in kilometres
along the Earth's surface. For context, the National Hurricane Center's own 24-hour Atlantic error is used as a
reference point.

Two experiments make up the work, and the report follows the same structure:

- **Experiment 1 (also called Study A): track history only.** Notebooks 01–06 build and tune the models, and 08a–08b
  run the one-time final test. Data covers 1980–2024, and the 2020–2024 seasons are held back as the test set.
- **Experiment 2 (also called Study B): track history plus the winds around the storm.** Notebooks 07a–07b bring in
  a second source, the NCEP/NCAR Reanalysis 1, and retrain the same models with and without those winds. Since the
  wind files only reach 2012, this experiment gets its own split by season, inside the years both sources cover.

Both experiments share the forecasting setup, the season-based splits, the scoring (average distance error and
improvement over persistence) and a bootstrap that resamples whole storms. Neither test set was looked at more than one time.
Because the two experiments test on different seasons, compare numbers within an experiment, not across them.

## Where each rubric item lives

| Rubric item | Experiment 1 (track only) | Experiment 2 (track + winds) |
|---|---|---|
| Data Cleaning | `notebooks/01_data_cleaning.ipynb`, with downloads by `scripts/download_data.py` | `scripts/download_ncep.py` fetches and checks the winds; `notebooks/07a_…` sections 1–3 |
| Exploratory Data Analysis | `notebooks/02_eda.ipynb` | `notebooks/07a_…` section 4: coverage, split balance, correlations, recurvature, beta drift |
| Model / Pipeline Design & Building | `notebooks/03_baselines.ipynb`, plus `src/stormtrack/windows.py` (pipeline) and `src/stormtrack/rnn.py` (network) | `src/stormtrack/steering.py` (wind features); `notebooks/07a_…` section 3 |
| Model Training | `notebooks/03_baselines.ipynb` for the baselines, `notebooks/04_lstm_gru.ipynb` for LSTM and GRU | `notebooks/07a_…` for ridge and XGBoost, `notebooks/07b_steering_winds_gru.ipynb` for the GRU |
| Model Optimization | `notebooks/05_tuning.ipynb` (first round) and `notebooks/06_tuning_bayesian.ipynb` (second round, Optuna) | none on purpose: Experiment 1's settings are reused as they are |
| Model / Pipeline Analysis & Discussion | `notebooks/08a_final_test_baselines.ipynb` and `notebooks/08b_final_test_analysis.ipynb`, on the locked 2020–2024 seasons | `notebooks/07a_…` sections 6–10 and `notebooks/07b_…`, tested on 2010–2012 |
| Report figures | `scripts/make_report_figures.py`, `scripts/learning_curve_final.py`, `scripts/headline_figure.py` | same scripts |

Inside every notebook, a short written explanation comes before each piece of code, and the code itself is
commented. All notebooks were run from top to bottom with their outputs saved, and a PDF copy of each sits in
`reports/notebook_pdfs/`.

## Data sources

| Source | Provider | Role here |
|---|---|---|
| IBTrACS v04r01, the 1980-onward CSV (about 145 MB) | NOAA NCEI; Knapp et al. (2010), Gahtan et al. (2024) | Main data: position, wind and pressure of storms worldwide, every 6 h |
| HURDAT2, Atlantic, 1851–2024 (about 7 MB) | NOAA National Hurricane Center; Landsea & Franklin (2013) | Second opinion on Atlantic storm positions |
| NCEP/NCAR Reanalysis 1 u/v winds at 850, 500 and 200 hPa, 6-hourly, 2.5° grid (roughly 76 MB a year once cut down) | NOAA PSL; Kalnay et al. (1996) | Experiment 2: the winds steering each storm |

You won't find the data in the repo, since all three are free U.S. government downloads and the scripts below fetch
them. For the winds, 1980–2012 came down apart from 2001 and 2009. NOAA's server started refusing requests
(HTTP 429, too many requests) during the download, so Experiment 2 works with the remaining 31 years.

## Running it

```bash
conda env create -f environment.yml
conda activate stormtrack
python scripts/download_data.py
python scripts/download_ncep.py   # winds for Experiment 2; just run it again if it stops part-way
jupyter notebook                  # then open notebooks 01 through 08b, one after another
```

Order matters, because each notebook writes files that later ones pick up: the cleaned tracks, saved predictions,
and trained models in `models/`. PyTorch trains on the Apple GPU (MPS) if there is one and falls back to the CPU.
On an Apple M4 the ten notebooks take around 40 minutes in total, with roughly 15 of those spent in notebook 06's
Optuna search. Expect the wind download to take a couple of hours because of NOAA's rate limit. One quirk on macOS:
XGBoost and PyTorch ship clashing OpenMP libraries, so no notebook loads both, and they hand results to each other
through saved files instead.

Once the notebooks are done, these scripts build the report figures and the notebook PDFs:

```bash
python scripts/make_report_figures.py
python scripts/learning_curve_final.py
python scripts/headline_figure.py
python scripts/export_notebook_pdfs.py
```

## File guide

### Setup and scripts

| Path | What it does |
|---|---|
| `README.md` | You're reading it: overview, run steps, and a note on every file. |
| `environment.yml` | Conda environment: Python 3.12 with pandas, NumPy, Matplotlib, Jupyter, scikit-learn, XGBoost, PyTorch, Optuna, xarray and netCDF4. |
| `.gitignore` | Leaves raw and processed data, model checkpoints and caches out of version control. |
| `scripts/download_data.py` | Fetches IBTrACS and HURDAT2 into `data/raw/`. Skips anything already downloaded and prints each file's size and checksum. |
| `scripts/download_ncep.py` | Pulls the reanalysis u and v winds (850, 500 and 200 hPa, 62.5°N to 60°S) over OPeNDAP, one year at a time in 30-day chunks, pausing and retrying when the server pushes back. Before saving `data/raw/ncep/ncep_winds_<year>.nc` it makes sure every 6-hourly step is there, nothing is missing, and no transfer was cut short (zero-filled). Years already on disk are skipped. |
| `scripts/export_notebook_pdfs.py` | Turns each notebook into a PDF from the outputs it already has (no re-running), using headless Chrome and shrinking wide tables to fit. Output goes to `reports/notebook_pdfs/<notebook name>.pdf`. |
| `scripts/make_report_figures.py` | Draws the report's main figures at single-column width from files the notebooks saved: track map, persistence by latitude, network diagram, final test results, error by latitude, Katrina's steering winds, and the Experiment 2 results. Saves to `reports/figures/report/`. |
| `scripts/learning_curve_final.py` | Trains the final second-round GRU one more time (seed 42, same as notebook 06), logs the training and validation error after every epoch to `data/processed/learning_curve_final.csv`, and plots the learning curve. |
| `scripts/headline_figure.py` | Loads the six saved Experiment 2 networks, confirms they give back the saved test errors, then draws the headline figure: Hurricane Sandy's real path next to each model's 24-hour forecasts, with both experiments' error bars underneath (`reports/figures/report/r12_headline_sandy.png`). |

### Shared code (`src/stormtrack/`)

| Path | What it does |
|---|---|
| `src/stormtrack/__init__.py` | Makes `stormtrack` importable as a package of helpers. |
| `src/stormtrack/data_io.py` | Reading data. `load_ibtracs()` opens the IBTrACS CSV, skipping its units row and keeping the North Atlantic code "NA" as text rather than a missing value. `load_hurdat2()` turns HURDAT2's text format into one row per observation. `load_clean()` opens notebook 01's cleaned table (again with "NA" kept as text). |
| `src/stormtrack/geo.py` | Geography: great-circle (haversine) distance in km, compass bearing, and wrapping longitudes into [-180, 180). |
| `src/stormtrack/windows.py` | The pipeline every model uses. `build_samples()` cuts tracks into forecasts: four 6-hourly fixes in, position 24 h later out, along with motion, location, time-of-year, strength and land features. `persistence_displacement()` gives the keep-going-straight forecast. `to_latlon()` and `track_error_km()` turn a predicted shift into a position and a distance error. `build_sequences()` arranges each forecast's history step by step for the recurrent networks. |
| `src/stormtrack/rnn.py` | The recurrent model, `RNNForecaster`: an LSTM or GRU reads the history, joins it with the static features, and a small MLP predicts how far to adjust the persistence forecast. Also holds the km-distance loss, the training loop with early stopping (it can train on distance or squared error but always stops on km error, and an `on_epoch` hook lets Optuna cut weak trials short), and batched prediction. |
| `src/stormtrack/steering.py` | Wind features. Around each storm it averages u and v over a ring 200–800 km out, weighted by area, at 850, 500 and 200 hPa, using only the forecast time. From those it derives the deep-layer mean wind, vertical shear, how far that wind would move the storm in 24 h, and how much that disagrees with persistence. |

### Notebooks

| Path | What it does |
|---|---|
| `notebooks/01_data_cleaning.ipynb` | **Data Cleaning.** Keeps final, main-track records up to 2024 at the standard 6-hour times and in tropical or subtropical stages only. Builds one 1-minute wind column and one pressure column, cuts storms into unbroken pieces of 42 h or more, adds motion features, checks Atlantic positions against HURDAT2, assigns train/validation/test by season, and saves the clean data plus a log of every step. |
| `notebooks/02_eda.ipynb` | **Exploratory Data Analysis.** How much data each basin, season and split has; a map of every track; speed and heading, and how both shift with latitude; how well motion carries over from one step to the next; intensity and gaps in pressure; the 24-hour shift we want to predict and how two naive forecasts (stay put, keep going) do on it; and how alike the splits are. Closes with the modeling choices this led to. |
| `notebooks/03_baselines.ipynb` | **Baselines.** Builds the forecast samples, then fits and compares stay-put, persistence, a CLIPER-style linear model and XGBoost on the validation seasons. Also tries predicting the full shift versus a correction to persistence, runs the storm-level bootstrap, breaks errors down by latitude, looks at feature importance, and walks through one storm (Jose, 2017). Saves validation predictions and the XGBoost models. |
| `notebooks/04_lstm_gru.ipynb` | **LSTM and GRU.** Lays out each history as a sequence and trains an LSTM and a GRU in PyTorch on the Apple GPU, using a distance loss and early stopping. Checks how much results move across three seeds, then sets three-seed ensembles against the baselines (bootstrap, latitude, Hurricane Jose). No XGBoost is loaded here because of the macOS OpenMP clash. |
| `notebooks/05_tuning.ipynb` | **Tuning, round 1.** Changes one setting at a time on the validation seasons: distance versus squared-error loss; 24, 48 or 72 hours of history (shorter histories are padded and flagged so every setting forecasts the same cases); hidden size; and depth. When two options are within 0.3 km, the simpler one wins. The tuned GRU and LSTM are then trained with three seeds and compared with everything so far. |
| `notebooks/06_tuning_bayesian.ipynb` | **Tuning, round 2.** An Optuna search (TPE sampler with median pruning, 40 trials) that tunes cell type, history length, width, depth, dropout, learning rate, weight decay and batch size together. Trials train on 1980–2013 and are judged on 2014–2016, so the real validation seasons are never touched. Includes fANOVA importance, and the winning setup is trained with three seeds and set against round 1. |
| `notebooks/07a_steering_winds_xgboost.ipynb` | **Experiment 2, part 1.** Brings in the NCEP winds and sets up the Experiment 2 split (train 1980–2004, validation 2005–2008, test 2009–2013). Builds the steering features and sanity-checks them on Katrina (2005). **Explores the wind data**: coverage by season and basin, balance across splits, how the wind features relate to each other and to persistence error, steering wind against real motion by latitude, and beta drift. Then compares persistence, a winds-only forecast, ridge and XGBoost, each with and without winds, on validation and test with storm-level bootstrap, plus feature importance. |
| `notebooks/07b_steering_winds_gru.ipynb` | **Experiment 2, part 2.** Trains the round-2 GRU (same settings, three seeds) with and without winds on the Experiment 2 split, compares every model on validation and test with bootstrap intervals, breaks errors down by latitude, and follows one storm (Nadine, 2012). |
| `notebooks/08a_final_test_baselines.ipynb` | **Final test, part 1.** Reloads the baselines (XGBoost from disk, ridge refitted), shows they match notebook 03's validation numbers exactly, and only then scores stay-put, persistence, the linear model and XGBoost on the locked 2020–2024 seasons. |
| `notebooks/08b_final_test_analysis.ipynb` | **Final test, part 2.** Reloads the five neural ensembles from notebooks 04–06 and checks each against its saved validation error. Then: the final test table with bootstrap intervals, how validation and test line up, a season-by-season comparison with NHC's official Atlantic error, errors split by basin, latitude, strength and season, the full error distribution, a look at the worst 1% of forecasts, and one example storm (Franklin, 2023). |

### Figures for the final report (`reports/figures/report/`)

Most are drawn by `scripts/make_report_figures.py`. The exceptions are `r10_`, drawn by `scripts/learning_curve_final.py`, and `r12_`, drawn by `scripts/headline_figure.py`.

| Path | What it shows |
|---|---|
| `reports/figures/report/r1_track_map.png` | Report Fig. 1: all cleaned tracks from 1980 to 2024, one color per basin. |
| `reports/figures/report/r2_persistence_by_latitude.png` | Persistence error, and the share of storms heading east, at each latitude (used in the Data Summary draft). |
| `reports/figures/report/r3_architecture.png` | Report Fig. 2: diagram of the final GRU. |
| `reports/figures/report/r4_final_test_results.png` | Report Fig. 6: Experiment 1 test error for every model, worldwide and in the North Atlantic, with NHC for reference. |
| `reports/figures/report/r5_test_error_by_latitude.png` | Report Fig. 7: Experiment 1 test error in each latitude band. |
| `reports/figures/report/r6_steering_katrina.png` | Report Fig. 3: Hurricane Katrina (2005) with its steering winds and the 200–800 km averaging ring. |
| `reports/figures/report/r7_studyb_test_results.png` | Report Fig. 8: Experiment 2 test error with and without the winds. |
| `reports/figures/report/r8_motion_autocorrelation.png` | How strongly 6-hour motion carries over from 6 to 72 hours later (Data Summary draft). |
| `reports/figures/report/r9_wind_vs_motion_by_latitude.png` | Steering wind next to real storm motion, by latitude (Data Summary draft). |
| `reports/figures/report/r10_learning_curve_final.png` | Report Fig. 5: final GRU's training and validation error, epoch by epoch. |
| `reports/figures/report/r11_optuna_history.png` | Report Fig. B1: how the second-round Optuna search progressed. |
| `reports/figures/report/r12_headline_sandy.png` | Report Fig. 4 (headline): Hurricane Sandy's path against each model's 24-hour forecasts, plus the error bars from both experiments. |

### Figures saved by the notebooks (`reports/figures/`)

| Path | What it shows |
|---|---|
| `reports/figures/fig01_cleaning_funnel.png` | How many fixes survive each cleaning step (for the Data Summary). |
| `reports/figures/fig02_storms_per_season.png` | Storm counts per season and basin, with the split boundaries marked. |
| `reports/figures/fig03_track_map.png` | Every clean track, colored by basin. |
| `reports/figures/fig04_speed_heading.png` | Histogram of forward speed and a heading rose for each hemisphere. |
| `reports/figures/fig05_motion_by_latitude.png` | Share of storms moving east or poleward, and median speed, by distance from the equator (recurvature). |
| `reports/figures/fig06_motion_autocorrelation.png` | How long storm motion stays predictable, at lags of 6 to 72 hours. |
| `reports/figures/fig07_intensity.png` | Wind speeds, wind against pressure, and missing pressure in each basin. |
| `reports/figures/fig08_target_and_naive_errors.png` | The 24-hour shift being predicted, and the errors of the stay-put and persistence forecasts. |
| `reports/figures/fig09_persistence_error_drivers.png` | Persistence error by latitude and by how fast the storm is turning. |
| `reports/figures/fig10_split_comparison.png` | Basin mix, speed and wind in train, validation and test. |
| `reports/figures/fig11_baseline_val_errors.png` | Average validation error of the four baselines, worldwide and North Atlantic, with NHC for reference. |
| `reports/figures/fig12_error_by_latitude_baselines.png` | Validation error by latitude for persistence, the linear model and XGBoost. |
| `reports/figures/fig13_xgb_feature_importance.png` | Which features XGBoost leans on (share of total gain). |
| `reports/figures/fig14_example_storm_forecasts.png` | Persistence and XGBoost 24-hour forecasts along Hurricane Jose (2017). |
| `reports/figures/fig15_rnn_learning_curves.png` | LSTM and GRU loss on training and validation, epoch by epoch. |
| `reports/figures/fig16_error_by_latitude_rnn.png` | Validation error by latitude for the baselines and the recurrent networks. |
| `reports/figures/fig17_jose_xgb_vs_lstm.png` | XGBoost against LSTM 24-hour forecasts along Hurricane Jose (2017). |
| `reports/figures/fig18_tuning_results.png` | Validation error of every round-1 tuning run, grouped by what was varied. |
| `reports/figures/fig19_tuned_vs_all.png` | Validation error of every model, before and after tuning. |
| `reports/figures/fig20_optuna_history.png` | Optuna trials over time: finished, pruned, and best so far. |
| `reports/figures/fig21_optuna_importance.png` | Which settings mattered most in the search (fANOVA). |
| `reports/figures/fig22_round2_by_latitude.png` | Validation error by latitude: XGBoost, round-1 GRU and round-2 GRU. |
| `reports/figures/fig23b_wind_coverage.png` | Forecasts per season that do and don't have wind data, by Experiment 2 split. |
| `reports/figures/fig23c_wind_by_split.png` | Spread of deep-layer wind and shear in the Experiment 2 train, validation and test seasons. |
| `reports/figures/fig23d_wind_correlations.png` | How the steering features relate to each other and to persistence error. |
| `reports/figures/fig23e_wind_by_latitude.png` | Deep-layer steering wind next to real motion by latitude (recurvature and beta drift). |
| `reports/figures/fig23_steering_ring_katrina.png` | Katrina's deep-layer steering winds and the 200–800 km ring, with the persistence, steering and actual 24-hour moves. |
| `reports/figures/fig24_steering_vs_motion.png` | Steering-based shift against the real one, and the steering-persistence gap against persistence error. |
| `reports/figures/fig25_studyb_xgb_results.png` | Experiment 2 validation and test error for persistence, winds only, ridge and XGBoost, with and without winds. |
| `reports/figures/fig26_xgb_importance_with_winds.png` | XGBoost feature importance once the steering features are added. |
| `reports/figures/fig27_studyb_test_results.png` | Experiment 2 test error for every model with and without winds, worldwide and North Atlantic. |
| `reports/figures/fig28_studyb_by_latitude.png` | Experiment 2 test error by latitude, with and without winds. |
| `reports/figures/fig29_studyb_example_storm.png` | GRU 24-hour forecasts with and without winds along Nadine (2012). |
| `reports/figures/fig30_final_test_results.png` | Final test error of every model, worldwide and North Atlantic, with NHC for reference. |
| `reports/figures/fig31_validation_vs_test.png` | Each model's validation error beside its test error. |
| `reports/figures/fig32_test_error_by_basin_latitude.png` | Test error by basin and by latitude for persistence, XGBoost and the round-2 GRU. |
| `reports/figures/fig33_test_error_by_intensity_season.png` | Test error by storm strength at forecast time, and by season. |
| `reports/figures/fig34_test_error_cdf.png` | Cumulative distribution of test errors. |
| `reports/figures/fig35_test_example_storm.png` | Persistence, XGBoost and GRU 24-hour forecasts along Franklin (2023). |

### Notebook PDFs (`reports/notebook_pdfs/`)

Each notebook has a PDF copy with the same name, made from its saved outputs by `scripts/export_notebook_pdfs.py`
for the course submission:
`01_data_cleaning.pdf`, `02_eda.pdf`, `03_baselines.pdf`, `04_lstm_gru.pdf`, `05_tuning.pdf`,
`06_tuning_bayesian.pdf`, `07a_steering_winds_xgboost.pdf`, `07b_steering_winds_gru.pdf`,
`08a_final_test_baselines.pdf` and `08b_final_test_analysis.pdf`.

### Generated locally, not in git

| Path | Contents |
|---|---|
| `data/raw/` | The downloaded source files. |
| `data/processed/` | What the notebooks write out. From 01: `tracks_clean.csv.gz` (105,747 clean fixes) and `cleaning_log.csv` (rows left after each step). From 02: `eda_baselines.csv` (naive-forecast errors per split). From 03: `preds_val_baselines.csv` (each baseline's validation errors and positions). From 04: `preds_val_rnn.csv` (LSTM and GRU ensemble errors). From 05: `preds_val_tuned.csv` and `tuning_log.csv` (tuned errors and every tuning run). From 06: `optuna_trials.csv` and `preds_val_round2.csv`. From 07a: `steering_features.csv.gz` and `preds_studyb_xgb.csv` (wind features, split and errors). From 07b: `preds_studyb_gru.csv`. From 08a: `preds_test_baselines.csv`. From 08b: `preds_test_all.csv` and `final_results_test.csv`. |
| `models/` | Trained models. Notebook 03: `xgb_dx.json`, `xgb_dy.json`, `xgb_config.json`. Notebook 04: `lstm_seed*.pt`, `gru_seed*.pt`, `rnn_config.json`. Notebook 05: `tuned_gru_seed*.pt`, `tuned_lstm_seed*.pt`, `tuned_config.json`. Notebook 06: `round2_gru_seed*.pt`, `round2_config.json`. Notebook 07b: `studyb_gru_tracks_only_seed*.pt`, `studyb_gru_tracks_winds_seed*.pt`, `studyb_config.json`. |

## Results at a glance

### The cleaned data

Out of 312,480 raw rows, **105,747 clean 6-hourly fixes** remain. They form 4,162 unbroken track pieces from
4,021 storms between 1980 and 2024.

| Split | Seasons | Storms | Fixes |
|---|---|---|---|
| Train | 1980–2016 | 3,302 | 88,941 |
| Validation | 2017–2019 | 275 | 6,757 |
| Test | 2020–2024 | 444 | 10,049 |

### What the exploration showed

- There are 76,613 forecast cases (four fixes of history, plus the fix 24 h on): 65,169 for training,
  4,699 for validation and 6,745 for testing.
- A storm's motion is very consistent from one 6-hour step to the next (correlation 0.93–0.95), but latitude changes
  it a lot. Beyond about 30°, most storms swing east and speed up, which is called recurvature.
- Over the test seasons, assuming the storm doesn't move misses by about 399 km on average. Persistence misses by
  about 168 km (about 179 km in the North Atlantic). By comparison, NHC's official Atlantic miss for 2020–2024 is
  about 63 km.
- Persistence gets roughly twice as bad past 30° and when a storm has already started turning. Those are the cases
  where a learned model has the most room to help.

### Experiment 1, validation seasons (2017–2019)

| Model | Avg. 24-h error | North Atlantic | Improvement over persistence |
|---|---|---|---|
| No motion | 391 km | 462 km | −133% |
| Persistence | 168 km | 183 km | 0% |
| Linear model (CLIPER-style) | 158 km | 166 km | 5.8% |
| XGBoost (predicting a correction) | 148.5 km | 164 km | 11.6% |
| LSTM, 3 seeds averaged | 146.0 km | 157 km | 13.0% |
| GRU, 3 seeds averaged | 145.2 km | 156 km | 13.5% |
| LSTM after round 1 (48 h history, 128 units) | 144.3 km | 155 km | 14.1% |
| GRU after round 1 (48 h history, 128 units) | 144.0 km | 156 km | 14.3% |
| **GRU after round 2 (Optuna: 48 h history, 2 layers of 256, dropout 0.3)** | **143.8 km** | **154 km** | **14.4%** |

### Experiment 1, final test (2020–2024)

These 6,745 forecasts from 444 storms played no part in training or picking a model. Before scoring, each model
was reloaded as saved and shown to give back its exact validation number.

| Model | Validation | **Test** | Test, North Atlantic | Test improvement over persistence |
|---|---|---|---|---|
| No motion | 391.1 km | 398.6 km | 461.7 km | −137.5% |
| Persistence | 168.0 km | 167.8 km | 179.1 km | 0% |
| Linear model | 158.3 km | 159.8 km | 159.7 km | 4.7% |
| XGBoost | 148.5 km | 150.3 km | 155.1 km | 10.4% |
| LSTM | 146.0 km | 148.5 km | 151.5 km | 11.5% |
| GRU | 145.2 km | 147.8 km | 150.6 km | 11.9% |
| LSTM, round 1 | 144.3 km | 147.5 km | 150.5 km | 12.1% |
| GRU, round 1 | 144.0 km | 146.9 km | 149.2 km | 12.5% |
| **GRU, round 2 (picked before the test)** | 143.8 km | **147.7 km** | **149.5 km** | **12.0%** |

- Against XGBoost, the chosen GRU is 2.6 km closer (95% CI 1.3 to 3.8 km). Against persistence it's 20.1 km closer
  (17.4 to 22.8 km).
- On test, the round-1 GRU came out 0.8 km ahead of it (0.3 to 1.4 km), so the small edge from extra tuning didn't
  hold up. I kept the original pick anyway, because swapping models after looking at test scores would mean choosing
  on the test set.
- In the North Atlantic, the chosen GRU misses by about 2.4 times NHC's official ~63 km. The biggest misses come
  from storms that suddenly stall, loop or speed up because of the weather around them. That outside information is
  exactly what a track-only model can't see, and it's what Experiment 2 adds.

### Experiment 2: adding the steering winds

Every model here uses the same 56,434 forecasts and the same split, with settings copied from Experiment 1. These
errors shouldn't be lined up against Experiment 1's, since the seasons are different.

**How the split fits the wind data.** Wind files cover 1980–2012 except 2001 and 2009, and a forecast is kept only
if it starts in one of those years. Seasons are assigned to train (1980–2004), validation (2005–2008) and test
(2009–2013). In practice that means no forecast falls in 2001, 2009 or 2013. Nearly all 4,024 test forecasts are
from 2010–2012; the other 110 are from December 2008, from Southern Hemisphere storms that count toward the 2009
season.

| Model | Avg. 24-h error | North Atlantic | Improvement over persistence | Gain from adding winds (95% CI) |
|---|---|---|---|---|
| Persistence | 171.6 km | 183 km | 0% | |
| Winds alone | 225.2 km | 247 km | −31.2% | |
| Linear model, track → track + winds | 161.8 → 147.1 km | 163 → 145 km | 5.7% → 14.3% | 14.8 km (12.2 to 17.6) |
| XGBoost, track → track + winds | 152.1 → 138.1 km | 153 → 140 km | 11.4% → 19.5% | 14.0 km (11.2 to 17.0) |
| **Round-2 GRU, track → track + winds** | 149.0 → **136.2 km** | 151 → **139 km** | 13.2% → **20.7%** | 12.8 km (10.3 to 15.4) |

So the winds took 13–15 km off every model's error, which is several times what tuning or switching models
achieved. Most of that gain shows up between 20° and 30° latitude, where storms usually recurve.

## Sources

Below are the main datasets and tools, with links. The final report has the full reference list, including the
background papers on storm motion and hyperparameter search.

- **IBTrACS v04r01**, NOAA NCEI. Knapp et al. (2010); data DOI https://doi.org/10.25921/82ty-9e16
- **HURDAT2**, NOAA National Hurricane Center. Landsea & Franklin (2013); https://www.nhc.noaa.gov/data/#hurdat
- **NCEP/NCAR Reanalysis 1**, NOAA PSL. Kalnay et al. (1996); https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html
- **NHC official track errors** (Atlantic, yearly averages): https://www.nhc.noaa.gov/verification/pdfs/1989-present_OFCL_ATL_annual_trk_errors.pdf
- **Steering flow**: Chan & Gray (1982); Chan (2005)
- **Models and tools**: LSTM (Hochreiter & Schmidhuber, 1997), GRU (Cho et al., 2014), XGBoost (Chen & Guestrin,
  2016), PyTorch (Paszke et al., 2019), scikit-learn (Pedregosa et al., 2011), Optuna (Akiba et al., 2019), with
  TPE search (Bergstra et al., 2011) and fANOVA importance (Hutter et al., 2014)
- **CLIPER baseline**: Neumann (1972)

## Use of AI tools

I used Claude (Anthropic), an AI assistant, as a coding and writing helper on this project.

- **Code:** it helped write and debug the notebooks, the `src/stormtrack/` modules and the `scripts/`. Two examples
  are handling NOAA's rate limit in the wind download and working around the XGBoost/PyTorch OpenMP clash.
- **Writing:** it helped draft the explanations inside each notebook, the code comments, and this README.
- **My part:** I picked the question, the data and the methods, steered each step, ran and reviewed every piece of
  code, checked every number against the saved outputs, and made the modeling calls. That includes fixing the
  model-selection rule before testing and deciding to bring in the wind data.

Every notebook closes with its own short AI disclosure, and nothing the assistant produced was kept without being
run and checked.
