# ML-texas-temperature-prediction

Predict next-day maximum temperature using NOAA GHCN daily observations from
Central and eastern Texas into Louisiana, covering 1950–2025.

This CS 4347 project compares persistence, ridge regression, and histogram-based
gradient boosting. The complete tuning comparison includes 18 learned fits and
three persistence evaluations across three expanding chronological folds.
Expanded histories, feature selection/PCA, confirmation, and final testing follow
in later features.

## Verified results

The unchanged snapshot contains 5,410,145 station-days from 507 stations and
10,740,949 usable TMIN/TMAX values. Preparation generated 5,340,890 exact next-day
examples, including 5,322,594 with current TMAX. All three historical persistence
counts and five-decimal MAEs were reproduced. The original
[baseline report](reports/baseline_report.json) remains unchanged.

The table pools tuning targets from 2000–2015, weighted by scored-example count.
Each candidate scored the same 1,374,287 rows across the three folds.

| Candidate | MAE, °C | RMSE, °C | MAE improvement over persistence |
|---|---:|---:|---:|
| persistence | 2.676035 | 3.958602 | 0.00% |
| ridge1 | 2.546418 | 3.500023 | 4.84% |
| ridge10 | 2.546418 | 3.500022 | 4.84% |
| ridge100 | 2.546419 | 3.500011 | 4.84% |
| GB1 | 2.443572 | 3.389936 | 8.69% |
| GB2 | 2.442714 | 3.388014 | 8.72% |
| GB3 | 2.429895 | 3.376777 | 9.20% |

Provisional family selections are ridge **ridge1** and boosting
**GB3**, ranked by unrounded aggregate MAE. These are tuning
results; no 2016–2020 confirmation or 2021–2025 final-test scores were computed.
See the [comparison report](reports/phase8/9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b/comparison.md),
[full-precision results](reports/phase8/9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b/comparison.json), and
[acceptance evidence](reports/feature001_acceptance.json).

## Setup

The measured environment is CPython 3.13.7 on macOS ARM64 with 16 GiB RAM.
The pinned requirements include NumPy 2.4.6, pandas 3.0.3, PyArrow 23.0.1,
SciPy 1.17.1, scikit-learn 1.9.1, and psutil 7.2.2.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -p 'test_*.py' -v
```

The scientific and CLI suite passed, including interruption/resume and corruption
checks on temporary fixtures. Environment records are saved in
[feature001_environment.json](reports/feature001_environment.json).
Changes to code, configuration, source, or environment create a new identity;
accepted outputs are never silently reused across incompatible identities.

## Review saved results or run a fresh experiment

The completed fits retain their original implementation identity. Audit-path
resolution and retry reporting were verified on fixtures. To review saved fits
with the corrected retry summary without refitting:

```bash
python scripts/summarize_saved_experiment.py \
  --run data/experiments/9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b \
  --reports-output reports/review-new
```

Use a new report root for each rendering. The original fit provenance remains in
the report, alongside the separate reporter fingerprint. The validated rendering
is in `reports/phase8/<experiment_id>/`. Earlier completion, prediction and compact
report hashes are unchanged. Refreshing the report does not refit the models.

For a fresh experiment with current code, prepare into a new empty directory,
then run the pilot. Only a passing pilot permits full execution:

```bash
python scripts/prepare_forecasts.py data/raw/daily_temperatures_combined.csv.gz \
  --config configs/model_comparison.json --output data/processed/model-comparison
python scripts/run_experiments.py \
  --input data/processed/model-comparison/forecast_examples.parquet \
  --preparation-manifest data/processed/model-comparison/preparation_manifest.json \
  --config configs/model_comparison.json --output data/experiments --stage pilot
python scripts/run_experiments.py \
  --input data/processed/model-comparison/forecast_examples.parquet \
  --preparation-manifest data/processed/model-comparison/preparation_manifest.json \
  --config configs/model_comparison.json --output data/experiments --stage full --resume
```

Preparation publishes audit/baseline reports, reporting-time and station-year
sidecars, forecasting examples, provenance, and `preparation_manifest.json`.
Optional `--audit-only` needs its own output directory and cannot provide accepted
modeling input. A changed implementation needs a new preparation directory.

The current completed experiment ID is `9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b`.
Detailed keys, predictions, and station tables stay in ignored `data/`; compact
JSON/Markdown reports are under `reports/<experiment_id>/`. Failed/interrupted
attempts retain diagnostics. Resume verifies identity and artifact hashes, reuses
completed cells, and retries unfinished cells in new attempts; it cannot resume
inside an estimator fit.

The first-fold pilot passed with a 383.3-second budget projection. Across all 21
cells, sampled worker/supervisor elapsed times sum to 245.7 seconds
(excluding orchestration and validation overhead), with maximum sampled process-tree
RSS 3.22 GiB. Final preparation took 187.0 seconds and
1.01 GiB sampled peak RSS. RSS is sampled every 0.1 seconds and may miss spikes or
double-count shared pages. Execution is serial, with OpenMP capped at four threads
and BLAS at one; limits are 10 GiB RSS and 90 minutes per cell. No sampling or
candidate deferral was needed. See [execution verification](reports/feature001_full_execution.json).

Configuration validation rejects
unsupported nested policies and undeclared budget changes. Cell reuse requires the
complete artifact contract, matching identity metadata and successful scientific
checks. Resource evidence records actual RAM and preflight memory/disk values;
interrupted attempts retain available measurements without completion markers.
Fold manifests reconcile training, evaluation and boundary-buffer exclusions, plus
source target-availability exclusions counted separately from forecasting rows.
The prior 21-cell experiment and its checkpoint reports remain preserved. One GB1
pilot attempt stopped before fitting because available RAM was below the 3 GiB
preflight floor; its retry completed under the same limits once memory recovered.
The failed attempt and its measured resource record remain in the attempt history.

## Temporal and data conventions

| Fold | Latest training target | First validation issue day | Validation targets | Scored rows |
|---|---|---|---|---:|
| 1 | 1999-12-30 | 1999-12-31 | 2000–2004 | 405,358 |
| 2 | 2004-12-30 | 2004-12-31 | 2005–2009 | 435,274 |
| 3 | 2009-12-30 | 2009-12-31 | 2010–2015 | 533,655 |

Training expands from eligible 1950 observations. Boundaries are fixed across
stations, even if first-day observations are absent. Targets and 1–3 day lags use
exact same-station calendar dates. The 13 predictors are current TMIN/TMAX, their
lags, known target-date seasonal sine/cosine, latitude, longitude, and elevation.
All candidates require finite current and target TMAX and share frozen scored keys.

Ridge fits median imputation, missingness indicators, and standardization only on
each training fold. Boosting handles partial missingness natively and disables
early stopping. Under the pinned library, entirely missing boosting training
columns fail explicitly; no actual fold triggered this limitation. Ridge retains
empty columns with stable imputation. MAE/RMSE use °C; bias is prediction minus
observation; skill is `1 - model_MAE / persistence_MAE`. RMSE is pooled from squared
errors. Seasonal and station summaries accompany the primary pooled metrics.

Preparation retains the first whole raw row for duplicate station/date keys,
logs later identical/conflicting rows separately, and screens retained values.
If usable TMIN exceeds TMAX, both become missing. The actual snapshot contained
zero duplicates and zero inverted pairs. Missing elevation affects 7,808 station-days;
latitude/longitude are complete. Missing locations follow each model's recorded
missing-value policy.

Observation clock metadata is absent for both elements on all 5,410,145
station-days. Daily reporting windows and actual publication availability cannot
be established from this snapshot. Forecasting is retrospective, assuming the
issue-day summary is available before issue; calendar checks do not establish
operational availability. Source retrieval time and upstream rejected-value totals
are also unknown. These limitations remain in the audit and comparison reports.

## Reproduce the download

These two nonoverlapping selections cover the study region. Each downloader
command resumes completed monthly batches when rerun with the same output path.
NOAA access can take hours across the full period.

```bash
python scripts/download_noaa.py --download --timeout 60 \
  --output data/raw/original

python scripts/download_noaa.py --download --timeout 60 \
  --output data/raw/east \
  --search-url 'https://www.ncei.noaa.gov/access/search/datasets/daily-summaries/?dataTypes=TMIN&dataTypes=TMAX&bbox=33.079,-95.962999,29.048,-92.000&startDate=1950-01-01&endDate=2025-12-31'

python scripts/merge_downloads.py \
  data/raw/original/daily_temperatures.csv.gz \
  data/raw/east/daily_temperatures.csv.gz \
  --output data/raw/daily_temperatures_combined.csv.gz

python scripts/prepare_forecasts.py \
  data/raw/daily_temperatures_combined.csv.gz \
  --config configs/model_comparison.json \
  --output data/processed/001-prepared-convergence --resume
```

NOAA may revise historical observations. Rerunning downloads later can produce
different counts from the recorded snapshot. Temperatures requested through the
API are in degrees Celsius. Quality flags are retained and flagged measurements
are excluded by the downloader.

## Repository and next work

Application code, experiment configurations, dependency records, tests, and
documentation belong in Git. Generated reports, bulk data/model files, and all
proposal, specification, and agent documents remain local and ignored, including
`reports/`, `.specify/`, `.agents/`, and `specs/`. The previously tracked baseline
report remains tracked. Links to other reports refer to local generated files.
Required course documents are packaged separately.

Next steps include expanded historical features, feature selection and PCA
comparisons, followed by confirmation and final evaluation. Reserve
2021–2025 until model choices are fixed.

## Data source

- [NOAA GHCN daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)
- [NOAA data format and quality flags](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt)
- [NOAA Access Data Service API](https://www.ncei.noaa.gov/support/access-data-service-api-user-documentation)
