# ML-texas-temperature-prediction

Predict next-day maximum temperature using NOAA GHCN daily observations from
Central and eastern Texas into Louisiana, covering 1950–2025.

This CS 4347 project compares persistence, ridge regression, and histogram-based
gradient boosting. The complete tuning comparison includes 18 learned fits and
three persistence evaluations across three expanding chronological folds.
Historical experiments extend this comparison with additional lags, rolling
statistics, feature selection and PCA. Final testing is reserved for a later feature.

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
results from the initial comparison. Historical experiments and their validation
are documented below; 2021–2025 final-test scores remain reserved.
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

The feature001 completed experiment ID is `9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b`.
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
  --output data/processed/source-rebuild
```

NOAA may revise historical observations. Rerunning downloads later can produce
different counts from the recorded snapshot. Temperatures requested through the
API are in degrees Celsius. Quality flags are retained and flagged measurements
are excluded by the downloader.

## Historical feature experiments

The history pipeline compares the compact 13 predictors with 88 expanded
predictors: 77 temperature values, six coverage counts and five seasonal/location
values. The expanded temperature block includes exact lags 1–30, backward
7/14/30-day means and population standard deviations, daily range and changes.
Windows require 6/12/24 usable observations and include the issue day.

Five representations (compact, expanded, correlation-selected, PCA90 and PCA95)
are compared with training starting in 1950 or 1980. Three shared-date folds give
30 learned fits and three shared persistence cells. Selection and PCA use only
training temperatures; coverage and context remain outside dimensionality
reduction. Training-empty native/context columns become recorded zero constants;
other missing values stay native. PCA uses training medians, scaling and float64
covariance eigendecomposition, with float32 model inputs.

The completed tuning matrix scored the same **1,374,287 examples** for every
candidate. The selected pipeline is **expanded_1950**, with 88 predictors and
training beginning in 1950. The selector retained every column in every fold.
PCA reduced input dimensions but increased MAE relative to compact boosting;
the 1980-start history also increased error in each representation.

| Candidate | Pooled MAE, °C | Skill vs persistence | Inputs by fold | Fit seconds |
|---|---:|---:|---|---:|
| persistence | 2.676035 | 0.00% | 1/1/1 | 0.0 |
| compact_1950 | 2.429895 | 9.20% | 13/13/13 | 47.8 |
| expanded_1950 | 2.415952 | 9.72% | 88/88/88 | 194.5 |
| selected_1950 | 2.415952 | 9.72% | 88/88/88 | 214.2 |
| pca90_1950 | 2.565834 | 4.12% | 26/26/27 | 118.4 |
| pca95_1950 | 2.549025 | 4.75% | 38/39/39 | 159.1 |
| compact_1980 | 2.447739 | 8.53% | 13/13/13 | 22.0 |
| expanded_1980 | 2.436984 | 8.93% | 88/88/88 | 91.0 |
| selected_1980 | 2.436984 | 8.93% | 88/88/88 | 100.4 |
| pca90_1980 | 2.599115 | 2.87% | 27/27/27 | 57.1 |
| pca95_1980 | 2.586673 | 3.34% | 40/40/40 | 81.4 |

Fit time includes training transformations and estimator fitting. All 30 learned
fits and three persistence cells completed without retries or budget revisions.
The pilot projected 30.6 minutes including its 25% contingency; the maximum
sampled RSS across tuning was 6.09 GiB. Full-precision metrics, bias, RMSE,
prediction costs and per-cell resources are in the local
[ablation report](reports/e1c783b12dba5c3f1445eadc7ba8db99d5ea63cf99baa792229f9b7b9b38396a/ablation.md).

Confirmation evaluated the frozen expanded_1950 pipeline and persistence once
on **416,872 identical examples** from 2016–2020. Training targets ended on
2015-12-30, before the fixed first forecast issue day, 2015-12-31.

| Confirmation method | MAE, °C | RMSE, °C | Bias, °C | MAE improvement |
|---|---:|---:|---:|---:|
| Persistence | 2.723440 | 4.010227 | -0.002532 | 0.00% |
| Expanded boosting, 1950 start | 2.429102 | 3.371081 | -0.066202 | 10.81% |

The single exposure journal records reservation, verified population binding,
running and completion. Both confirmation cells passed resource and independent
saved-error checks. The [confirmation report](reports/e1c783b12dba5c3f1445eadc7ba8db99d5ea63cf99baa792229f9b7b9b38396a/confirmation.json),
[selected configuration](reports/e1c783b12dba5c3f1445eadc7ba8db99d5ea63cf99baa792229f9b7b9b38396a/selected_configuration.json) and
[acceptance evidence](reports/e1c783b12dba5c3f1445eadc7ba8db99d5ea63cf99baa792229f9b7b9b38396a/acceptance.json) are local generated files.
At that historical checkpoint, no 2021–2025 scores or refit through 2020 were produced. The history experiment ID
is `e1c783b12dba5c3f1445eadc7ba8db99d5ea63cf99baa792229f9b7b9b38396a`.

For a fresh experiment with the current runtime, prepare into a new checkpoint
and run the nine-cell pilot. The accepted run retains its original producer
identity; its saved results can be reviewed with the rendering command below:

```bash
python scripts/prepare_history.py \
  --preparation-manifest data/processed/001-prepared-convergence/preparation_manifest.json \
  --reference-run data/experiments/9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b \
  --config configs/history_experiments.json --output data/processed/history-current

python scripts/run_history_experiments.py \
  --history-manifest data/processed/history-current/history_manifest.json \
  --reference-run data/experiments/9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b \
  --config configs/history_experiments.json --output data/experiments \
  --reports-output reports --stage pilot
```

After a passing pilot, repeat the runner with `--stage full --resume`, then
`--stage summarize --resume`, `--stage freeze --resume` and
`--stage confirm --resume`. Preparation also supports `--resume` for an existing
matching checkpoint. History manifests identify immutable attempt-local files;
consumers resolve those paths instead of assuming root-level Parquet files.

The pilot retains the original model settings and profiles full-history expanded
and PCA95 cells at the largest tuning fold. Limits remain one worker, four OpenMP
threads, one BLAS thread, 10 GiB sampled RSS, 3 GiB available RAM, 10 GiB free disk,
90 minutes per cell and an eight-hour projection with 25% contingency. A resource
failure blocks dependent execution; the pipeline does not silently sample or omit
candidates. Completed pilot cells are part of the 33-cell matrix and are reused.

Freeze ranks only three-fold-complete candidates by unrounded pooled MAE, then
fit time for exact ties and candidate ID. Confirmation evaluates only that frozen
pipeline and persistence on 2016–2020. A durable exposure reservation precedes
confirmation population construction, and a verified population binding precedes
scoring. Identical retries retain the exposure history; completed confirmation is
reused without rescoring. This feature neither refits through 2020 nor scores
2021–2025; final evaluation follows separately.

Saved-report rendering retains original fit provenance and writes reporter
provenance separately. A changed runtime may use `--stage summarize --resume`
with a fresh `--reports-output` path; fitting and confirmation require a matching
scientific runtime and history checkpoint.

Review the accepted experiment with the current reporter, without training or
adding confirmation exposures:

```bash
python scripts/run_history_experiments.py \
  --history-manifest data/processed/002-history-final/history_manifest.json \
  --reference-run data/experiments/9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b \
  --config configs/history_experiments.json --output data/experiments \
  --reports-output reports/convergence --stage summarize --resume
```

Choose a fresh report directory for another rendering. Recovery checks surviving
owned workers before retrying, and disk preflight measures the output filesystem.
Confirmation completion requires passed independent metric checks and a consistent
completed exposure journal. Station summaries explicitly label source stations
with no eligible predictions as absent, with zero counts and undefined errors.

Local reports include ablation, station/season context, timing feasibility,
confirmation, the selected configuration and independently recomputed acceptance
checks. The current source has no observation clocks, so a timing subset cannot
establish consistent reporting or publication availability. Forecasting retains
the documented retrospective daily-summary assumption.

## Final evaluation

The frozen expanded-history gradient booster was refitted on 4931304 eligible
pretest examples, with targets through 2020-12-30. The model stayed fixed for
2021-01-01 through 2025-12-31; already observed issue-day history supplies later
one-day forecast inputs. Selected model and persistence share 391082 station-day keys.
The accepted scientific ID is `96c51a465f27279d542aba380f0037ae86aa0103dcd6eb6a0fa693cfdc2e90c5`.

| Method | MAE (C) | RMSE (C) | Bias (C) | MAE skill |
|---|---:|---:|---:|---:|
| selected | 2.460096 | 3.401686 | -0.162873 | 0.074245 |
| persistence | 2.657396 | 3.918823 | -0.001683 | 0.000000 |

Overall MAE is reduced by 7.42% relative to persistence. The paired calendar
bootstrap completed 2,000 replicates of 30-day blocks; its percentile interval for
skill is 5.04% to 9.11%, conditional on this fitted model and observed network.
Hot-tail skill is -24.02%; persistence has lower MAE in that training-defined subset.
Full year, season, station, extreme, representative-series and worst-error evidence
is retained locally. Unknown observation clocks and unverified publication timing
limit this to retrospective daily-summary forecasting.

One independent clean refit reproduced the primary prediction table byte for byte.
Exactly two fits and two evaluations were executed: primary plus the predeclared
replay. The real fit, scoring and bootstrap workers passed the declared limits.
The complete regression suite passed 106 tests, followed by focused reporting checks.

The visually reviewed [final PDF](reports/final-review-v3/96c51a465f27279d542aba380f0037ae86aa0103dcd6eb6a0fa693cfdc2e90c5/report.pdf),
[claim evidence](reports/final-review-v3/96c51a465f27279d542aba380f0037ae86aa0103dcd6eb6a0fa693cfdc2e90c5/claims.json) and
[package manifest](reports/final-package-v2/manifest.json) are local ignored outputs.
The package includes the proposal, complete Python source, configs, pinned
requirements, reproduction guide, figures and compact evidence. Raw data and fitted
model binaries are external inputs. Current delivery instructions/deadline remain
unverified, so package preparation does not declare submission readiness.

### Final workflow commands

Use CPython 3.13.7 on macOS ARM64 with the scientific environment recorded in the
freeze and the single pinned requirements.txt. Poppler must be installed for PDF
rendering. Keep the exact accepted raw/preparation/history/selection artifacts;
use --relocation-map for moved legacy paths and verify their original hashes.
No valid source download needs to be repeated.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/feature003-mpl
FINAL_ID=96c51a465f27279d542aba380f0037ae86aa0103dcd6eb6a0fa693cfdc2e90c5
FINAL_ARGS=(
  --source data/raw/daily_temperatures_combined.csv.gz
  --history-manifest data/processed/002-history-final/history_manifest.json
  --comparison-run data/experiments/9184703013e994e6b1aaad1f6b8ebf0e2e5cc33a6fa89c313257fc6a32b5b87b
  --selection-run data/experiments/e1c783b12dba5c3f1445eadc7ba8db99d5ea63cf99baa792229f9b7b9b38396a
  --selection-reports reports/convergence/e1c783b12dba5c3f1445eadc7ba8db99d5ea63cf99baa792229f9b7b9b38396a
  --config configs/final_evaluation.json
  --output data/experiments/final
  --reports-output reports/final-rendered-v2
)
python scripts/run_final_evaluation.py "${FINAL_ARGS[@]}" --stage freeze --resume
python scripts/run_final_evaluation.py "${FINAL_ARGS[@]}" --stage refit --resume
python scripts/run_final_evaluation.py "${FINAL_ARGS[@]}" --stage score --resume
python scripts/run_final_evaluation.py "${FINAL_ARGS[@]}" --stage summarize --resume
python scripts/run_final_evaluation.py "${FINAL_ARGS[@]}" --stage replay --resume
python scripts/run_final_evaluation.py "${FINAL_ARGS[@]}" --stage verify --resume
```

These commands reuse accepted fits/evaluations in the matching scientific runtime.
The final-rendered destination supports saved-only regeneration after reporter
changes; a changed reporter requires a fresh destination. The original diagnostics
remain under reports/final. For an isolated source-to-results reproduction, use a
fresh --output, omit --resume from its first freeze, and then follow the same stages.
That reproduction rebuilds its own model from pretest rows, without a shipped binary.
Scientific runtime changes require a recorded migration before any exposure;
automatic post-exposure migration and test-informed retuning are rejected.

```bash
python scripts/build_final_report.py \
  --run "data/experiments/final/$FINAL_ID" \
  --reports-output reports/final-review-next
```

Inspect every rendered page in qa/. Pass a JSON receipt with reviewer,
pdf_sha256 and every page's page/image_sha256/status=passed using
--accept-visual-review RECEIPT.json with the same command. Until those exact PDF
and image hashes pass, the report remains awaiting_visual_review. An optional
--config can change reporting precision, while scientific policies must match;
replay values are rechecked at that precision without fitting.

```bash
python scripts/package_final_artifacts.py \
  --run "data/experiments/final/$FINAL_ID" \
  --report "reports/final-review-v3/$FINAL_ID" \
  --proposal ProjectProposal.md --output reports/final-package-next
```

The packager requires a fresh output and checks every whitelisted file hash.
--instructions can supply verified source/time/deadline/timezone/format/participants
and retained evidence; --require-submission-ready rejects missing verification.
It performs no external submission, upload, staging, commit or push.

## Repository and next work

Application code, experiment configurations, dependency records, tests, and
documentation belong in Git. Generated reports, bulk data/model files, and all
proposal, specification, and agent documents remain local and ignored, including
`reports/`, `.specify/`, `.agents/`, and `specs/`. The previously tracked baseline
report remains tracked. Links to other reports refer to local generated files.
Required course documents are packaged separately.

The frozen final evaluation and independent replay are complete. Generated report
and package artifacts remain local; current delivery-instruction verification is
separate from scientific acceptance. Keep final outcomes out of further tuning.

## Data source

- [NOAA GHCN daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)
- [NOAA data format and quality flags](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt)
- [NOAA Access Data Service API](https://www.ncei.noaa.gov/support/access-data-service-api-user-documentation)
