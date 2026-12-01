# Credit-Card Stress Testing Model

![ci](https://github.com/jhanvik/stress-testing-model/actions/workflows/ci.yml/badge.svg)

A macro stress-testing workflow for a credit-card portfolio, built on public FRED data: it tests the data, models how the
card delinquency rate responds to unemployment and GDP, projects delinquency and expected loss under three macro
scenarios for nine quarters, and runs a reverse stress test. The README reports where the model is weak as well as where
it works.

This is an educational portfolio project on an **illustrative** portfolio ($10bn of exposure, assumed LGD). The scenarios
are my own and are **not** the Federal Reserve's CCAR/DFAST scenarios. It is not a validated production model and not
investment or capital advice.

## Main findings

All numbers are produced by the code in this repo from FRED data retrieved on 2026-12-01 (series in the table below;
`data/raw/manifest.json` records the retrieval date). FRED values are revised, so a re-download can differ slightly.

1. **The delinquency level behaves like a non-stationary series, so the model works in changes.** ADF fails to reject a
   unit root for the level (p = 0.68) and KPSS rejects stationarity. The model therefore explains the *quarterly change*
   in delinquency, with a lagged-level term that pulls the rate back towards about 4.1%.
2. **The macro link is real but modest.** A 1 pp rise in the quarterly unemployment rate raises that quarter's change in
   delinquency by about 0.25 pp (HAC p = 0.016). GDP growth is
   not statistically significant (p = 0.47). Adjusted R-squared is 0.40.
3. **Scenario results.** Under the severely adverse scenario, median peak delinquency is 5.11%
   against 3.46% in the baseline, and nine-quarter loss is 12.9% of exposure
   against 8.6% (an extra 4.2 pp of exposure).
4. **Reverse stress test.** A nine-quarter loss of 15% of exposure (an assumed loss-absorption threshold) is reached at
   1.45x the severely adverse scenario: peak unemployment of about 12.1%, GDP
   5.7% below baseline and house prices 39% below baseline.
5. **The model does not beat a simple benchmark at one-step forecasting.** Excluding the pandemic quarters, its RMSE is
   0.076 against 0.067 for an AR(1) model (Diebold-Mariano p = 0.39, no detectable difference). Its value
   is conditional scenario sensitivity, which an AR(1) cannot provide.
6. **It under-reacts in a crisis it was not trained on.** Fitted on data before 2007Q4 and fed the *actual* 2007-10 macro
   path, it reproduces only 23% of the rise in delinquency; the production fit, which includes that episode,
   reproduces 70%. See the findings table before relying on any tail number.

![Scenario projections](reports/figures/scenarios.png)

## Interactive dashboard

`app/streamlit_app.py` lets you change the unemployment, GDP, house-price and policy-rate shocks and the LGD and exposure
assumptions, then shows delinquency, charge-off, PD and loss paths, with a warning when a scenario moves a driver outside the
range the model was estimated on. It uses 1,000 simulations for speed, so its figures differ slightly from the
5,000-simulation tables below.

![Dashboard](docs/dashboard.png)

## Scenarios and results

The severely adverse scenario is sized from the 2007-10 downturn measured in the same data (unemployment +5.5 pp,
real GDP -4.0%, house prices -27%, policy rate -5.2 pp, which the 0.1% floor limits to
-3.6 pp from today's level); the adverse scenario is half of that; the baseline holds unemployment and the policy rate flat while GDP and house prices grow at their
2010-onward average (0.60% and 1.29% per quarter). Peaks are reached in quarter 7 of 9 (house prices in quarter 8). The projection
starts from 2026Q3 (delinquency 2.83%, charge-off rate 3.64%, unemployment 4.1%). Bands combine
coefficient uncertainty and bootstrapped residual shocks (5,000 simulations); they do not include model-specification uncertainty (see below).

| Scenario | Peak unemployment | GDP vs baseline at trough | House prices vs baseline at trough | Policy-rate cut | Peak delinquency, median (5-95%) | Peak charge-off rate | 9-quarter loss, % of EAD (5-95%) | Loss on $10bn | LGD used |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 4.1% | 0% | 0% | 0 pp | 3.46% (2.82-4.41) | 4.26% | 8.6% (7.3-10.2) | $0.86bn | 0.80 |
| Adverse | 6.9% | -2.0% | -13% | -2.6 pp | 4.25% (3.21-5.25) | 5.29% | 10.7% (8.7-12.5) | $1.07bn | 0.85 |
| Severely adverse | 9.6% | -4.0% | -27% | -3.6 pp | 5.11% (3.63-6.28) | 6.37% | 12.9% (10.0-15.2) | $1.29bn | 0.90 |

LGD is 0.80 in the baseline and rises by 5 pp (adverse) and 10 pp (severely adverse) to represent weaker recoveries;
that add-on is an assumption, not an estimate.

![Loss by scenario](reports/figures/losses.png)

### Sensitivity of the severe-scenario loss

Median nine-quarter loss as % of exposure, 2,000 simulations per cell.

| Loss link (charge-off / lagged delinquency) | LGD +0pp | LGD +5pp | LGD +10pp | LGD +15pp |
|---|---|---|---|---|
| k low (p25) (k = 1.02) | 9.3% | 9.9% | 10.5% | 11.0% |
| k median (k = 1.25) | 11.4% | 12.2% | 12.9% | 13.6% |
| k high (p75) (k = 1.40) | 12.8% | 13.6% | 14.4% | 15.2% |

### Model uncertainty

Dropping the mean-reversion term changes the answer materially, so the headline numbers should be read as a range:

| Scenario | Peak delinquency (chosen) | Peak delinquency (no mean reversion) | 9Q loss % EAD (chosen) | 9Q loss % EAD (no mean reversion) |
|---|---|---|---|---|
| Baseline | 3.46% | 3.07% | 8.6% | 7.9% |
| Adverse | 4.25% | 3.49% | 10.7% | 9.2% |
| Severely adverse | 5.11% | 3.98% | 12.9% | 10.7% |

### Reverse stress test

![Reverse stress test](reports/figures/reverse_stress.png)

The curve scales the severely adverse macro shock and the LGD add-on together (the add-on is capped at 1.5x its severe
value, which causes the visible kink). The 15% threshold is an illustrative assumption, not a regulatory number.

## Model

### Data

Six quarterly series, 1991Q1-2026Q3 (143 quarters after aggregation). Monthly series are averaged to quarters, and a quarter
needs all three months. One missing interior month (UNRATE, October 2025) is linearly interpolated, affecting one of 143 quarters.
The raw files are not redistributed; download them yourself with a free FRED API key.

| Variable | FRED series ID | Used as |
|---|---|---|
| Card delinquency rate | `DRCCLACBS` | target (level and change) |
| Card charge-off rate | `CORCCACBS` | loss link |
| Unemployment rate | `UNRATE` | driver (change) |
| Real GDP | `GDPC1` | driver (log growth) |
| Federal funds rate | `FEDFUNDS` | candidate driver (change) |
| House price index | `CSUSHPINSA` | candidate driver (log growth) |

Series IDs were verified to download on 2026-12-01 by `scripts/check_fred.py`; confirm titles and terms of use on
[fred.stlouisfed.org](https://fred.stlouisfed.org). `CSUSHPINSA` comes from a third-party index provider, which is one reason the data is not committed.

### Specification

`d_delinq(t) = c + b1 * d_unrate(t) + b2 * gdp_growth(t) + a * d_delinq(t-1) + g * delinq(t-1) + e(t)`

| Term | Coefficient | HAC s.e. | p-value |
|---|---|---|---|
| Change in unemployment rate (pp, same quarter) | +0.251 | 0.104 | 0.016 |
| Real GDP growth (%, same quarter) | -0.033 | 0.046 | 0.474 |
| Change in delinquency, previous quarter | +0.370 | 0.136 | 0.007 |
| Delinquency level, previous quarter (mean reversion) | -0.058 | 0.021 | 0.006 |
| Constant | +0.238 | 0.085 | 0.005 |

Production fit: 132 quarters, 2020Q1-2021Q4 excluded from estimation (pandemic support broke the usual link; see findings),
Newey-West standard errors with 4 lags.

Selection used only data up to 2015Q4 (97 quarters). 48 candidates were compared by BIC: three driver sets, one or two
lags, one or two autoregressive terms, optional seasonal dummies, optional lagged-level term. Models with no macro driver are benchmarks,
not candidates, because a stress model has to respond to the macro path.

| Rank | Specification | Parameters | BIC |
|---|---|---|---|
| 1 | `core2 L[0], AR [1], level` | 5 | -35.7 |
| 2 | `core2 L[0], AR [1, 2], level` | 6 | -34.0 |
| 3 | `no_hpi L[0], AR [1], level` | 6 | -31.6 |
| 4 | `no_hpi L[0], AR [1, 2], level` | 7 | -29.6 |
| 5 | `core2 L[0], AR [1]` | 4 | -29.1 |
| 6 | `all4 L[0], AR [1], level` | 7 | -28.2 |

### Residual diagnostics (production fit)

Durbin-Watson 2.11; Breusch-Godfrey (4 lags) p = 0.014; Breusch-Pagan p < 0.001;
Jarque-Bera p < 0.001. Residuals show autocorrelation at longer lags, heteroskedasticity and fat tails.
Newey-West standard errors address the first two for inference; the simulation bootstraps residuals, which keeps the fat tails but not the changing variance.

### Backtest

One-step-ahead, expanding window, refit on data strictly before each quarter, 2016Q1-2026Q3. These are *conditional*
forecasts: same-quarter macro values are treated as known, which is how a scenario model is used. RMSE in percentage points;
Diebold-Mariano p-values test equal squared-error accuracy against each benchmark.

| Model | Estimation sample | Test quarters (n) | Model RMSE | AR(1) RMSE (DM p) | Zero-change RMSE (DM p) |
|---|---|---|---|---|---|
| chosen | excl. pandemic | all quarters (43) | 0.526 | 0.117 (p=0.27) | 0.137 (p=0.28) |
| chosen | excl. pandemic | excl. 2020-2021 (35) | 0.076 | 0.067 (p=0.39) | 0.104 (p=0.13) |
| chosen | all data | all quarters (43) | 0.486 | 0.119 (p=0.33) | 0.137 (p=0.35) |
| chosen | all data | excl. 2020-2021 (35) | 0.073 | 0.070 (p=0.60) | 0.104 (p=0.04) |
| no mean reversion | excl. pandemic | all quarters (43) | 0.292 | 0.117 (p=0.28) | 0.137 (p=0.32) |
| no mean reversion | excl. pandemic | excl. 2020-2021 (35) | 0.077 | 0.067 (p=0.01) | 0.104 (p=0.01) |
| no mean reversion | all data | all quarters (43) | 0.271 | 0.119 (p=0.36) | 0.137 (p=0.40) |
| no mean reversion | all data | excl. 2020-2021 (35) | 0.072 | 0.070 (p=0.56) | 0.104 (p=0.01) |

Reading the table: a positive Diebold-Mariano statistic means the model is *less* accurate than the benchmark, so the
"no mean reversion" variant estimated without the pandemic is significantly worse than AR(1) in the last-but-one block.
Evidence that the chosen model beats the zero-change forecast is mixed (p = 0.04 when estimated on all data,
0.13 when the pandemic is excluded from estimation).

![Backtest](reports/figures/backtest.png)

### Loss translation

Expected loss is PD x LGD x EAD. The charge-off rate is already net of recoveries, so PD x LGD equals it by construction;
the LGD assumption therefore only splits that rate into a PD and an LGD, and changes the total only through the stress add-on.
The charge-off rate is modelled as a constant multiple k of last quarter's delinquency rate: median k = 1.25
(25th-75th percentile 1.02-1.40; least squares through the origin 1.19), excluding the pandemic quarters.
Exposure is held flat at $10bn.

## Validation findings

A self-review in the spirit of SR 11-7 themes (conceptual soundness, outcomes analysis, ongoing monitoring). It is not an independent
validation, and I wrote both the model and this review.

| # | Severity | Finding | Evidence | Status / mitigation |
|---|---|---|---|---|
| 1 | High | Stress response is understated for an unseen crisis | Fitted before 2007Q4, the model captures 23% of the 2007-10 rise; production fit captures 70% | Disclosed. Production fit includes 2007-10. Treat tail results as a lower-biased estimate; add a management overlay in real use |
| 2 | High | No accuracy gain over AR(1) at one step | RMSE 0.076 vs 0.067, DM p = 0.39 (ex-pandemic) | Disclosed. The model is justified by scenario sensitivity, not forecast accuracy |
| 3 | High | Linear model breaks under the pandemic | 2020Q2 one-step forecast +2.94 pp vs actual -0.24 pp | 2020-21 excluded from estimation; scenario inputs checked against the estimation range (all pass) |
| 4 | Medium | Model-specification uncertainty is large | Severe-scenario peak 5.11% vs 3.98% without mean reversion | Both reported; the chosen model is the more conservative one |
| 5 | Medium | Mean reversion lifts the baseline | Baseline delinquency drifts from 2.83% towards about 4.1%, while unit-root tests classify the level as non-stationary | Disclosed. A bounded rate is not literally a unit root, but the tests have low power around structural breaks |
| 6 | Medium | Residual diagnostics fail | BG p = 0.014; BP and JB p < 0.001 | HAC standard errors; residual bootstrap; bands may be too narrow in stress |
| 7 | Medium | Loss link is unstable across regimes | Median k 1.04 before 2010 vs 1.39 after | Sensitivity table across the inter-quartile range of k |
| 8 | Medium | The backtest is not a pristine hold-out | I added variants (seasonal terms, a mean-reversion term, smaller driver sets) after seeing a weak first backtest | Selection uses the 2015Q4 training window only and every variant is reported, but treat 2016+ as validation, not untouched test data |
| 9 | Low | Data quirks | One interpolated month (UNRATE, 2025-10); `hpi_growth` stationarity ambiguous (ADF p = 0.16) and dropped by BIC; latest-vintage FRED data, not real-time | Documented |
| 10 | Low | National aggregate, illustrative portfolio | Commercial-bank aggregate rates, not a real book; exposure flat; no seasonality in charge-offs | Out of scope; stated assumption |

### Limitations

- The scenarios are illustrative and self-built; the severe one is calibrated to a single historical episode.
- Macro coefficients rest on about 130 quarters, and only unemployment is statistically significant.
- Tail behaviour is the weakest part (findings 1, 3 and 6); the headline loss numbers are best read as a range.
- The portfolio is a commercial-bank aggregate with assumed exposure and LGD, not a real loan book, and exposure is held flat.
- FRED data is latest-vintage, not real-time, and the card rates are national aggregates.

### What I would monitor in production (proposed, not implemented)

Rolling one-step error against the AR(1) benchmark, stability of the unemployment coefficient on an expanding window, the charge-off to
delinquency ratio against its inter-quartile range, and scenario inputs against the estimation range, with a review trigger when any of them
leaves its band.

## Assumptions

| Assumption | Value | Basis |
|---|---|---|
| Exposure at default | $10bn, flat for nine quarters | Illustrative |
| Base LGD | 0.80 | Illustrative; replace with portfolio data |
| LGD add-on | +5 pp adverse, +10 pp severe | Illustrative recovery deterioration |
| Loss link k | 1.25 | Median historical ratio, ex-pandemic |
| Horizon | 9 quarters from 2026Q3 | Assumption (a typical stress-test horizon) |
| Peak timing | Quarter 7 (house prices quarter 8) | Assumption. The 2007-10 rise took about 12 quarters from the 2006Q4 low to the 2009Q4 peak, so this is a faster shock than history |
| Reverse-stress threshold | 15% of EAD | Illustrative loss-absorption capacity |
| Policy-rate floor | 0.1% | Assumption |

## How to run

```zsh
git clone https://github.com/jhanvik/stress-testing-model.git && cd stress-testing-model
uv sync                                          # install pinned dependencies
cp .env.example .env                             # then put your free FRED API key in .env
uv run python scripts/download_data.py           # download FRED series, build the quarterly panel
uv run python scripts/stationarity_report.py     # ADF + KPSS on levels and transformed series
uv run python scripts/fit_model.py               # specification search, diagnostics, backtests
uv run python scripts/run_scenarios.py           # scenarios, losses, sensitivity, reverse stress, replication
uv run streamlit run app/streamlit_app.py        # interactive dashboard
uv run pytest -q                                 # tests (synthetic data, no API key needed)
```

Everything the scripts write goes to `reports/` (CSV tables and PNG figures).

A Docker image for the dashboard is defined in `Dockerfile` (not built in CI). The data is not baked in; mount your own `data/` folder:

```zsh
docker build -t stress-testing-model .
docker run -p 8501:8501 -v "$(pwd)/data:/app/data" stress-testing-model
```

## Repository layout

```
src/stress_testing_model/
  data.py          FRED download, quarterly aggregation, panel
  stationarity.py  ADF + KPSS tests and the transformations they motivate
  model.py         specification grid, BIC selection, HAC fit, diagnostics, backtests, Diebold-Mariano
  scenarios.py     scenario paths, historical anchors, estimation-range check
  projection.py    simulated projections (coefficient + residual uncertainty), stress replication
  losses.py        loss link and PD x LGD x EAD
  pipeline.py      end-to-end engine, sensitivity, reverse stress test
  plots.py         figures
scripts/           download_data, stationarity_report, fit_model, run_scenarios
app/               Streamlit dashboard
tests/             unit tests on synthetic data (no network, no API key)
reports/           generated tables and figures
```

## Tests and CI

The tests use synthetic data, so they run without a FRED key. They cover look-ahead guards (a forecast for a date ignores later
data), the excluded-window logic, the Diebold-Mariano implementation, scenario transformations (consistency with the
estimation transforms), the projection recursion against a hand calculation, loss arithmetic, reverse-stress root finding,
and the dashboard (Streamlit's `AppTest`). GitHub Actions runs `ruff` and `pytest` on every push.

## Licence

MIT. See `LICENSE`. FRED data is subject to its own terms and is not included in this repository.
