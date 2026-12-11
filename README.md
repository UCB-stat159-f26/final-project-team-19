# Does Berkeley police enforcement follow demand?

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/UCB-stat159-f26/final-project-team-19/HEAD)

**STAT 159 Final Project, Team 19:** Philip (@philipc22), Darren (@darrensolichin), Tiffany (@TiffanyYu91)
**Website:** https://ucb-stat159-f26.github.io/final-project-team-19 (Quarto, deployed with GitHub Pages)

## Motivation

Police stops are partly proactive (officers choose where and when to stop people) and partly reactive (a response to calls from the public and to reported crime). We use three datasets from the [Berkeley Police Transparency Hub](https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com) to ask how closely enforcement tracks demand in time.

1. **Q1: Do calls lead stops?** Cross-correlation of daily public calls and daily stops at lags 0 to 14 days, and a negative binomial regression of stops on lagged calls with day-of-week, month and year controls. *(Tiffany)*
2. **Q2: Does enforcement follow demand across the week?** Hour-of-week profiles of public calls, crime cases and stops, compared with the Jensen-Shannon divergence and week-block bootstrap intervals. *(Philip)*
3. **Q3: Do campus events change activity?** Calls, stops and crimes on Cal home football days, welcome periods, RRR week and finals week, compared with matched non-event days, using a negative binomial regression and a permutation test. *(Darren)*

All results are observational associations, not causal effects. See the main narrative notebook for assumptions and limitations.

## Results summary

* **Q1.** Stops recorded as responding to a call rise with same-day public calls (IRR 1.47 per 100 extra calls, 95% CI 1.22 to 1.77). Proactive stops, now 83% of stops in 2026 (up from 62% in 2021), show no clear association with calls on the same day or over the following week.
* **Q2.** Public calls and reported crime share a similar hour-of-week rhythm (Jensen-Shannon divergence 0.013, or 0.007 using exact crime times only). Stops diverge more (0.018 from calls), with about 15 stops per 100 public calls at 10 to 11 pm versus about 4 at 5 to 6 am.
* **Q3.** Public calls rise around campus events, most clearly in RRR week (+9%, Holm-adjusted p = 0.003), as does reported crime (+12%). Stops show no detectable change on any event type.

All findings are observational associations. See the main narrative notebook for methods, assumptions and limitations.

## Data

| Dataset | Hub source | Coverage used |
|---|---|---|
| Calls for Service | feature service `callsforservice_csv` | 2021-01-01 to 2026-05-26 |
| Crime Cases | feature service `Berkeley_PD_Cases_2016_to_Current` | same |
| Stop Data | CSV items "Stop Data (October 1, 2020 – December 31, 2023)" and "Stop Data (2024 - Current)" | same |

The study window is where all three overlap. Calls for Service starts on 2021-01-01, and the Stop Data file was last updated with stops through 2026-05-26. None of the datasets has a police beat field (Calls and Cases give block addresses only), so all analyses aggregate citywide by date and hour.

* `make data` downloads the raw files into `data/raw/`. They are about 90 MB, so they are git-ignored. URLs are in `src/fetch_data.py`.
* The cleaning notebooks write `data/processed/{stops,calls,crime}.csv`. These are committed, so the analysis notebooks run without downloading anything.
* `data/campus_events.csv` lists campus event windows (`event_type, start_date, end_date, term, flag`). Dates are inclusive Berkeley dates, built from the UC Berkeley academic calendar and the Cal football home schedule. `flag` marks `big_game`, `holiday_weekend` (campus emptier), and `inferred` (spring 2026 RRR and finals weeks, inferred from the registrar's rules). Rows with `holiday_closure` are excluded from the pool of control days.

### Data contract (every processed file)

| column | meaning |
|---|---|
| `timestamp` | Berkeley local time, no time zone |
| `date` | `YYYY-MM-DD` local date |
| `hour` | 0 to 23 |
| `dow` | 0 = Monday … 6 = Sunday |
| `beat` | always empty (no beat field in the source data); kept for a consistent schema |

These are created by `src.common.add_time_columns` and filtered with `src.common.restrict_window`. Dataset-specific columns:
* `calls.csv`: `public_initiated` (bool: `Source` is present and not "Officer Initiated", "On View" or "Traffic Stop"), plus `source`, `call_type`, `priority`
* `stops.csv`: one row per stop (not per person), `stop_id`, `resp_to_call` (bool)
* `crime.csv`: `case_number`, `incident_type`, `statute_type`, `block_address`, `on_the_hour`

## Repository layout

```
data/            raw/ (git-ignored), processed/, campus_events.csv
notebooks/       01_clean_stops  02_clean_calls  03_clean_crime
                 04_q1_calls_lead_stops  05_q2_hour_of_week  06_q3_campus_events
                 07_main_narrative  08_contributions_reflections
src/             common.py (Philip), stops_lag.py (Tiffany), calls_events.py (Darren), fetch_data.py
tests/           pytest tests, one file per src module
outputs/         figures/ and tables/ written by the notebooks and read by 07_main_narrative
_quarto.yml      website configuration; index.qmd is the home page
.github/         workflows/publish.yml renders and deploys the website
```

## Install, run, test

```bash
make env                    # create or update the conda env "bpd-final" from environment.yml
conda activate bpd-final
make data                   # download raw data from the Transparency Hub (a few minutes)
make test                   # run the pytest suite
make all                    # run every notebook in numeric order (also runs `make data` first)
```

On UC Berkeley Datahub, packages installed in a session may not persist, so run `make env` and choose the **Python (bpd-final)** kernel. On Binder, the environment is built from `environment.yml` automatically. Click the badge above.

Every stochastic step uses a fixed seed (159).

## Website

The website is built with Quarto from the stored notebook outputs (notebooks are not re-executed during the build). On every push to `main`, the GitHub Actions workflow `.github/workflows/publish.yml` renders it and deploys it to GitHub Pages. To preview it locally, run `quarto preview` from the repository root.

## License

Code: MIT. Text and figures: CC BY 4.0. Data: released by the Berkeley Police Department under its own terms. See [LICENSE](LICENSE).

## AI use

See [ai-documentation.txt](ai-documentation.txt).
