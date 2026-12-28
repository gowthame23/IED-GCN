# Methods and full results

The details behind the [README](../README.md). Every number here comes from the pipeline run, saved in [`reports/metrics.json`](../reports/metrics.json) and [`sql/outputs/`](../sql/outputs/).

## 1. What each part does

| File | What it does |
| --- | --- |
| `analytics/dq.py` | Checks the data with 8 rules (duplicates, near-duplicates, rough locations, missing deaths and injuries). Writes `reports/DATA_QUALITY_REPORT.md`. |
| `analytics/spatial.py` | Finds each event's country from its map point (Natural Earth borders), flips seasons for the southern half of the world, and finds big earthquakes nearby (USGS). |
| `analytics/stats.py` | Season tests (Rayleigh), finding when reporting changed (Pettitt), comparing triggers (Kruskal-Wallis, Mann-Whitney), and how uneven the data is (Gini, with 1,000 bootstrap samples). |
| `analytics/models.py` | Predicts deadly events (trained up to 2015, tested on 2016 to 2017), and compares the two IED-GCN versions over 5 runs each. |
| `scripts/run_pipeline.py` | Builds the SQLite database `data/analytical/landslides_dw.db`. |
| `sql/run_sql.py` | Runs the 5 SQL reports below. |

**The 5 SQL reports**

1. Events, deaths and rain share per year.
2. Which triggers are most common and most deadly.
3. Which countries have the most events and deaths.
4. The 15 deadliest events (Kedarnath 2013 with 5,000 deaths, Abi Barik 2014 with 2,100).
5. Which agencies report the most. Oregon's road agency alone filed 768 records.

**The 4 notebooks** go through the same steps: the data check, statistics, maps plus the death model, and the IED-GCN comparison.

## 2. Results on the NASA data

| Question | Result | Catch |
| --- | --- | --- |
| Were rows lost? | No: 11,033 in, 11,033 out | The records come from news and agency reports, 1988 to 2017 |
| How good is the country fill? | 99.72% right on 9,224 rows where the country was known. Filled 1,527 by map, 13 by name matching, 22 left unknown | 25.8% of locations are rough |
| When did reporting change? | A jump on 31 Oct 2006 (p = 4.4e-50). 87% of events are from 2010 to 2017 | Older "growth" is more reporting, not more landslides |
| Seasons | Summer has 1.53x more events than spring after flipping the southern half (chi2 = 400.7, p = 1.5e-86). Without the US, events peak around 29 July | |
| Missing deaths | 1,385 rows (12.6%) have no death count. Counting them as zero changes the "deadly" share from 25.3% to 22.1% | Most events kill nobody (median 0). Max is 5,000 |
| Rain vs other triggers | Rain-triggered events average 3.24 deaths vs 1.23 (Mann-Whitney p = 2.3e-20) | Small effect: CLES 0.545 |
| All 16 triggers | They differ (Kruskal-Wallis H = 554, p = 1.7e-108) | Trigger type alone explains little (epsilon squared 0.049) |
| How uneven by country | Gini 0.86 for events and 0.90 for deaths, across 148 countries | US: 32.7% of events, 0.3% of deaths. India: 13.6% of events, 23.4% of deaths |
| Predicting deadly events | Tested on 2016 to 2017 (2,387 events, 18.5% deadly). Random forest ROC-AUC 0.836, logistic regression 0.832, simple rule 0.571 | Rows with no death count were left out |

**Top triggers** (`sql/outputs/02_trigger_and_fatality_impact.csv`)

| Trigger | Events | Share of events | Deaths | Share of deaths | Deaths per event | Share that were deadly |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| downpour | 4,680 | 42.4% | 17,338 | 55.8% | 3.70 | 24.1% |
| rain | 2,592 | 23.5% | 3,683 | 11.9% | 1.42 | 19.8% |
| unknown | 1,691 | 15.3% | 858 | 2.8% | 0.51 | 9.2% |
| continuous rain | 748 | 6.8% | 3,572 | 11.5% | 4.78 | 22.9% |
| tropical cyclone | 561 | 5.1% | 2,883 | 9.3% | 5.14 | 37.8% |
| snowfall / snowmelt | 135 | 1.2% | 492 | 1.6% | 3.64 | 11.1% |
| monsoon | 129 | 1.2% | 726 | 2.3% | 5.63 | 45.7% |

## 3. IED-GCN re-run (`ied_gcn_project/`)

**Paper:** Li et al., *IED-GCN: An Internal and External Decoupled Graph Convolutional Network for Landslide Susceptibility Assessment*, IEEE Transactions on Geoscience and Remote Sensing, 2025.

**What I wrote:** both models are my PyTorch code, built from the paper.

- `paper_model.py` follows the paper: 16 input layers and Jenks breaks.
- `ours_model.py` is my variant. It one-hot encodes aspect, land use and rock type, and uses Jenks breaks on the logit scale.

They share the training code (`common.py`, `run_experiments.py`). The input is a 16-layer, 556 x 1885 map (`ied_gcn_project/data/features.npy`). It is **not** the paper's dataset, and where it came from wasn't recorded.

**Results on held-out areas (5 runs each):**

| Model | Kappa (mean ± sd) | AUC |
| --- | --- | --- |
| Paper version | 0.9691 ± 0.0309 | 0.99909 |
| My variant | 0.9777 ± 0.0123 | 0.99968 |
| Logistic regression | 0.9238 | 0.9949 |
| Random forest | 0.9408 | 0.9993 |

**Is my variant really better?** We can't say.

- The gap is +0.0086 kappa.
- A paired t-test gives p = 0.41, so the gap could be luck.
- An equivalence test (within ±0.02) gives p = 0.24, so we can't call them equal either.
- With 5 runs, only gaps above about 0.055 could be detected.

**Random vs area split:** switching from a random 70/30 pixel split to held-out areas lowers kappa by 0.020 (paper version) and 0.012 (my variant). Nearby pixels look alike, so a random split makes models look better than they are.

## 4. Power BI and Tableau files (`dashboard/`)

`scripts/run_pipeline.py` and `scripts/generate_dashboard_assets.py` write the CSV tables (`dim_date`, `dim_country`, `dim_trigger`, `dim_category`, and `fact_landslides`, which git ignores) to `dashboard/bi_exports/`. The Power BI project is `dashboard/pbip/landslide-risk-analytics.pbip`. See [`dashboard/POWERBI_BUILD_GUIDE.md`](../dashboard/POWERBI_BUILD_GUIDE.md) to open it.
