# Landslide Risk Analysis

Two pieces of work on landslides:

1. **Data analysis** of NASA's global landslide records (11,033 real events, 1988 to 2017). Where do landslides happen, when, what triggers them, and how good is the data?
2. **A research re-run** of IED-GCN, a published deep learning model for landslide risk maps, done with Prof. Arun P.V. at IIIT Sri City.

The full method details are in [docs/METHODS.md](docs/METHODS.md).

## Screenshots

The dashboards open straight from your computer: `dashboard/index.html` and the two map files next to it.

| Overview | Reporting bias | Model check |
| :---: | :---: | :---: |
| ![Overview](docs/screenshots/dashboard_overview.png) | ![Reporting bias](docs/screenshots/reporting_bias_gini.png) | ![Model check](docs/screenshots/model_evaluation.png) |

## What it does

- **Checks data quality** with 8 rules. It found 307 near-duplicate records and 2,849 events with only a rough location.
- **Fills in missing countries** (1,527 of them) by checking which country's border each point falls inside. Tested on rows where the country was known, this was right 99.7% of the time.
- **Runs statistics:** season patterns (with seasons flipped for the southern half of the world), when the reporting changed over time, and which triggers are deadliest.
- **Builds a small SQL database** with 5 SQL reports.
- **Makes dashboards:** an HTML dashboard, two maps, and Power BI and Tableau files.
- **Predicts deadly events** and **checks the IED-GCN results** with proper statistics.

## How it's built

| Part | Tools |
| --- | --- |
| Data and stats | Python, pandas, NumPy, SciPy |
| Maps | GeoPandas, Shapely, Folium |
| Models | scikit-learn, PyTorch (IED-GCN) |
| Database | SQLite and SQL |
| Dashboards | Plotly, Power BI, Tableau |
| Tests | pytest |

```mermaid
flowchart LR
    Raw["NASA data"] --> Clean["Clean and check"]
    Clean --> DB["SQLite"]
    DB --> Stats["SQL and statistics"]
    DB --> Models["Models"]
    Stats --> Dash["Dashboards"]
    Models --> Dash
```

A few choices worth explaining:

- **Test on new areas, not random pixels.** With a random split, the test pixels sit right next to the training pixels, so the model looks almost perfect (kappa about 0.99). Holding out whole areas gives a fairer score.
- **Don't pick a winner from noise.** With only 5 runs per model, a small gap between two models can be luck. So a paired t-test and an equivalence test check whether the gap is real.
- **Check when reporting changed before reading trends.** The records jump in late 2006 because reporting changed, not because the climate did. Trend results use 2010 to 2017 only.
- **"Unknown deaths" is not "zero deaths".** Missing death counts are kept apart from real zeros.

## What I found

Each result comes with its catch:

- **The data is very uneven.** The US has 33% of the recorded events but only 0.3% of the deaths. India has 14% of the events and 23% of the deaths. *Catch:* this shows who records landslides (US road agencies log a lot), not only where they happen.
- **Landslides peak in late July** outside the US, in the monsoon season. *Catch:* about a quarter of the locations are rough.
- **Deadly events can be predicted for future years.** Trained on data up to 2015 and tested on 2016 to 2017, a random forest scored ROC-AUC 0.84, against 0.57 for a simple rule. *Catch:* events with no death count were left out.
- **Rain-triggered landslides kill more on average** (3.2 vs 1.2 deaths), but the effect is small. A few disasters, like Kedarnath in 2013, pull the averages up.
- **IED-GCN: my variant vs the paper's model.** On held-out areas the scores were kappa 0.978 vs 0.969. The t-test (p = 0.41) shows this gap could be luck. Simple models (random forest, logistic regression) already score very high on this map, so the deep model adds little here.

## Run it

You need Python 3.12.

```powershell
py -3.12 -m venv ..\landslide-venv
..\landslide-venv\Scripts\Activate.ps1
pip install -r requirements-analytics.txt
python run_all.py
python -m pytest tests_analytics -v
```

`run_all.py` runs everything: cleaning, the database, statistics, models, dashboards and notebooks. Last run: it finished with no errors, and all 8 tests passed.

## Data and credit

- **Landslide events:** NASA Global Landslide Catalog. This is real data, and public domain. See [data/SOURCE.md](data/SOURCE.md).
- **Map borders and earthquakes:** Natural Earth and USGS (both public domain).
- **IED-GCN is not my model.** It comes from Li et al., *IED-GCN: An Internal and External Decoupled Graph Convolutional Network for Landslide Susceptibility Assessment*, IEEE Transactions on Geoscience and Remote Sensing, 2025. I re-built it in PyTorch (`ied_gcn_project/paper_model.py`), made one variant (`ours_model.py`), and tested both.
- The map data used for IED-GCN (`ied_gcn_project/data/`) is **not** the paper's original dataset, and its original source wasn't recorded.

## Timeline

- **Jan to Apr 2026:** IED-GCN research with Prof. Arun P.V. (my only project at the time).
- **May 2026:** research code put on GitHub.
- **Oct to Nov 2026:** cleaned up the model code and added how-to-reproduce notes. On GitHub with its dates.
- **Late Nov to Dec 2026:** the NASA data analysis, database and dashboards. I did this on my laptop and pushed it to GitHub on 28 Dec, split into commits by topic.
