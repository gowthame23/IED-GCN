# Landslide analysis: findings

> **This is real data.** Everything here comes from the NASA Global Landslide Catalog (11,033 landslides).
> Every number below was produced by the code in this repo. The method details are in `docs/METHODS.md`.

## In short

I looked at 11,033 landslides from 1988 to 2017. I checked how much the catalog is shaped by *who reports*,
when landslides happen during the year, which causes are deadliest, and how my IED-GCN model compares with the
paper's model when the test areas are kept apart from the training areas.

## 1. Which years can we trust?

- **How:** a changepoint test (Pettitt) on the monthly counts.
- **Found:**
  - The catalog runs from `1988-11-07` to `2017-09-28`. Only 57 records are from 1988–2006; 10,976 are from 2007–2017.
  - The count jumps at **2006-10-31** (K = 28,257.00, p = 0.0000).
  - **2010–2017** holds **9,600 landslides (87.01%)**, so I use only those years for trends.
- **Why it matters:** the early years have few records because fewer people were reporting, not because there were fewer landslides.

## 2. Is there a landslide season?

- **How:** seasons flipped for the 1,159 landslides in the southern hemisphere, then a chi-square test and a
  circular test (Rayleigh) on the day of the year.
- **Found:**
  - Seasons are not even: χ² = 400.73, p = 0.0000.
  - **Summer** is the peak with 3,667 landslides, against 2,403 in the quietest season (**1.53x**).
  - Worldwide the pull toward one date is weak (R̄ = 0.06, Z = 42.75, p = 0.0000). The peak is **day 179.10 (late June)**.
  - **Without the United States** the pull is much stronger (R̄ = **0.22**, Z = 354.08, p = 0.0000), and the peak moves to **day 210.50 (late July)**: the South and Southeast Asian monsoon.

## 3. Which causes are deadliest?

- **How:** two questions kept apart: *did anyone die?* and *if so, how many?* Then a Kruskal-Wallis test across
  causes and a Mann-Whitney test for rain vs not rain, with bootstrap ranges.
- **Found:**
  - **Missing death counts matter:**
    - Counting only landslides with a reported number (N = 9,648): average **3.22** deaths, 25% had a death.
    - Treating missing as zero (N = 11,033): average **2.82** deaths, 22% had a death.
    - Among landslides with at least one death (N = 2,442): average **12.72**, median **3.00**, top 10% above **16.00**, top 5% above **31.00**.
  - **Causes differ, but only a little:** H = 554.35, p = 0.0000, ε² = 0.05 across 16 causes. The cause alone explains little of the difference in deaths. Pair-by-pair results are in `reports/metrics.json`.
  - **Rain vs not rain:** U = 11,033,020.00, p = 0.0000. Pick one rain landslide and one other at random: the rain one has more deaths **54.5%** of the time (95% range 52% to 57%).

## 4. Who reports, and who dies?

- **How:** filled in each landslide's country from its coordinates (Natural Earth borders; 99.72% match on the
  9,224 rows that already had a country). Gini scores with bootstrap ranges.
- **Found:**
  - Landslides are very uneven across countries: Gini **0.86** (95% range 0.74 to 0.91). Deaths even more: Gini **0.90** (0.84 to 0.92).
  - **United States:** **32.69%** of all landslides (3,607) but only **0.32%** of deaths (99.00).
  - **Oregon's road department** alone reported **816** landslides (**7.40%** of the catalog), with 2 deaths.
  - **India:** **13.61%** of landslides (1,502) but **23.38%** of deaths (7,262.00).
- **Takeaway:** a map of raw counts mostly shows where roads are watched closely, not where people are at risk.

## 5. Is my IED-GCN better than the paper's?

- **Setup:** I trained both models in `ied_gcn_project/` on the same data, superpixels, splits and 5 seeds.
  "Paper model" is my reimplementation of Li et al. (IEEE TGRS 2025). "My model" adds one-hot encoding for
  category factors and a different way to cut the map into risk classes. Numbers come from
  `results/{paper,ours}/run_{split}_s{seed}.json`.
- **Spatial split, 5 seeds:**
  - Paper model: kappa **0.9691 ± 0.0309**, AUC 0.9991 (95% range 0.9982 to 0.9997).
  - My model: kappa **0.9777 ± 0.0123**, AUC 0.9997 (95% range 0.9995 to 0.9999).
  - Difference: +0.0086 kappa, mostly from seed 0, where the paper model scored 0.916.
- **Is the gap real? No.**
  - Paired t-test (same areas per seed): t = 0.93, p = 0.41. Welch t-test: p = 0.59.
  - With 5 seeds, only a gap of about 0.055 kappa could be detected. The equivalence test at ±0.02 also fails (p = 0.24).
  - So the honest answer is: **not enough runs to tell.** I don't claim my model is better.
- **Random vs spatial split:** kappa drops by 0.0203 (paper) and 0.0117 (mine) when test areas are kept
  apart. Random splits look better than they should, because neighbouring pixels end up in both train and test.
- **Simple models do almost as well:** on the spatial split, logistic regression gets AUC 0.9949 / kappa 0.9238
  and random forest gets AUC 0.9993 / kappa 0.9408 on the raw 16 factors. This data is easy to separate, so it
  can't show much benefit from a graph network.

## 6. Can we guess early whether a landslide killed anyone?

- **Task:** guess whether a reported landslide caused any death, using only what is known when it is reported
  (cause, type, setting, size, month, hemisphere, location accuracy).
- **Data:** 1,385 landslides with no death count are left out, because "missing" is not the same as zero.
- **Split by time:** train up to 2015 (7,261), test on 2016–2017 (2,387; 18.5% had a death).
- **Results:**

| Model | ROC-AUC | F1 | Brier |
|---|---|---|---|
| Always guess "no death" | – | – | 0.19 (accuracy 0.81) |
| Simple hand-written rule | 0.57 | 0.32 | – |
| Logistic regression | **0.83** | 0.52 | 0.12 |
| Random forest | **0.84** | 0.56 | 0.12 |

- The random forest leans most on: setting above a road (0.16), small size (0.14), large size (0.12). This shows
  what the model uses, not what causes deaths.

## 7. Ideas I did not test

These are common explanations in research papers, but this catalog can't check them:
- Snowmelt and freeze-thaw may cause spring landslides in the mountains.
- Glacial lake floods may make some Himalayan landslides worse.
- Landslides in English-speaking cities may get more news coverage than rural ones.

## 8. Limits

1. The catalog is built from news and government reports. Remote landslides with no deaths are often missing.
2. 25.82% of records are only accurate to 25 km or worse, so small-area hotspot maps are blurry.
3. With 5 seeds, kappa differences smaller than about 0.055 can't be detected.
