# IED-GCN: landslide risk maps, re-built and tested

A research project done with Prof. Arun P.V. at IIIT Sri City (Jan to Apr 2026).

I re-built a published deep learning model for landslide risk maps in PyTorch, made my own variant of it, and tested whether my variant is really better.

**Paper:** Li et al., *IED-GCN: An Internal and External Decoupled Graph Convolutional Network for Landslide Susceptibility Assessment*, IEEE Transactions on Geoscience and Remote Sensing, vol. 63, 2025. IED-GCN is their model, not mine.

My separate data analysis of NASA's landslide records is in its own repo: [gowthame23/landslide-analysis](https://github.com/gowthame23/landslide-analysis).

## Website

**Live site:** https://ied-gcn-gowtham.streamlit.app (no login)

- **Findings:** the risk maps, the score of every run, the t-test in plain words, and which map layers matter most.
- **Try a map:** draw a risk map for the study area, or upload your own 16-layer map (`.npy`, with optional labels) and get its risk map, a score if you add labels, and downloads. Training the graph network takes far too long for a free web server, so this page uses the study's simple model (logistic regression). Nothing you upload is saved.
- **How it works:** the idea of IED-GCN, my two changes, and the data caveats.

The site is in `app/` (Streamlit). Run it with `streamlit run app/streamlit_app.py`; it opens in your browser.

## The idea in plain words

A landslide risk map colours every part of an area from "very low" to "very high" risk. The model looks at 16 layers of map information for each spot (slope, height, rainfall, rock type, land use, distance to rivers and roads, and so on) and learns from places where landslides already happened.

IED-GCN groups neighbouring pixels into small patches (superpixels) and links the patches into a graph, so each patch can learn from its neighbours. The graph network then predicts the risk of each patch.

| Risk map: paper version | Risk map: my variant |
| :---: | :---: |
| ![Paper model risk map](results/paper/susceptibility_map_spatial.png) | ![My variant risk map](results/ours/susceptibility_map_spatial.png) |

## What I did

1. **Re-built the paper's model** in PyTorch from the paper's description (`paper_model.py`).
2. **Made a variant** (`ours_model.py`) with two changes:
   - Rock type, land use and aspect are categories, not numbers, so I one-hot encode them. Otherwise "rock type 3" would count as three times "rock type 1".
   - The map's risk classes are cut on the logit scale. On raw probabilities almost every patch sits near 0 or 1, which leaves the middle classes nearly empty.
3. **Trained both 5 times each** (5 seeds) on two kinds of split:
   - **random:** a random 70/30 split of the pixels;
   - **spatial:** whole areas held out for testing, which is the fairer test.
4. **Added simple baselines** (logistic regression and random forest on the raw 16 layers) to see how hard the task really is.
5. **Tested the gap with statistics** (`analysis/significance.py`): a paired t-test, an equivalence test and the smallest gap 5 runs could detect.

## Results (held-out areas, 5 runs each)

| Model | Kappa (mean ± sd) | AUC |
| --- | --- | --- |
| Paper version | 0.9691 ± 0.0309 | 0.99909 |
| My variant | 0.9777 ± 0.0123 | 0.99968 |
| Logistic regression | 0.9238 | 0.9949 |
| Random forest | 0.9408 | 0.9993 |

Kappa measures how often the predicted class matches the real one, after removing matches you would get by chance (1 = perfect). Here ± is the sample standard deviation; the tables in `results/*.md` use the population version, so their ± is slightly smaller.

**Is my variant really better? I can't claim that.**

- The gap is +0.0086 kappa, mostly from one weak run (seed 0) of the paper version.
- A paired t-test gives **p = 0.41**, so the gap could easily be luck.
- An equivalence test (within ±0.02) gives p = 0.24, so I can't call them equal either.
- With 5 runs, only gaps above about 0.055 could be detected. More runs would be needed.

**Other lessons:**

- **Random splits flatter every model.** Moving from a random split to held-out areas lowers kappa by 0.020 (paper version) and 0.012 (my variant). Nearby pixels look alike, so a random split puts near-copies in both train and test.
- **Simple models already do well on this map.** A random forest reaches kappa 0.94, so this data can't show much benefit from a graph network.

The full numbers are in `results/comparison.md` and `results/significance.json`, and the notebook `notebooks/model_comparison.ipynb` walks through them step by step.

## The data

A 556 x 1885 grid (28.5 m cells) with 16 layers per cell, plus landslide labels (`data/`). The grid covers the Zigui-Badong area of the Three Gorges Reservoir in Hubei, China: the same study area as the paper.

It is **not** the paper's exact dataset, and who provided the files was not recorded. So my numbers are not directly comparable with the paper's published ones. See [data/README.md](data/README.md).

## What's where

| Path | What it is |
| --- | --- |
| `common.py` | Shared code: superpixels, graph building, training loop, metrics, map classes |
| `paper_model.py` | The paper's model, as I re-built it |
| `ours_model.py` | My variant |
| `run_experiments.py` | Trains a model for 5 seeds on both splits and saves the results |
| `run_paper.py`, `run_ours.py`, `run_compare.py` | One-click runs: train each model, then build `results/comparison.md` |
| `compare.py` | Builds `results/comparison.md` from the saved runs (`run_compare.py` calls it) |
| `analysis/significance.py` | The statistics: t-tests, equivalence test, smallest detectable gap |
| `notebooks/` | The comparison notebook and the script that writes it |
| `results/` | Every run's scores, the risk maps and the comparison tables |
| `app/` | The website: findings, try a map, how it works |
| `tests/` | Checks that the saved results, the statistics, the notebook and the website agree |

## Run it

You need Python 3.12.

**Check the results and statistics (no GPU, a few seconds):**

```powershell
py -3.12 -m venv ..\ied-venv
..\ied-venv\Scripts\Activate.ps1
pip install -r requirements-analysis.txt
python analysis/significance.py
python -m pytest tests -v
streamlit run app/streamlit_app.py
```

**Re-train the models (CPU is enough, but it takes a while):**

```powershell
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python run_paper.py
python run_ours.py
python run_compare.py
```

## Timeline

- **Jan to Apr 2026:** the research with Prof. Arun P.V. (my only project at the time).
- **May 2026:** research code put on GitHub.
- **Oct to Nov 2026:** cleaned up the model code and added how-to-reproduce notes.
- **28 Dec 2026:** my NASA landslide data analysis was added to this repo.
- **30 Dec 2026:** that analysis moved to its own repo ([landslide-analysis](https://github.com/gowthame23/landslide-analysis)), and this repo went back to being only the research. The statistics that compare the two models moved here as `analysis/significance.py`.
