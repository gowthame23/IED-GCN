"""Write notebooks/model_comparison.ipynb from the saved run files.

The finding text is filled in from results/significance.json, so it never drifts
from the numbers. Run analysis/significance.py first, then:

    python notebooks/make_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace notebooks/model_comparison.ipynb
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_IED = json.loads((ROOT / "results" / "significance.json").read_text(encoding="utf-8"))
_PAPER_SP = [
    json.loads(f.read_text(encoding="utf-8"))["metrics"]["kappa"]
    for f in sorted((ROOT / "results" / "paper").glob("run_spatial_s*.json"))
]


def md(source: str):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.strip().split("\n")]}


def code(source: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().split("\n")],
    }


def main():
    cells = [
        md(
            "# IED-GCN: my variant vs the paper's model, over 5 seeds\n\n"
            "**Paper:** *IED-GCN: An Internal and External Decoupled Graph Convolutional Network for Landslide Susceptibility Assessment*, Li et al., IEEE TGRS 2025.\n\n"
            "Both models were trained by me in this repo on the same raster data, superpixels, splits and seeds. "
            "\"Paper model\" means my reimplementation of the published architecture; \"our model\" (my variant) adds one-hot categorical factors and logit-based map classing. "
            "This notebook only reads the saved run files and asks: is the difference real or seed noise?"
        ),
        md("### Question 1: What did each seed score?"),
        code("""import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

results = Path('../results')
rows = []
for model in ['paper', 'ours']:
    for split in ['random', 'spatial']:
        for f in sorted((results / model).glob(f'run_{split}_s*.json')):
            d = json.loads(f.read_text())
            rows.append({'model': model, 'split': split, 'seed': d['seed'],
                         'auc': d['metrics']['auc'], 'kappa': d['metrics']['kappa']})
runs = pd.DataFrame(rows)
print(runs.pivot_table(index='seed', columns=['split', 'model'], values='kappa').round(4))"""),
        md(
            "> **Finding:** Seeds vary a lot on the spatial split. "
            f"The paper model ranges from {min(_PAPER_SP):.3f} to {max(_PAPER_SP):.3f} in kappa, so a single run would be misleading."
        ),
        md("### Question 2: Mean and spread per model and split"),
        code("""summary = runs.groupby(['split', 'model'])[['auc', 'kappa']].agg(['mean', 'std']).round(4)
print(summary)

with open('../results/significance.json') as f:
    ied = json.load(f)
assert abs(summary.loc[('spatial', 'ours'), ('kappa', 'mean')] - ied['ours_spatial_kappa']['mean']) < 1e-3"""),
        md(
            f"> **Finding:** On the spatial split, our model averages kappa {_IED['ours_spatial_kappa']['mean']:.4f} (std {_IED['ours_spatial_kappa']['std']:.4f}) "
            f"against {_IED['paper_spatial_kappa']['mean']:.4f} (std {_IED['paper_spatial_kappa']['std']:.4f}) for the paper model."
        ),
        md("### Question 3: Is the gap bigger than seed noise? (paired t-test)"),
        code("""sp = runs[runs.split == 'spatial'].pivot(index='seed', columns='model', values='kappa')
diff = sp['ours'] - sp['paper']
print("Per-seed difference (ours - paper):")
print(diff.round(4).to_string())
t = stats.ttest_rel(sp['ours'], sp['paper'])
print(f"Mean difference: {diff.mean():+.4f}")
print(f"Paired t = {t.statistic:.3f}, p = {t.pvalue:.3f}")"""),
        md(
            f"> **Finding:** Mean gap {_IED['spatial_kappa_diff']:+.4f}, paired t-test p = {_IED['paired_ttest']['p_value']:.2f}. "
            "Paired, because both models see the same spatial blocks for a given seed. "
            "With p far above 0.05, the gap is within seed noise: we cannot say our model is better."
        ),
        md("### Question 4: Could 5 seeds even detect a real difference?"),
        code("""tost = ied['tost_equivalence']
print(f"Smallest gap 5 seeds could reliably detect (MDE): {ied['minimum_detectable_effect_mde']:.4f}")
print(f"Equivalence test (TOST, margin +/-{tost['equivalence_margin_delta']}): p = {tost['p_value']:.3f}, equivalent = {tost['is_equivalent']}")"""),
        md(
            f"> **Finding:** With 5 seeds only a kappa gap of about {_IED['minimum_detectable_effect_mde']:.3f} or more could be detected, larger than the gap we saw. "
            "The equivalence test also fails, so the honest answer is \"not enough runs to tell\", not \"the models are equal\"."
        ),
        md("### Question 5: How do simple models on the raw factors do?"),
        code("""ref = ied['reference_classical_baselines']
table = pd.DataFrame([
    {'Model': 'Logistic Regression', 'Spatial AUC': ref['logistic_regression_spatial']['auc'], 'Spatial kappa': ref['logistic_regression_spatial']['kappa']},
    {'Model': 'Random Forest', 'Spatial AUC': ref['random_forest_spatial']['auc'], 'Spatial kappa': ref['random_forest_spatial']['kappa']},
    {'Model': 'Paper IED-GCN', 'Spatial AUC': ied['paper_spatial_auc']['mean'], 'Spatial kappa': ied['paper_spatial_kappa']['mean']},
    {'Model': 'Our IED-GCN', 'Spatial AUC': ied['ours_spatial_auc']['mean'], 'Spatial kappa': ied['ours_spatial_kappa']['mean']},
])
print(table.round(4).to_string(index=False))"""),
        md(
            f"> **Finding:** A plain Random Forest already reaches AUC {_IED['reference_classical_baselines']['random_forest_spatial']['auc']:.4f} and kappa {_IED['reference_classical_baselines']['random_forest_spatial']['kappa']:.4f}. "
            "The labels are easy to separate on this dataset, so it cannot show much benefit from a graph network."
        ),
        md("### Question 6: How much worse is the spatial split than the random split?"),
        code("""drop = ied['spatial_performance_drop_kappa']
print(f"Paper model kappa drop (random -> spatial): {drop['paper_model_drop']:.4f}")
print(f"Our model kappa drop (random -> spatial):   {drop['ours_model_drop']:.4f}")"""),
        md(
            "> **Finding:** Both models lose kappa when test areas are kept away from training areas. "
            "A random split lets nearby, almost identical pixels land in both train and test, which flatters every model; the spatial split is the fairer number to report."
        ),
        md("### Question 7: Seed-by-seed picture"),
        code("""fig, ax = plt.subplots(figsize=(7, 4))
for model, color in [('paper', '#0284c7'), ('ours', '#10b981')]:
    ax.plot(sp.index, sp[model], marker='o', color=color, label=f'{model} model')
ax.set_xlabel('Seed')
ax.set_ylabel('Spatial-split kappa')
ax.set_title('Kappa per seed, spatial split')
ax.legend()
plt.tight_layout()
plt.show()"""),
        md(
            "> **Finding:** Neither model wins on every seed, and the paper model's average is pulled down mostly by one weak seed."
        ),
        md("### Question 8: Summary"),
        code("""print(pd.DataFrame([
    {'Question': 'Is our variant better?', 'Answer': f"Not shown: gap {ied['spatial_kappa_diff']:+.4f}, p = {ied['paired_ttest']['p_value']:.2f}"},
    {'Question': 'Are 5 seeds enough?', 'Answer': f"No: smallest detectable gap {ied['minimum_detectable_effect_mde']:.3f}"},
    {'Question': 'Do simple baselines compete?', 'Answer': f"Yes: Random Forest spatial kappa {ref['random_forest_spatial']['kappa']:.3f}"},
]).to_string(index=False))"""),
        md(
            "> **Conclusion:** Reimplementing the paper worked: both models reach high scores under a strict spatial split. "
            "But on this dataset, with 5 seeds, the data does not support claiming one model beats the other, and simple baselines come close. "
            "Next steps would be more seeds and a harder, independent test region."
        ),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "notebooks" / "model_comparison.ipynb"
    out.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
