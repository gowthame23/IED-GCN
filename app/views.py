"""The three pages of the IED-GCN research website (see streamlit_app.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from style import hero, tag  # noqa: E402
from maps import (  # noqa: E402
    CLASS_COLORS,
    CLASS_NAMES,
    FACTORS,
    MAX_PIXELS,
    MapError,
    auc_on_labels,
    check_features,
    check_labels,
    class_image,
    density_table,
    fit_simple_model,
    load_npy,
    load_runs,
    npy_bytes,
    png_bytes,
    predict_map,
    prepare,
    risk_classes,
    sample_upload,
    study_data,
)

GITHUB = "https://github.com/gowthame23/IED-GCN"
ANALYSIS_GITHUB = "https://github.com/gowthame23/landslide-analysis"
PAPER = ("Li et al., *IED-GCN: An Internal and External Decoupled Graph Convolutional Network for "
         "Landslide Susceptibility Assessment*, IEEE Transactions on Geoscience and Remote Sensing, vol. 63, 2025")
PAPER_C, OURS_C, BASE_C = "#94a3b8", "#2563eb", "#f59e0b"
MODEL_NAMES = {"paper": "Paper's model (my rebuild)", "ours": "My variant"}


# ---------- data ----------

@st.cache_data(show_spinner=False)
def significance() -> dict:
    return json.loads((ROOT / "results" / "significance.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def runs() -> pd.DataFrame:
    return pd.DataFrame(load_runs())


@st.cache_resource(show_spinner="Loading the study map...")
def study():
    features, labels = study_data()
    _, valid = prepare(features)
    return features, labels, valid


@st.cache_resource(show_spinner="Training the simple model on the study map...")
def simple_model():
    features, labels, _ = study()
    return fit_simple_model(features, labels)


@st.cache_data(show_spinner=False)
def saved_class_map(model: str, split: str) -> np.ndarray:
    cls = np.load(ROOT / "results" / model / f"susceptibility_5class_{split}.npy").astype(np.int8)
    _, _, valid = study()
    cls[~valid] = -1
    return cls


def tidy(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", title_text=""))
    fig.update_xaxes(showgrid=False, title_text=None)
    fig.update_yaxes(gridcolor="#eef2f7")
    return fig


def legend_html() -> str:
    chips = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:14px">'
        f'<span style="width:14px;height:14px;background:rgb{tuple(int(v) for v in c)};display:inline-block;'
        f'margin-right:6px;border-radius:3px"></span>{n}</span>'
        for n, c in zip(CLASS_NAMES, CLASS_COLORS)
    )
    return chips + ('<span style="display:inline-flex;align-items:center"><span style="width:8px;height:8px;'
                    'background:#141414;display:inline-block;margin-right:6px;border-radius:50%"></span>'
                    'mapped landslide</span>')


# ---------- page 1: findings ----------

def page_findings():
    s = significance()
    r = runs()
    with hero():
        tag("RESEARCH · IIIT SRI CITY · JAN-APR 2026")
        st.title("Can a newer model draw better landslide risk maps?")
        st.markdown(
            "A landslide **risk map** colours every part of an area from *very low* to *very high* risk. "
            "I rebuilt a published deep learning model for these maps (**IED-GCN**) in PyTorch, made my own variant "
            "of it, and tested honestly whether my variant is better. Research done with **Prof. Arun P.V.** at "
            "IIIT Sri City (Jan to Apr 2026)."
        )
        st.caption(f"Paper: {PAPER}. IED-GCN is their model, not mine.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("My variant (kappa)", f"{s['ours_spatial_kappa']['mean']:.3f}", help="1.0 = perfect agreement")
        c2.metric("Paper's model (kappa)", f"{s['paper_spatial_kappa']['mean']:.3f}")
        c3.metric("Is the gap real? (t-test p)", f"{s['paired_ttest']['p_value']:.2f}",
                  help="Below 0.05 would mean a real difference. 0.41 means it could easily be luck.")
        c4.metric("Runs per model", f"{s['n_seeds']}")

    st.divider()
    st.subheader("The risk maps")
    st.markdown(
        "Both models looked at 16 layers of map information for each spot (slope, rainfall, rock type, land use, "
        "distance to rivers and roads...) over the Three Gorges area in China, and learned from places where "
        "landslides already happened. These maps are from the fair test, where whole areas were hidden during training."
    )
    _, labels, _ = study()
    left, right = st.columns(2)
    for col, model in [(left, "paper"), (right, "ours")]:
        col.markdown(f"**{MODEL_NAMES[model]}**")
        col.image(class_image(saved_class_map(model, "spatial"), labels), width="stretch")
    st.markdown(legend_html(), unsafe_allow_html=True)
    st.caption("A good map puts most landslides (black dots) in the red classes while keeping those classes small. "
               "My variant spreads the middle classes out more evenly, which was one of my two changes.")

    st.divider()
    st.subheader("Is my variant really better? I can't claim that.")
    sp = r[r.split == "spatial"].pivot(index="seed", columns="model", values="kappa")
    fig = go.Figure()
    fig.add_scatter(x=sp.index, y=sp["paper"], mode="lines+markers", name=MODEL_NAMES["paper"],
                    line=dict(color=PAPER_C, width=3))
    fig.add_scatter(x=sp.index, y=sp["ours"], mode="lines+markers", name=MODEL_NAMES["ours"],
                    line=dict(color=OURS_C, width=3))
    fig.update_layout(title="Score of each run on the fair test (kappa, 1.0 = perfect)",
                      xaxis=dict(title="Run (seed)", dtick=1), yaxis=dict(title="Kappa"))
    st.plotly_chart(tidy(fig), width="stretch")
    st.markdown(
        f"- My variant averages **{s['ours_spatial_kappa']['mean']:.3f}** and the paper's model "
        f"**{s['paper_spatial_kappa']['mean']:.3f}**: a gap of **{s['spatial_kappa_diff']:+.4f}**, mostly from one weak run "
        f"(seed 0) of the paper's model.\n"
        f"- A **paired t-test** gives **p = {s['paired_ttest']['p_value']:.2f}**. Anything above 0.05 means the gap "
        "could easily be luck.\n"
        f"- An **equivalence test** (are they within ±0.02?) gives p = {s['tost_equivalence']['p_value']:.2f}, so I "
        "can't call them equal either.\n"
        f"- With only 5 runs, a gap would need to be about **{s['minimum_detectable_effect_mde']:.3f}** to be detected. "
        "The honest answer is *not enough runs to tell*."
    )

    st.divider()
    st.subheader("Two other lessons")
    left, right = st.columns(2)
    agg = r.groupby(["model", "split"])["kappa"].mean().unstack()
    base = s["reference_classical_baselines"]
    drop = pd.DataFrame({
        "Model": [MODEL_NAMES["paper"], MODEL_NAMES["paper"], MODEL_NAMES["ours"], MODEL_NAMES["ours"],
                  "Logistic regression", "Logistic regression", "Random forest", "Random forest"],
        "Test": ["random pixels", "hidden areas"] * 4,
        "Kappa": [agg.loc["paper", "random"], agg.loc["paper", "spatial"], agg.loc["ours", "random"],
                  agg.loc["ours", "spatial"], base["logistic_regression_random"]["kappa"],
                  base["logistic_regression_spatial"]["kappa"], base["random_forest_random"]["kappa"],
                  base["random_forest_spatial"]["kappa"]],
    })
    fig = px.bar(drop, x="Model", y="Kappa", color="Test", barmode="group",
                 color_discrete_sequence=["#93c5fd", OURS_C], title="Random test vs hidden-area test")
    fig.update_yaxes(range=[0.88, 1.0])
    tidy(fig, 420).update_layout(legend=dict(y=-0.45, yanchor="top", x=0, xanchor="left"))
    left.plotly_chart(fig, width="stretch")
    left.markdown(
        "**1. Random tests flatter every model.** If test pixels are picked at random, they sit right next to "
        "training pixels and look almost the same, so every score goes up. Hiding whole areas is the fair test."
    )
    simple = pd.DataFrame({
        "Model": ["Logistic regression", "Random forest", MODEL_NAMES["paper"], MODEL_NAMES["ours"]],
        "Kappa": [base["logistic_regression_spatial"]["kappa"], base["random_forest_spatial"]["kappa"],
                  s["paper_spatial_kappa"]["mean"], s["ours_spatial_kappa"]["mean"]],
    })
    fig = px.bar(simple, x="Model", y="Kappa", color="Model", text_auto=".3f",
                 color_discrete_sequence=[BASE_C, "#fbbf24", PAPER_C, OURS_C],
                 title="Simple models vs the graph network (hidden-area test)")
    fig.update_yaxes(range=[0.88, 1.0])
    fig.update_layout(showlegend=False)
    right.plotly_chart(tidy(fig, 400), width="stretch")
    right.markdown(
        "**2. Simple models already do well here.** A plain random forest on the 16 layers reaches kappa "
        f"{base['random_forest_spatial']['kappa']:.2f}. This map is easy to separate, so it can't show much benefit "
        "from a graph network."
    )

    st.divider()
    st.subheader("Which map layers matter most")
    imp = s["reference_model_feature_importance"]
    factors = pd.DataFrame([{"Layer": FACTORS[int(k.split("_")[1]) - 1], "Importance": v}
                            for k, v in imp.items() if k.startswith("factor_")]).head(8)
    fig = px.bar(factors[::-1], x="Importance", y="Layer", orientation="h", color_discrete_sequence=[OURS_C],
                 title="Drop in score when a layer is shuffled (simple model)")
    st.plotly_chart(tidy(fig, 360), width="stretch")
    st.caption("Measured on the simple logistic regression, not the graph network. A bigger drop means the layer matters more.")
    st.info("Want to see a model draw a map? Open **Try a map** in the menu.")


# ---------- page 2: try a map ----------

def page_try():
    with hero():
        tag("DRAW A RISK MAP · NOTHING IS SAVED")
        st.title("Try a map")
        st.markdown(
            "Draw a landslide risk map with a model. Training the graph network takes a long time, far too long for a "
            "free web server, so this page uses the **simple model from the study**: a logistic regression trained on "
            "every labelled spot of the study map. On the fair test it scored kappa 0.92, against 0.97-0.98 for the "
            "graph networks."
        )
    choice = st.radio("Which map?", ["The study map (Three Gorges, China)", "Upload my own map"], horizontal=True)

    if choice.startswith("The study map"):
        features, labels, valid = study()
        with st.spinner("Drawing the map..."):
            prob, valid = predict_map(simple_model(), features)
            cls = risk_classes(prob, valid)
        left, right = st.columns(2)
        left.markdown("**Simple model (drawn just now)**")
        left.image(class_image(cls, labels), width="stretch")
        right.markdown("**My IED-GCN variant (saved result)**")
        right.image(class_image(saved_class_map("ours", "spatial"), labels), width="stretch")
        st.markdown(legend_html(), unsafe_allow_html=True)
        st.caption("The simple model's map uses five classes of equal area; the IED-GCN map uses the study's own classes.")
        show_results(prob, valid, cls, labels, "study map")
        return

    st.markdown(
        f"Upload a NumPy `.npy` file of shape **(rows, columns, 16)**: one layer per factor, in this order: "
        f"{', '.join(FACTORS)}. Up to {MAX_PIXELS:,} cells. Optionally add a labels `.npy` of shape (rows, columns) "
        "with 1 = landslide, 0 = no landslide, -1 = not labelled, to see how well the map does. **Nothing you upload is saved.**"
    )
    with st.expander("Don't have a map? Download a small piece of the study map to try"):
        fb, lb = sample_upload()
        c1, c2 = st.columns(2)
        c1.download_button("Download sample map (features)", fb, "sample_features.npy", width="stretch")
        c2.download_button("Download sample labels", lb, "sample_labels.npy", width="stretch")
    c1, c2 = st.columns(2)
    f_up = c1.file_uploader("Map layers (.npy)", type=["npy"])
    l_up = c2.file_uploader("Labels (.npy, optional)", type=["npy"])
    if f_up is None:
        st.info("Upload a map file to draw its risk map.")
        return
    try:
        features = check_features(load_npy(f_up, "map"))
        labels = check_labels(load_npy(l_up, "labels"), features.shape) if l_up is not None else None
        with st.spinner("Drawing the map..."):
            prob, valid = predict_map(simple_model(), features)
            if not valid.any():
                raise MapError("Every cell of this map is blank or missing.")
            cls = risk_classes(prob, valid)
    except MapError as e:
        st.error(str(e))
        return
    except Exception as e:  # noqa: BLE001 - never show a stack trace to visitors
        st.error(f"Something went wrong while reading this map ({type(e).__name__}). Please check its shape and try again.")
        return
    st.success(f"Read a {features.shape[0]} x {features.shape[1]} map with {int(valid.sum()):,} cells inside the area.")
    st.image(class_image(cls, labels), width="stretch")
    st.markdown(legend_html(), unsafe_allow_html=True)
    st.caption("Five classes, each covering a fifth of the area. Each layer is scaled to 0-1 first, as in the study.")
    show_results(prob, valid, cls, labels, "your map")


def show_results(prob, valid, cls, labels, what):
    if labels is not None and (labels == 1).any():
        auc = auc_on_labels(prob, labels)
        table = pd.DataFrame(density_table(cls, labels))
        top2 = table.iloc[3:]["Share of landslides"].sum()
        if auc is not None:
            st.markdown(f"**How well it does on the labelled spots of {what}:** ROC-AUC **{auc:.3f}** "
                        "(0.5 = coin flip, 1.0 = perfect). "
                        + ("These spots are the ones the model learned from, so this is not a fair test."
                           if what == "study map" else
                           "If your map is a piece of the study map (like the sample), those spots were used to train "
                           "the model, so the score is too kind."))
        st.markdown(f"The two highest classes cover 40% of the area and hold **{top2 * 100:.0f}%** of the mapped landslides.")
        long = table.melt(id_vars="Risk class", var_name="Measure", value_name="share")
        fig = px.bar(long, x="Risk class", y="share", color="Measure", barmode="group",
                     color_discrete_sequence=["#cbd5e1", "#dc2626"], title="Share of area vs share of landslides per class")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(tidy(fig, 340), width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("Download the map picture (.png)", png_bytes(class_image(cls, labels)), "risk_map.png",
                       "image/png", width="stretch")
    c2.download_button("Download the risk values (.npy)", npy_bytes(prob), "risk_probability.npy", width="stretch")


# ---------- page 3: how it works ----------

def page_method():
    s = significance()
    with hero():
        tag("PLAIN-WORDS EXPLAINER")
        st.title("How it works")
    st.subheader("The idea of IED-GCN, in plain words")
    st.markdown(
        "1. **Patches instead of pixels.** Neighbouring pixels that look alike are grouped into small patches "
        "(superpixels, about 10 pixels each).\n"
        "2. **Inside each patch (internal).** The pixels of a patch share information with each other, and the patch "
        "gets one summary of its 16 layers.\n"
        "3. **Between patches (external).** Each patch is linked to the patches it touches, and information is passed "
        "along those links over 4 layers, so a patch also learns from its surroundings. During training some links are "
        "randomly dropped so the model doesn't lean on any one neighbour.\n"
        "4. **Combine and predict.** The inside and between-patch summaries are added together and a small network "
        "gives each patch its risk of a landslide."
    )
    st.subheader("What I did")
    st.markdown(
        "- **Rebuilt the paper's model** in PyTorch from the paper's description.\n"
        "- **Made a variant with two changes:**\n"
        "  - Rock type, land use and aspect are categories, not numbers, so I one-hot encoded them. Otherwise "
        "\"rock type 3\" would count as three times \"rock type 1\".\n"
        "  - The risk classes are cut on the logit scale. On raw probabilities almost every patch sits near 0 or 1, "
        "which leaves the middle classes nearly empty.\n"
        "- **Trained both 5 times** (5 seeds) on two tests: random pixels, and hidden areas (the fair one).\n"
        "- **Added simple baselines** (logistic regression and random forest) to see how hard the task is.\n"
        f"- **Tested the gap with statistics:** paired t-test (p = {s['paired_ttest']['p_value']:.2f}), equivalence test, "
        "and the smallest gap 5 runs could detect."
    )
    st.subheader("Being honest about the data")
    st.markdown(
        "- The map covers the Zigui-Badong area of the Three Gorges Reservoir (Hubei, China), the same area as the paper.\n"
        "- It is **not** the paper's exact dataset, and who provided the files was not recorded. So my numbers can't be "
        "compared directly with the paper's published ones.\n"
        "- 1,523 landslide spots and 1,523 non-landslide spots are labelled; the rest of the map is not."
    )
    st.subheader("Links")
    st.markdown(
        f"- Code, results and notebook: [{GITHUB.replace('https://', '')}]({GITHUB})\n"
        f"- My separate data analysis of NASA's landslide records: [{ANALYSIS_GITHUB.replace('https://', '')}]({ANALYSIS_GITHUB})\n"
        f"- Paper: {PAPER}"
    )
