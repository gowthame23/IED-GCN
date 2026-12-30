"""Map helpers for the IED-GCN website: reading uploaded maps, the simple model, and drawing.

No torch here: the website uses the saved IED-GCN results and, for new maps, the
logistic regression baseline from the study (training the graph network takes far
too long for a free web server).
"""

import io
import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FACTORS = ["aspect", "elevation", "fault", "landuse", "lithology", "ndvi", "plan curvature", "profile curvature",
           "rainfall", "distance to river", "distance to road", "roughness", "slope", "SPI", "terrain", "TWI"]
CLASS_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
CLASS_COLORS = np.array([[26, 152, 80], [145, 207, 96], [254, 224, 139], [252, 141, 89], [215, 48, 39]], dtype=np.uint8)
MAX_PIXELS = 2_500_000


class MapError(ValueError):
    """A problem with an uploaded map that the user can fix. The message is shown as is."""


def load_npy(file, what: str) -> np.ndarray:
    """Read an uploaded .npy safely (no pickled objects)."""
    try:
        arr = np.load(file, allow_pickle=False)
    except Exception as e:  # noqa: BLE001
        raise MapError(f"The {what} file is not a NumPy .npy array I can read ({type(e).__name__}).") from e
    if not isinstance(arr, np.ndarray) or not np.issubdtype(arr.dtype, np.number):
        raise MapError(f"The {what} file must hold numbers.")
    return arr


def check_features(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 3 or arr.shape[2] != 16:
        raise MapError(f"The map must have the shape (rows, columns, 16): one layer per factor. Yours is {arr.shape}.")
    if arr.shape[0] * arr.shape[1] > MAX_PIXELS:
        raise MapError(f"The map has {arr.shape[0] * arr.shape[1]:,} cells; the limit here is {MAX_PIXELS:,}.")
    if arr.shape[0] < 10 or arr.shape[1] < 10:
        raise MapError("The map is too small (at least 10 x 10 cells).")
    return arr.astype(np.float32)


def check_labels(arr: np.ndarray, shape) -> np.ndarray:
    if arr.shape != tuple(shape[:2]):
        raise MapError(f"The labels must be {shape[0]} x {shape[1]} to match the map. Yours are {arr.shape}.")
    values = set(np.unique(arr).tolist())
    if not values <= {-1, 0, 1}:
        raise MapError("Labels must be 1 (landslide), 0 (no landslide) or -1 (not labelled).")
    return arr.astype(np.int16)


def prepare(features: np.ndarray):
    """Scale every layer to 0..1 (as the study does) and find the cells inside the study area.

    Cells where every layer is blank (0 after scaling) or any layer is missing are outside.
    """
    f = features.astype(np.float32, copy=True)
    missing = ~np.isfinite(f).all(axis=-1)
    f[~np.isfinite(f)] = np.nan
    lo = np.nanmin(f, axis=(0, 1), keepdims=True)
    hi = np.nanmax(f, axis=(0, 1), keepdims=True)
    f = (f - lo) / np.maximum(hi - lo, 1e-8)
    f = np.nan_to_num(f, nan=0.0)
    valid = ~(f == 0).all(axis=-1) & ~missing
    return f, valid


def study_data():
    features = np.load(ROOT / "data" / "features.npy")
    labels = np.load(ROOT / "data" / "labels.npy")
    return features, labels


def fit_simple_model(features: np.ndarray, labels: np.ndarray):
    """The study's logistic regression baseline, trained on every labelled cell."""
    f, _ = prepare(features)
    rr, cc = np.where(labels >= 0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(f[rr, cc, :], labels[rr, cc].astype(int))
    return model


def predict_map(model, features: np.ndarray):
    f, valid = prepare(features)
    prob = np.full(valid.shape, np.nan, dtype=np.float32)
    prob[valid] = model.predict_proba(f[valid])[:, 1]
    return prob, valid


def risk_classes(prob: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Five classes with an equal share of the area each (quintiles of the risk)."""
    cls = np.full(prob.shape, -1, dtype=np.int8)
    if valid.any():
        cuts = np.quantile(prob[valid], [0.2, 0.4, 0.6, 0.8])
        cls[valid] = np.searchsorted(cuts, prob[valid], side="right").astype(np.int8)
    return cls


def class_image(cls: np.ndarray, labels: Optional[np.ndarray] = None, max_width: int = 1400) -> Image.Image:
    """Colour picture of a 5-class map; white outside the area; black dots on mapped landslides."""
    rgb = np.full(cls.shape + (3,), 255, dtype=np.uint8)
    inside = cls >= 0
    rgb[inside] = CLASS_COLORS[cls[inside]]
    if labels is not None:
        rgb[labels == 1] = (20, 20, 20)
    img = Image.fromarray(rgb)
    if img.width > max_width:
        img = img.resize((max_width, round(img.height * max_width / img.width)), Image.NEAREST)
    return img


def density_table(cls: np.ndarray, labels: np.ndarray):
    """Share of area vs share of landslides in each class (a good map puts most landslides in few cells)."""
    inside = cls >= 0
    rows = []
    hits = (labels == 1) & inside
    for k, name in enumerate(CLASS_NAMES):
        area = float((cls == k).sum() / max(1, inside.sum()))
        share = float(((cls == k) & hits).sum() / max(1, hits.sum()))
        rows.append({"Risk class": name, "Share of area": area, "Share of landslides": share})
    return rows


def auc_on_labels(prob: np.ndarray, labels: np.ndarray) -> Optional[float]:
    mask = (labels >= 0) & np.isfinite(prob)
    y = labels[mask]
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, prob[mask]))


def sample_upload() -> tuple[bytes, bytes]:
    """A small piece of the study map (features + labels) for visitors to try the upload."""
    features, labels = study_data()
    r0, r1, c0, c1 = 150, 450, 700, 1300
    fb, lb = io.BytesIO(), io.BytesIO()
    np.save(fb, features[r0:r1, c0:c1, :])
    np.save(lb, labels[r0:r1, c0:c1])
    return fb.getvalue(), lb.getvalue()


def npy_bytes(arr: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, arr)
    return b.getvalue()


def png_bytes(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


def load_runs():
    rows = []
    for model in ["paper", "ours"]:
        for split in ["random", "spatial"]:
            for f in sorted((ROOT / "results" / model).glob(f"run_{split}_s*.json")):
                d = json.loads(f.read_text(encoding="utf-8"))
                rows.append({"model": model, "split": split, "seed": d["seed"],
                             "auc": d["metrics"]["auc"], "kappa": d["metrics"]["kappa"]})
    return rows
