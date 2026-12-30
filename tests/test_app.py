"""Tests for the website (app/): every page renders, and uploaded maps are checked properly."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
sys.path.insert(0, str(APP_DIR))

from maps import (  # noqa: E402
    MapError,
    auc_on_labels,
    check_features,
    check_labels,
    fit_simple_model,
    load_npy,
    predict_map,
    risk_classes,
    sample_upload,
    study_data,
)

streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def _page(app_dir, name):
    import sys

    sys.dont_write_bytecode = True
    sys.path.insert(0, app_dir)
    import views

    getattr(views, name)()


def _run_page(name):
    at = streamlit_testing.AppTest.from_function(_page, args=(str(APP_DIR), name), default_timeout=300)
    at.run()
    return at


def _problems(at):
    return [e.value for e in at.exception] + [e.value for e in at.error]


def test_findings_page_renders():
    at = _run_page("page_findings")
    assert not _problems(at)
    assert at.title[0].value == "Can a newer model draw better landslide risk maps?"


def test_try_page_draws_the_study_map():
    at = _run_page("page_try")
    assert not _problems(at)
    assert any("ROC-AUC" in m.value for m in at.markdown)


def test_method_page_renders():
    at = _run_page("page_method")
    assert not _problems(at)


def _npy(arr):
    b = io.BytesIO()
    np.save(b, arr)
    b.seek(0)
    return b


def test_wrong_shapes_are_refused_with_a_clear_message():
    with pytest.raises(MapError, match="rows, columns, 16"):
        check_features(np.zeros((20, 20, 3), dtype=np.float32))
    with pytest.raises(MapError, match="must be 20 x 20"):
        check_labels(np.zeros((5, 5), dtype=np.int16), (20, 20, 16))
    with pytest.raises(MapError, match="1 \\(landslide\\)"):
        check_labels(np.full((20, 20), 7, dtype=np.int16), (20, 20, 16))


def test_pickled_files_are_not_loaded():
    b = io.BytesIO()
    np.save(b, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    b.seek(0)
    with pytest.raises(MapError):
        load_npy(b, "map")


def test_sample_upload_round_trip():
    fb, lb = sample_upload()
    features = check_features(load_npy(io.BytesIO(fb), "map"))
    labels = check_labels(load_npy(io.BytesIO(lb), "labels"), features.shape)
    study_features, study_labels = study_data()
    prob, valid = predict_map(fit_simple_model(study_features, study_labels), features)
    assert valid.any() and np.nanmin(prob) >= 0 and np.nanmax(prob) <= 1
    cls = risk_classes(prob, valid)
    assert set(np.unique(cls[valid]).tolist()) == {0, 1, 2, 3, 4}
    assert auc_on_labels(prob, labels) > 0.9
