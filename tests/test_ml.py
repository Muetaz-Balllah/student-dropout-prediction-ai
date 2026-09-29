"""ML data rules from the instructor review: prediction point, split, candidates.

Owner: Mohammed Abuain (Integration & QA)
"""
from __future__ import annotations

import pytest

from ml.data import features_for, load_dataset
from ml.models import CANDIDATES


@pytest.fixture(scope="module")
def data():
    return load_dataset()


def test_enrolled_students_are_never_trained_or_tested_on(data):
    assert len(data.X_train) + len(data.X_test) == data.audit["labeled_rows"]
    assert data.audit["labeled_rows"] + len(data.unlabeled) == data.audit["rows"]


def test_split_is_stratified(data):
    assert abs(data.y_train.mean() - data.y_test.mean()) < 0.005


def test_train_and_test_do_not_overlap(data):
    assert set(data.X_train.index).isdisjoint(data.X_test.index)


def test_sem1_checkpoint_has_no_second_semester_columns(data):
    sem1 = features_for("sem1", data.raw)
    assert not [c for c in sem1 if "2nd sem" in c]
    assert len(sem1) == 30
    assert len(features_for("sem2", data.raw)) == 36


def test_financial_columns_can_be_dropped(data):
    slim = features_for("sem2", data.raw, drop_financial=True)
    assert "Debtor" not in slim and "Tuition fees up to date" not in slim


def test_every_candidate_fits_and_scores_probabilities(data):
    features = features_for("sem1", data.raw)
    X, y = data.X_train[features].head(400), data.y_train.head(400)
    for candidate in CANDIDATES:
        model = candidate.build(features).fit(X, y)
        p = model.predict_proba(data.X_test[features].head(5))[:, 1]
        assert ((p >= 0) & (p <= 1)).all(), candidate.name
