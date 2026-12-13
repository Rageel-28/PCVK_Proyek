# ML/test_training_model.py
import numpy as np
import training as T
from sklearn.pipeline import FeatureUnion

FRAME = [
    ("mie instan goreng", "Makanan"), ("nasi ayam", "Makanan"),
    ("air mineral", "Minuman"), ("teh botol", "Minuman"),
    ("sabun mandi", "Perawatan Diri"), ("sampo", "Perawatan Diri"),
]

def _fit():
    import pandas as pd
    frame = pd.DataFrame(FRAME, columns=["text", "kategori"])
    return T.build_model().fit(frame["text"], frame["kategori"])

def test_build_model_uses_logistic_regression():
    model = T.build_model()
    assert type(model.named_steps["clf"]).__name__ == "LogisticRegression"

def test_predict_proba_rows_sum_to_one():
    proba = _fit().predict_proba(["mie instan goreng"])
    assert np.isclose(proba.sum(), 1.0, atol=1e-9)

def test_predict_proba_is_not_saturated():
    """Posterior NB saturasi ~1.000; softmax LR harus memberi nilai antara."""
    proba = _fit().predict_proba(["mie instan goreng"]).max()
    assert 0.3 < proba < 1.0 - 1e-6


def test_build_svm_rbf_model_uses_union_features_and_rbf_kernel():
    model = T.build_svm_rbf_model()
    assert list(model.named_steps) == ["features", "clf"]
    features = model.named_steps["features"]
    assert isinstance(features, FeatureUnion)
    assert [name for name, _ in features.transformer_list] == ["word", "char_wb"]
    clf = model.named_steps["clf"]
    assert type(clf).__name__ == "SVC"
    assert clf.kernel == "rbf"
    assert clf.C == 10.0
    assert clf.gamma == "scale"


def test_model_variants_exposes_svm_rbf_without_changing_production_default():
    assert "svm_rbf" in T.MODEL_VARIANTS
    assert T.MODEL_VARIANTS["svm_rbf"] is T.build_svm_rbf_model
    # Baris laporan `lr_union` harus tetap regresi logistik: bila entri ini
    # tertukar, tabel perbandingan dan gerbang rilis membandingkan model lain.
    assert T.MODEL_VARIANTS["lr_union"] is T.build_model
    # Produksi tetap regresi logistik: varian baru tidak boleh menggantikannya.
    assert type(T.build_model().named_steps["clf"]).__name__ == "LogisticRegression"
