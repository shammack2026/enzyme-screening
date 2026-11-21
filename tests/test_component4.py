import numpy as np
import pandas as pd
import pytest

from src.component3_compatibility.features import DESCRIPTOR_NAMES, enzyme_descriptors
from src.component4_property.features import FEATURE_NAMES, enzyme_features, feature_matrix
from src.component4_property.predict import add_property
from src.component4_property.train import fit_model, load_meltome, mixed_split, score

SEQ_A = "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPF"
SEQ_B = "MGIKLPTLEDLREISKQFNLDLEDEELKSFLQLLKLQLESYERLDSLPDYTPRVKYQRTL"


# --- C3 feature reuse ---

def test_features_are_component3_features():
    """C4 must reuse C3's descriptors, not redefine them."""
    assert enzyme_features is enzyme_descriptors
    assert FEATURE_NAMES is DESCRIPTOR_NAMES
    assert np.array_equal(enzyme_features(SEQ_A), enzyme_descriptors(SEQ_A))


def test_feature_matrix_shape():
    matrix = feature_matrix([SEQ_A, SEQ_B])
    assert matrix.shape == (2, len(FEATURE_NAMES)) and np.isfinite(matrix).all()


# --- split logic ---

@pytest.fixture
def meltome():
    """Three clusters: c1 (3 members), c2 (2 members), c3 (1 member). Reps are *_rep."""
    rows = [
        ("c1_rep", SEQ_A, 50.0, "c1_rep"),
        ("c1_b", SEQ_A[:50], 52.0, "c1_rep"),
        ("c1_c", SEQ_A[:40], 48.0, "c1_rep"),
        ("c2_rep", SEQ_B, 70.0, "c2_rep"),
        ("c2_b", SEQ_B[:50], 72.0, "c2_rep"),
        ("c3_rep", SEQ_B[10:], 40.0, "c3_rep"),
    ]
    return pd.DataFrame(rows, columns=["seq_id", "sequence", "target", "cluster_center"])


def test_mixed_split_keeps_clusters_whole_and_tests_on_representatives(meltome):
    train, test = mixed_split(meltome, test_fraction=1 / 3, seed=0)
    assert not set(train["cluster_center"]) & set(test["cluster_center"])
    # test rows are only cluster representatives
    assert (test["seq_id"] == test["cluster_center"]).all()
    # train keeps every member of its clusters
    for cluster in train["cluster_center"].unique():
        assert (train["cluster_center"] == cluster).sum() == \
               (meltome["cluster_center"] == cluster).sum()
    assert len(train) + len(test) <= len(meltome)


def test_mixed_split_drops_sequences_shared_with_train():
    df = pd.DataFrame({
        "seq_id": ["a_rep", "b_rep", "b_dup"],
        "sequence": [SEQ_A, SEQ_A, SEQ_B],   # b_rep repeats a_rep's sequence
        "target": [50.0, 55.0, 60.0],
        "cluster_center": ["a_rep", "b_rep", "b_rep"],
    })
    train, test = mixed_split(df, test_fraction=0.5, seed=0)
    assert not set(test["sequence"]) & set(train["sequence"])


def test_mixed_split_is_deterministic(meltome):
    first = mixed_split(meltome, test_fraction=1 / 3, seed=1)[1]["seq_id"].tolist()
    second = mixed_split(meltome, test_fraction=1 / 3, seed=1)[1]["seq_id"].tolist()
    assert first == second


def test_load_meltome_rejects_wrong_columns(tmp_path):
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(path)
    with pytest.raises(ValueError, match="expected columns"):
        load_meltome(path)


def test_load_meltome_reads_expected_columns(tmp_path, meltome):
    path = tmp_path / "ok.parquet"
    meltome.assign(extra=1).to_parquet(path)
    out = load_meltome(path)
    assert list(out.columns) == ["seq_id", "sequence", "target", "cluster_center"]
    assert len(out) == len(meltome)


# --- train/predict smoke test ---

@pytest.fixture
def toy_model():
    """Synthetic sequences whose Tm rises with glycine content, so a tree can learn it."""
    rng = np.random.default_rng(0)
    sequences, targets = [], []
    for _ in range(60):
        n_gly = rng.integers(0, 40)
        sequences.append("G" * n_gly + "A" * (60 - n_gly))
        targets.append(40.0 + n_gly)
    X = feature_matrix(sequences)
    model = fit_model(X, np.array(targets), kind="rf", n_trees=20, seed=0)
    return {"model": model, "kind": "rf", "feature_names": FEATURE_NAMES}


def test_fit_and_score_recover_synthetic_signal(toy_model):
    sequences = ["G" * n + "A" * (60 - n) for n in (5, 15, 25, 35)]
    y = np.array([40.0 + n for n in (5, 15, 25, 35)])
    metrics = score(toy_model["model"], feature_matrix(sequences), y)
    assert set(metrics) == {"mae", "rmse", "r2"}
    assert metrics["r2"] > 0.8 and metrics["mae"] < 5


def test_fit_model_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown model"):
        fit_model(np.zeros((4, len(FEATURE_NAMES))), np.zeros(4), kind="linear")


def test_add_property_adds_numeric_column(toy_model):
    candidates = pd.DataFrame({
        "uniprot_id": ["P1", "P2"], "source_rhea_id": [1, 2],
        "similarity_score": [1.0, 0.5], "compatibility_score": [0.9, 0.3],
        "sequence": ["G" * 30 + "A" * 30, "A" * 60],
    })
    out = add_property(candidates, model=toy_model)
    assert list(out.columns) == [*candidates.columns, "predicted_tm"]
    assert out["predicted_tm"].notna().all()
    assert np.issubdtype(out["predicted_tm"].dtype, np.floating)
    assert out["predicted_tm"].between(20, 120).all()   # plausible Tm range
    # the glycine-rich sequence should score hotter, as the toy signal dictates
    assert out["predicted_tm"].iloc[0] > out["predicted_tm"].iloc[1]


def test_add_property_handles_missing_sequence(toy_model):
    out = add_property(pd.DataFrame({"uniprot_id": ["P1", "P2"],
                                     "sequence": [None, "A" * 60]}), model=toy_model)
    assert out["predicted_tm"].isna().tolist() == [True, False]


def test_add_property_on_empty_candidates(toy_model):
    out = add_property(pd.DataFrame({"uniprot_id": [], "sequence": []}), model=toy_model)
    assert out.empty and "predicted_tm" in out.columns
    assert np.issubdtype(out["predicted_tm"].dtype, np.floating)


def test_add_property_requires_sequence_column(toy_model):
    with pytest.raises(ValueError, match="add_sequences"):
        add_property(pd.DataFrame({"uniprot_id": ["P1"]}), model=toy_model)


def test_add_property_preserves_row_order_and_index(toy_model):
    candidates = pd.DataFrame({"uniprot_id": ["P1", "P2", "P3"],
                               "sequence": ["A" * 60, "G" * 60, "A" * 30 + "G" * 30]},
                              index=[7, 8, 9])
    out = add_property(candidates, model=toy_model)
    assert out.index.tolist() == [7, 8, 9]
    assert out["uniprot_id"].tolist() == ["P1", "P2", "P3"]
