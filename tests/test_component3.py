import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.component2_similarity.build_index import reaction_fingerprint
from src.component2_similarity.candidates import ReactionIndex
from src.component3_compatibility.dataset import (
    build_dataset, grouped_split, load_pairs, reaction_bit_lookup, reaction_neighbours,
)
from src.component3_compatibility.features import (
    DESCRIPTOR_NAMES, descriptor_matrix, enzyme_descriptors, fold_bits, pair_features,
)
from src.component3_compatibility.predict import (
    add_compatibility, flag_in_domain, normalize_rhea_ids,
)
from src.component3_compatibility.train import featurize

SEQ = "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPF"

ESTER = (["CCOC(C)=O", "O"], ["CC(=O)O", "CCO"])
PROPYL_ESTER = (["CCCOC(C)=O", "O"], ["CC(=O)O", "CCCO"])
BUTYL_ESTER = (["CCCCOC(C)=O", "O"], ["CC(=O)O", "CCCCO"])
ALCOHOL_OX = (["CCO", "O=O"], ["CC=O", "OO"])


@pytest.fixture(scope="module")
def mini_index():
    reactions = {1: ESTER, 2: PROPYL_ESTER, 3: BUTYL_ESTER, 4: ALCOHOL_OX}
    fps = np.array([reaction_fingerprint(".".join(r) + ">>" + ".".join(p))
                    for r, p in reactions.values()])
    return ReactionIndex(
        fps=np.packbits(fps, axis=1), rhea_ids=np.array(list(reactions)),
        pair_rhea=np.array([1, 4]), pair_uniprot=np.array(["P1", "P4"]),
        n_bits=fps.shape[1], radius=3,
    )


@pytest.fixture
def pairs():
    # P1 does reactions 1 and 2; P2 does 3; P3 does 4
    return pd.DataFrame({
        "uniprot_id": ["P1", "P1", "P2", "P3"],
        "rhea_id": [1, 2, 3, 4],
        "sequence": [SEQ, SEQ, SEQ[:40], SEQ[10:]],
    })


# --- features ---

def test_enzyme_descriptors():
    desc = enzyme_descriptors(SEQ)
    assert desc.shape == (len(DESCRIPTOR_NAMES),) and np.isfinite(desc).all()
    assert desc[0] == len(SEQ)
    assert desc[DESCRIPTOR_NAMES.index("non_standard_fraction")] == 0
    fractions = desc[DESCRIPTOR_NAMES.index("frac_A"):]
    assert fractions.sum() == pytest.approx(1.0, abs=1e-5)


def test_descriptors_tolerate_nonstandard_residues():
    desc = enzyme_descriptors(SEQ[:20] + "XUZBO")
    assert np.isfinite(desc).all()
    assert desc[0] == 25  # length counts the real sequence
    assert desc[DESCRIPTOR_NAMES.index("non_standard_fraction")] == pytest.approx(0.2)
    assert np.isfinite(enzyme_descriptors("XXX")).all()
    assert (enzyme_descriptors("") == 0).all()


def test_descriptor_matrix_caches_repeats():
    cache = {}
    matrix = descriptor_matrix([SEQ, SEQ, SEQ[:30]], cache)
    assert matrix.shape == (3, len(DESCRIPTOR_NAMES)) and len(cache) == 2
    assert (matrix[0] == matrix[1]).all()


def test_fold_bits():
    bits = np.array([[1, 0, 0, 1, 0, 0, 0, 0]], dtype=np.uint8)
    assert fold_bits(bits, 4).tolist() == [[1, 0, 0, 1]]
    assert fold_bits(bits, 8) is bits
    with pytest.raises(ValueError):
        fold_bits(bits, 3)


def test_pair_features_layout():
    X = pair_features(np.ones((2, 5), dtype=np.uint8), np.zeros((2, 3), dtype=np.float32))
    assert X.shape == (2, 8) and X.dtype == np.float32


# --- dataset ---

def test_load_pairs(tmp_path):
    tsv = tmp_path / "reactzyme.tsv"
    tsv.write_text("Entry\tEC number\tRhea ID\tDate of creation\tSequence\n"
                   f"P1\t3.1.1.1\tRHEA:1;RHEA:2\t20200101\t{SEQ}\n"
                   f"P2\t1.1.1.1\tRHEA:1\t20200102\t{SEQ}\n"
                   "P3\t1.1.1.1\t\t20200103\tMKV\n")
    out = load_pairs(tsv)
    assert len(out) == 3 and set(out["rhea_id"]) == {1, 2}  # P3 has no reaction
    assert list(out.columns) == ["uniprot_id", "rhea_id", "sequence"]


def test_load_pairs_rejects_wrong_columns(tmp_path):
    tsv = tmp_path / "bad.tsv"
    tsv.write_text("a\tb\n1\t2\n")
    with pytest.raises(ValueError, match="expected columns"):
        load_pairs(tsv)


def test_load_pairs_filters_to_index(mini_index, tmp_path):
    tsv = tmp_path / "reactzyme.tsv"
    tsv.write_text("Entry\tEC number\tRhea ID\tDate of creation\tSequence\n"
                   f"P1\t3.1.1.1\tRHEA:1;RHEA:999\t20200101\t{SEQ}\n")
    assert load_pairs(tsv, index=mini_index)["rhea_id"].tolist() == [1]


def test_reaction_neighbours_orders_by_similarity(mini_index):
    ids, table = reaction_neighbours(mini_index, [1, 2, 3, 4], top_n=3, cache_path=None)
    assert ids.tolist() == [1, 2, 3, 4]
    neighbours = dict(zip(ids.tolist(), table.tolist()))
    assert 1 not in neighbours[1]                 # never its own neighbour
    assert neighbours[1][0] == 2                  # closest ester analogue first
    assert neighbours[1][-1] == 4                 # the oxidation is least similar


@pytest.mark.parametrize("strategy", ["random", "hard"])
def test_build_dataset_labels_and_ratio(pairs, mini_index, strategy):
    data = build_dataset(pairs, strategy=strategy, ratio=2, index=mini_index, seed=0)
    assert set(data["label"]) == {0, 1}
    assert data["label"].sum() == len(pairs)
    # a negative is never a reaction the enzyme actually catalyses
    true_of = pairs.groupby("uniprot_id")["rhea_id"].agg(set).to_dict()
    negatives = data[data["label"] == 0]
    assert not any(r in true_of[u] for u, r in zip(negatives["uniprot_id"], negatives["rhea_id"]))
    # sequences stay attached to their enzyme
    assert data.groupby("uniprot_id")["sequence"].nunique().eq(1).all()


def test_hard_negatives_are_similar_reactions(pairs, mini_index):
    data = build_dataset(pairs, strategy="hard", ratio=1, index=mini_index, seed=0)
    negatives = data[(data["label"] == 0) & (data["uniprot_id"] == "P2")]
    # P2 catalyses reaction 3 (butyl ester); its nearest non-true reactions are the esters
    assert set(negatives["rhea_id"]) <= {1, 2}


def test_allowed_reactions_confines_negatives(pairs, mini_index):
    data = build_dataset(pairs, strategy="hard", ratio=2, index=mini_index, seed=0,
                         allowed_reactions=[4])
    assert set(data.loc[data["label"] == 0, "rhea_id"]) == {4}


def test_build_dataset_rejects_unknown_strategy(pairs, mini_index):
    with pytest.raises(ValueError, match="unknown strategy"):
        build_dataset(pairs, strategy="easy", index=mini_index)
    with pytest.raises(ValueError, match="need the Component 2 index"):
        build_dataset(pairs, strategy="hard")


@pytest.mark.parametrize("split, column", [("reaction", "rhea_id"), ("enzyme", "uniprot_id")])
def test_grouped_split_has_no_shared_group(split, column):
    data = pd.DataFrame({"uniprot_id": [f"P{i // 3}" for i in range(60)],
                         "rhea_id": list(range(20)) * 3})
    train, test = grouped_split(data, split, test_size=0.3, seed=0)
    assert len(train) and len(test)
    assert not set(data[column].iloc[train]) & set(data[column].iloc[test])


def test_grouped_split_rejects_unknown_split():
    with pytest.raises(ValueError, match="unknown split"):
        grouped_split(pd.DataFrame({"rhea_id": [1]}), "date")


# --- predict ---

@pytest.fixture
def toy_model(pairs, mini_index):
    """A real (tiny) fitted bundle, so predict.py's plumbing is exercised end to end."""
    n_bits = mini_index.n_bits
    data = build_dataset(pairs, strategy="hard", ratio=1, index=mini_index, seed=0)
    X = featurize(data, reaction_bit_lookup(mini_index, n_bits), {})
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, data["label"])
    # reactions 1-3 were trained on; reaction 4 stands in for unseen chemistry
    return {"model": model, "n_bits": n_bits, "negatives": "hard", "ratio": 1,
            "train_rhea_ids": np.array([1, 2, 3], dtype=np.int64)}


def test_add_compatibility(toy_model):
    candidates = pd.DataFrame({"uniprot_id": ["P1", "P2"], "source_rhea_id": [1, 3],
                               "similarity_score": [1.0, 0.5], "sequence": [SEQ, SEQ[:40]]})
    out = add_compatibility(*ESTER, candidates, model=toy_model)
    assert out["compatibility_score"].between(0, 1).all()
    assert list(out.columns) == [*candidates.columns, "compatibility_score", "in_domain"]


def test_add_compatibility_handles_missing_sequence(toy_model):
    candidates = pd.DataFrame({"uniprot_id": ["P1"], "sequence": [None]})
    out = add_compatibility(*ESTER, candidates, model=toy_model)
    assert out["compatibility_score"].isna().all()


def test_add_compatibility_requires_sequence_column(toy_model):
    with pytest.raises(ValueError, match="add_sequences"):
        add_compatibility(*ESTER, pd.DataFrame({"uniprot_id": ["P1"]}), model=toy_model)


def test_add_compatibility_on_empty_candidates(toy_model):
    empty = pd.DataFrame({"uniprot_id": [], "sequence": []})
    out = add_compatibility(*ESTER, empty, model=toy_model)
    assert out.empty and "compatibility_score" in out.columns


def test_add_compatibility_validates_smiles(toy_model):
    candidates = pd.DataFrame({"uniprot_id": ["P1"], "sequence": [SEQ]})
    with pytest.raises(ValueError):
        add_compatibility(["nonsense"], ["CC"], candidates, model=toy_model)


# --- in_domain coverage flag ---

def test_in_domain_flags_trained_and_untrained_reactions(toy_model):
    candidates = pd.DataFrame({
        "uniprot_id": ["TRAINED", "UNTRAINED"],
        "source_rhea_id": [1, 4],      # 1 was trained on, 4 was not
        "similarity_score": [1.0, 0.9],
        "sequence": [SEQ, SEQ[:40]],
    })
    out = add_compatibility(*ESTER, candidates, model=toy_model)
    assert out.set_index("uniprot_id")["in_domain"].tolist() == [True, False]
    # the score is still produced alongside the new column
    assert "compatibility_score" in out.columns
    assert out["compatibility_score"].between(0, 1).all()
    assert out["in_domain"].dtype == bool


def test_in_domain_is_false_without_a_source_rhea_id(toy_model):
    out = add_compatibility(*ESTER, pd.DataFrame({"uniprot_id": ["P1"], "sequence": [SEQ]}),
                            model=toy_model)
    assert out["in_domain"].tolist() == [False]


def test_in_domain_is_false_for_a_missing_or_unparseable_id(toy_model):
    candidates = pd.DataFrame({"uniprot_id": ["A", "B", "C"],
                               "source_rhea_id": [1, None, "not-an-id"],
                               "sequence": [SEQ] * 3})
    out = add_compatibility(*ESTER, candidates, model=toy_model)
    assert out["in_domain"].tolist() == [True, False, False]


def test_in_domain_accepts_the_rhea_prefixed_spelling(toy_model):
    """ReactZyme writes 'RHEA:1' while C2 carries a bare int; both must match."""
    candidates = pd.DataFrame({"uniprot_id": ["A", "B", "C"],
                               "source_rhea_id": ["RHEA:1", " RHEA:3 ", "RHEA:4"],
                               "sequence": [SEQ] * 3})
    out = add_compatibility(*ESTER, candidates, model=toy_model)
    assert out["in_domain"].tolist() == [True, True, False]


def test_normalize_rhea_ids():
    ids = normalize_rhea_ids(pd.Series(["RHEA:10000", 10000, None, "junk"]))
    assert ids[0] == 10000 and ids[1] == 10000
    assert not np.isfinite(ids[2]) and not np.isfinite(ids[3])


def test_flag_in_domain_without_the_column():
    assert flag_in_domain(pd.DataFrame({"uniprot_id": ["A", "B"]}), [1, 2]).tolist() == \
           [False, False]


def test_empty_candidates_carry_the_in_domain_column(toy_model):
    out = add_compatibility(*ESTER, pd.DataFrame({"uniprot_id": [], "sequence": []}),
                            model=toy_model)
    assert out.empty and "in_domain" in out.columns


def test_stale_bundle_without_train_rhea_ids_is_rejected(toy_model):
    stale = {k: v for k, v in toy_model.items() if k != "train_rhea_ids"}
    candidates = pd.DataFrame({"uniprot_id": ["P1"], "sequence": [SEQ]})
    with pytest.raises(ValueError, match="re-run"):
        add_compatibility(*ESTER, candidates, model=stale)


def test_in_domain_feeds_component5_default_policy(toy_model):
    """The flag's whole purpose: C5's default ood_policy must now run."""
    from src.component5_optimization.optimize import rank
    candidates = pd.DataFrame({
        "uniprot_id": ["IN", "OUT"], "source_rhea_id": [1, 4],
        "similarity_score": [1.0, 0.9], "sequence": [SEQ, SEQ[:40]],
    })
    scored = add_compatibility(*ESTER, candidates, model=toy_model).assign(predicted_tm=[55.0, 70.0])
    ranked = rank(scored, ood_policy="separate")
    assert ranked["tier"].tolist() == ["in_domain", "out_of_domain"]
    assert ranked.iloc[0]["uniprot_id"] == "IN"   # ranked tier first despite OUT's higher Tm
