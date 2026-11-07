import numpy as np
import pandas as pd
import pytest

from src.component2_similarity.build_index import INDEX_PATH, reaction_fingerprint
from src.component2_similarity.candidates import COLUMNS, ReactionIndex, generate_candidates
from src.component2_similarity.sequences import add_sequences

ESTER = (["CCOC(C)=O", "O"], ["CC(=O)O", "CCO"])            # ethyl acetate hydrolysis
PROPYL_ESTER = (["CCCOC(C)=O", "O"], ["CC(=O)O", "CCCO"])   # close analogue
ALCOHOL_OX = (["CCO", "O=O"], ["CC=O", "OO"])               # unrelated oxidation


@pytest.fixture(scope="module")
def mini_index():
    """Three-reaction index built in memory, so these tests don't need the real one."""
    reactions = {1: ESTER, 2: PROPYL_ESTER, 3: ALCOHOL_OX}
    fps = np.array([reaction_fingerprint(".".join(r) + ">>" + ".".join(p))
                    for r, p in reactions.values()])
    pairs = [(1, "P_EST1"), (1, "P_SHARED"), (2, "P_EST2"), (2, "P_SHARED"), (3, "P_OX")]
    return ReactionIndex(
        fps=np.packbits(fps, axis=1), rhea_ids=np.array(list(reactions)),
        pair_rhea=np.array([r for r, _ in pairs]), pair_uniprot=np.array([u for _, u in pairs]),
        n_bits=fps.shape[1], radius=3,
    )


def test_self_retrieval_and_dedupe(mini_index):
    df = generate_candidates(*ESTER, index=mini_index)
    assert list(df.columns) == COLUMNS
    assert df["uniprot_id"].is_unique
    top = df.iloc[0]
    assert top["source_rhea_id"] == 1 and top["similarity_score"] == pytest.approx(1.0)
    # an enzyme on two reactions keeps the better one
    shared = df.set_index("uniprot_id").loc["P_SHARED"]
    assert shared["source_rhea_id"] == 1 and shared["similarity_score"] == pytest.approx(1.0)
    assert df["similarity_score"].is_monotonic_decreasing


def test_analogue_ranks_above_unrelated(mini_index):
    df = generate_candidates(*ESTER, index=mini_index, exclude_rhea_ids=[1])
    assert df.iloc[0]["source_rhea_id"] == 2
    assert "P_EST1" not in set(df["uniprot_id"])  # excluded reaction contributes nothing


def test_top_k_limits_source_reactions(mini_index):
    df = generate_candidates(*ESTER, top_k=1, index=mini_index)
    assert set(df["source_rhea_id"]) == {1}


@pytest.mark.parametrize("reactants, products, error", [
    ([], ["CC"], ValueError),
    (["CC"], [], ValueError),
    (["not a smiles"], ["CC"], ValueError),
    (["CC"], [""], ValueError),
    ("CCO", ["CC=O"], TypeError),  # bare string instead of a list
])
def test_input_validation(mini_index, reactants, products, error):
    with pytest.raises(error):
        generate_candidates(reactants, products, index=mini_index)


def test_identical_sides_returns_empty(mini_index):
    df = generate_candidates(["CCO"], ["CCO"], index=mini_index)  # all-zero DRFP
    assert df.empty and list(df.columns) == COLUMNS


def test_add_sequences_with_local_source():
    df = pd.DataFrame({"uniprot_id": ["A1", "B2"], "source_rhea_id": [1, 2],
                       "similarity_score": [1.0, 0.5]})
    out = add_sequences(df, source=lambda accs: {"A1": "MKT"})
    assert out["sequence"].tolist()[0] == "MKT" and pd.isna(out["sequence"].iloc[1])
    assert add_sequences(df.iloc[:0], source=lambda accs: {})["sequence"].empty


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="real index not built")
def test_real_index_retrieves_known_enzyme():
    # RHEA:10000 pentanamide + H2O = pentanoate + NH4+, catalysed by P95896
    df = generate_candidates(["CCCCC(N)=O", "O"], ["CCCCC(=O)[O-]", "[NH4+]"])
    top = df.iloc[0]
    assert top["uniprot_id"] == "P95896" and top["source_rhea_id"] == 10000
    assert top["similarity_score"] == pytest.approx(1.0)
