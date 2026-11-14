"""Component 3 — score candidate enzymes against the input reaction.

add_compatibility(reactant_smiles, product_smiles, candidates_df) -> DataFrame
    # + compatibility_score

Loads the model trained offline by train.py and never retrains. The query reaction is
fingerprinted with the same DRFP settings as the index and folded to the model's width,
so a query is encoded exactly as training reactions were.
"""

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.component2_similarity.build_index import (
    N_BITS as INDEX_N_BITS, RADIUS, reaction_fingerprint,
)
from src.component2_similarity.candidates import reaction_smiles
from src.component3_compatibility.features import descriptor_matrix, fold_bits, pair_features
from src.component3_compatibility.train import MODEL_PATH


@lru_cache(maxsize=None)
def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — train it with `python -m src.component3_compatibility.train`")
    return joblib.load(path)


def add_compatibility(reactant_smiles: list[str], product_smiles: list[str],
                      candidates_df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Candidates plus P(enzyme catalyses this reaction). Needs the `sequence` column."""
    if "sequence" not in candidates_df.columns:
        raise ValueError("candidates_df needs a `sequence` column — run add_sequences first")
    bundle = model or load_model()
    if len(candidates_df) == 0:
        return candidates_df.assign(compatibility_score=pd.Series(dtype=float))

    rxn = reaction_smiles(reactant_smiles, product_smiles)
    bits = reaction_fingerprint(rxn, INDEX_N_BITS, RADIUS)[None, :]
    bits = fold_bits(bits, bundle["n_bits"])

    sequences = candidates_df["sequence"].fillna("")
    X = pair_features(np.repeat(bits, len(candidates_df), axis=0), descriptor_matrix(sequences))
    scores = bundle["model"].predict_proba(X)[:, 1]
    # an enzyme with no sequence cannot be scored
    scores = np.where(candidates_df["sequence"].isna().to_numpy(), np.nan, scores)
    return candidates_df.assign(compatibility_score=scores)
