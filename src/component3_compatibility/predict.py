"""Component 3 — score candidate enzymes against the input reaction.

add_compatibility(reactant_smiles, product_smiles, candidates_df) -> DataFrame
    # + compatibility_score, in_domain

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


def normalize_rhea_ids(values) -> np.ndarray:
    """Rhea IDs as a float array of plain integers, NaN where absent or unparseable.

    C2 carries `source_rhea_id` as an int while ReactZyme writes 'RHEA:10000', so both
    spellings are reduced to the bare number before they are compared.
    """
    text = pd.Series(values).astype("string").str.strip().str.removeprefix("RHEA:")
    return pd.to_numeric(text, errors="coerce").to_numpy(dtype=float)


def flag_in_domain(candidates_df: pd.DataFrame, train_rhea_ids) -> np.ndarray:
    """True where the candidate's source reaction is one C3 trained on.

    A candidate with no `source_rhea_id` (or an unparseable one) is False: unverifiable
    counts as out of domain, which surfaces the candidate in C5's flagged tier instead of
    quietly admitting it to the ranked one.
    """
    if "source_rhea_id" not in candidates_df.columns:
        return np.zeros(len(candidates_df), dtype=bool)
    known = set(np.asarray(train_rhea_ids, dtype=np.int64).tolist())
    ids = normalize_rhea_ids(candidates_df["source_rhea_id"])
    return np.array([bool(np.isfinite(i)) and int(i) in known for i in ids], dtype=bool)


def add_compatibility(reactant_smiles: list[str], product_smiles: list[str],
                      candidates_df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Candidates plus P(enzyme catalyses this reaction) and the `in_domain` coverage flag.

    Needs the `sequence` column. `in_domain` says whether C3 trained on the reaction this
    candidate came from — C5's `ood_policy` tiers on it (its `coverage_col` default).
    """
    if "sequence" not in candidates_df.columns:
        raise ValueError("candidates_df needs a `sequence` column — run add_sequences first")
    bundle = model or load_model()
    if "train_rhea_ids" not in bundle:
        raise ValueError(
            "model bundle predates the `in_domain` flag (no 'train_rhea_ids') — re-run "
            "`python -m src.component3_compatibility.train` to regenerate it")
    if len(candidates_df) == 0:
        return candidates_df.assign(compatibility_score=pd.Series(dtype=float),
                                    in_domain=pd.Series(dtype=bool))

    rxn = reaction_smiles(reactant_smiles, product_smiles)
    bits = reaction_fingerprint(rxn, INDEX_N_BITS, RADIUS)[None, :]
    bits = fold_bits(bits, bundle["n_bits"])

    sequences = candidates_df["sequence"].fillna("")
    X = pair_features(np.repeat(bits, len(candidates_df), axis=0), descriptor_matrix(sequences))
    scores = bundle["model"].predict_proba(X)[:, 1]
    # an enzyme with no sequence cannot be scored
    scores = np.where(candidates_df["sequence"].isna().to_numpy(), np.nan, scores)
    return candidates_df.assign(compatibility_score=scores,
                                in_domain=flag_in_domain(candidates_df,
                                                         bundle["train_rhea_ids"]))
