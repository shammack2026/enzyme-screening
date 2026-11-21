"""Component 4 — attach a predicted melting temperature to each candidate.

add_property(candidates_df) -> DataFrame   # + predicted_tm (deg C)

Loads the model trained offline by train.py and never retrains. Every candidate is scored,
with no cap: most candidates have no measured Tm anywhere (C2/C3 draw enzymes from Rhea and
ReactZyme, while the model is trained on Meltome Atlas proteins), so predicting for unseen
sequences is the job, not a fallback. A candidate with no sequence gets NaN.
"""

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.component4_property.features import feature_matrix
from src.component4_property.train import MODEL_PATH


@lru_cache(maxsize=None)
def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — train it with `python -m src.component4_property.train`")
    return joblib.load(path)


def add_property(candidates_df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Candidates plus `predicted_tm` in deg C. Needs the `sequence` column."""
    if "sequence" not in candidates_df.columns:
        raise ValueError("candidates_df needs a `sequence` column — run add_sequences first")
    if len(candidates_df) == 0:
        return candidates_df.assign(predicted_tm=pd.Series(dtype=float))

    bundle = model or load_model()
    missing = candidates_df["sequence"].isna().to_numpy()
    X = feature_matrix(candidates_df["sequence"].fillna(""))
    predicted = np.asarray(bundle["model"].predict(X), dtype=float)
    return candidates_df.assign(predicted_tm=np.where(missing, np.nan, predicted))
