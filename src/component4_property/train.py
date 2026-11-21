"""Component 4 — train the thermostability (Tm) regressor (run once, offline).

    python -m src.component4_property.train [--model rf|xgb|both] [--seed 0]

Data: the FLIP meltome task via the HuggingFace copy `cradle-bio/FLIP_clusters`
(columns seq_id, sequence, target = Tm in deg C, cluster_center, cluster_distance).
Sequences were clustered by FLIP at 20% identity with MMseqs2; `cluster_center` names each
sequence's cluster representative.

Split: FLIP's **mixed** split, reproduced from the cluster columns as FLIP's own README
defines it — 80% of *clusters* contribute all their members to training, and the held-out
20% of clusters contribute **only their representatives** to testing. Splitting on clusters
(not rows) is what stops near-identical sequences leaking across the split; testing on
representatives alone stops a few large clusters from dominating the test score.

Target expectation: absolute Tm from simple sequence descriptors gives modest R². This is
a deliberate baseline, not a tuned model — see DATA_SOURCES.md.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.component1_classification.validate import RAW_DIR
from src.component4_property.features import FEATURE_NAMES, feature_matrix

MELTOME_PARQUET = RAW_DIR / "meltome" / "flip_clusters.parquet"
PROCESSED_DIR = RAW_DIR.parent / "processed"
MODEL_PATH = PROCESSED_DIR / "component4_model.pkl"
RESULTS_PATH = PROCESSED_DIR / "component4_validation.csv"

TEST_CLUSTER_FRACTION = 0.2
N_TREES = 300


def load_meltome(path=MELTOME_PARQUET) -> pd.DataFrame:
    """Meltome table with the columns C4 needs, validated."""
    df = pd.read_parquet(path)
    expected = {"seq_id", "sequence", "target", "cluster_center"}
    if not expected <= set(df.columns):
        raise ValueError(f"{path}: expected columns {sorted(expected)}, got {list(df.columns)}")
    df = df.dropna(subset=["sequence", "target", "cluster_center"])
    return df[["seq_id", "sequence", "target", "cluster_center"]].reset_index(drop=True)


def mixed_split(df, test_fraction=TEST_CLUSTER_FRACTION, seed=0):
    """FLIP's mixed split: all members of train clusters, representatives of test clusters.

    Returns (train, test). Any test sequence that also occurs in train is dropped, so the
    split holds by sequence as well as by cluster.
    """
    clusters = np.sort(df["cluster_center"].unique())
    rng = np.random.default_rng(seed)
    test_clusters = set(rng.choice(clusters, size=int(round(len(clusters) * test_fraction)),
                                   replace=False).tolist())

    in_test_cluster = df["cluster_center"].isin(test_clusters)
    train = df[~in_test_cluster]
    # representatives only: the row whose own id is its cluster's centre
    test = df[in_test_cluster & (df["seq_id"] == df["cluster_center"])]

    shared = test["sequence"].isin(set(train["sequence"]))
    if shared.any():
        print(f"  dropped {shared.sum()} test rows whose sequence also occurs in train")
        test = test[~shared]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def fit_model(X, y, kind="rf", n_trees=N_TREES, seed=0):
    if kind == "rf":
        model = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=2,
                                      n_jobs=-1, random_state=seed)
    elif kind == "xgb":
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=n_trees, learning_rate=0.1, max_depth=6,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                             random_state=seed, tree_method="hist")
    else:
        raise ValueError(f"unknown model {kind!r}, expected 'rf' or 'xgb'")
    return model.fit(X, y)


def score(model, X, y):
    predicted = model.predict(X)
    return {
        "mae": mean_absolute_error(y, predicted),
        "rmse": root_mean_squared_error(y, predicted),
        "r2": r2_score(y, predicted),
    }


def evaluate(data_path=MELTOME_PARQUET, model_kind="rf", seed=0, n_trees=N_TREES,
             out=RESULTS_PATH, model_out=MODEL_PATH):
    df = load_meltome(data_path)
    print(f"{len(df)} measurements, {df['sequence'].nunique()} unique sequences, "
          f"{df['cluster_center'].nunique()} clusters; "
          f"Tm {df['target'].min():.1f}-{df['target'].max():.1f} deg C")

    train, test = mixed_split(df, seed=seed)
    print(f"mixed split: {len(train)} train rows "
          f"({train['cluster_center'].nunique()} clusters), {len(test)} test rows "
          f"({test['cluster_center'].nunique()} held-out cluster representatives)")

    cache = {}
    X_train, y_train = feature_matrix(train["sequence"], cache), train["target"].to_numpy()
    X_test, y_test = feature_matrix(test["sequence"], cache), test["target"].to_numpy()

    # predicting the training mean for every sequence: the bar any real model must clear
    baseline = float(np.mean(y_train))
    rows = [{"model": "mean_baseline", "split": "mixed", "mae": mean_absolute_error(
        y_test, np.full_like(y_test, baseline)), "rmse": root_mean_squared_error(
        y_test, np.full_like(y_test, baseline)), "r2": r2_score(
        y_test, np.full_like(y_test, baseline)), "n_train": len(y_train), "n_test": len(y_test)}]

    kinds = ("rf", "xgb") if model_kind == "both" else (model_kind,)
    models = {}
    for kind in kinds:
        models[kind] = fit_model(X_train, y_train, kind, n_trees, seed)
        rows.append({"model": kind, "split": "mixed", **score(models[kind], X_test, y_test),
                     "n_train": len(y_train), "n_test": len(y_test)})
        train_scores = score(models[kind], X_train, y_train)
        print(f"  {kind}: test R2 {rows[-1]['r2']:.3f} (train R2 {train_scores['r2']:.3f})")

    results = pd.DataFrame(rows)
    print(f"\n{'model':<16}{'MAE':>8}{'RMSE':>8}{'R2':>8}{'n_test':>9}")
    for r in rows:
        print(f"{r['model']:<16}{r['mae']:>8.2f}{r['rmse']:>8.2f}{r['r2']:>8.3f}{r['n_test']:>9}")
    print("(MAE and RMSE in deg C)")

    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(out, index=False, float_format="%.4f")
        print(f"wrote {out}")
    if model_out:
        best = kinds[int(np.argmax([r["r2"] for r in rows[1:]]))] if len(kinds) > 1 else kinds[0]
        Path(model_out).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": models[best], "kind": best, "feature_names": FEATURE_NAMES,
                     "split": "mixed", "train_mean_tm": baseline}, model_out)
        print(f"wrote {model_out} ({best})")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-path", type=Path, default=MELTOME_PARQUET)
    parser.add_argument("--model", choices=("rf", "xgb", "both"), default="rf")
    parser.add_argument("--n-trees", type=int, default=N_TREES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=lambda s: Path(s) if s else None, default=RESULTS_PATH)
    parser.add_argument("--model-out", type=lambda s: Path(s) if s else None, default=MODEL_PATH)
    args = parser.parse_args()
    evaluate(args.data_path, args.model, args.seed, args.n_trees, args.out, args.model_out)


if __name__ == "__main__":
    main()
