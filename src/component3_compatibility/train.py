"""Component 3 — train the enzyme-reaction compatibility model (run once, offline).

    python -m src.component3_compatibility.train          # reproduces the shipped model
    python -m src.component3_compatibility.train --max-positives 5000   # quick dev run

Evaluates a random forest on the grid of {reaction, enzyme} grouped split x
{random, hard} negatives, and additionally scores each random-negative model on the hard
test set ("random -> hard"). That last number is the honest one: a model tuned against
easy negatives is what a deployed Component 3 would be, and the drop shows how much of
the random-negative AUC was never real discrimination.

Writes the final model (hard negatives, all pairs) to data/processed/component3_model.pkl
and the AUC table to data/processed/component3_validation.csv.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.component2_similarity.candidates import load_index
from src.component3_compatibility.dataset import (
    NEGATIVE_STRATEGIES, REACTZYME_TSV, SPLIT_GROUPS, build_dataset, grouped_split,
    load_pairs, reaction_bit_lookup, reaction_neighbours,
)
from src.component3_compatibility.features import descriptor_matrix, feature_names, pair_features

PROCESSED_DIR = REACTZYME_TSV.parents[2] / "processed"
MODEL_PATH = PROCESSED_DIR / "component3_model.pkl"
RESULTS_PATH = PROCESSED_DIR / "component3_validation.csv"

N_BITS = 1024  # DRFP folded down from the index's 2048 to halve the feature matrix
N_TREES = 300

# Defaults reproduce the shipped model: 60k positives, stratified so every ReactZyme
# reaction is represented and the stored train_rhea_ids (C3's `in_domain` flag) covers all
# 10,776 of them. ~4 min, ~3.8 GB peak. All 242,505 positives needs ~14 GB, so it is not
# the default; --max-positives 0 asks for it anyway, and a small budget is fine for dev.
MAX_POSITIVES = 60000
COVER_ALL_REACTIONS = True


def featurize(data, bits_of, cache):
    """Model matrix for a labelled pair table (reaction bits + enzyme descriptors)."""
    reaction_bits = np.array([bits_of[r] for r in data["rhea_id"]], dtype=np.uint8)
    return pair_features(reaction_bits, descriptor_matrix(data["sequence"], cache))


def fit_model(X, y, n_trees=N_TREES, seed=0):
    model = RandomForestClassifier(
        n_estimators=n_trees, min_samples_leaf=2, max_features="sqrt",
        n_jobs=-1, random_state=seed,
    )
    return model.fit(X, y)


def subsample_positives(pairs, max_positives, seed=0, cover_all_reactions=COVER_ALL_REACTIONS):
    """Trim the positive pairs to `max_positives`.

    Plain sampling is uniform over pairs, so rare reactions drop out and `train_rhea_ids`
    (and therefore C3's `in_domain` flag) ends up narrower than the dataset. With
    `cover_all_reactions`, one positive per reaction is reserved first and the remaining
    budget is filled at random, so every reaction in the data is represented.
    """
    if not max_positives or max_positives >= len(pairs):
        return pairs.reset_index(drop=True)
    if not cover_all_reactions:
        return pairs.sample(n=max_positives, random_state=seed).reset_index(drop=True)

    per_reaction = pairs.groupby("rhea_id", group_keys=False).sample(n=1, random_state=seed)
    if len(per_reaction) >= max_positives:
        print(f"  note: {pairs['rhea_id'].nunique()} reactions exceed max_positives="
              f"{max_positives}; keeping one positive per reaction instead")
        return per_reaction.reset_index(drop=True)
    filler = (pairs.drop(per_reaction.index)
                   .sample(n=max_positives - len(per_reaction), random_state=seed))
    return pd.concat([per_reaction, filler]).reset_index(drop=True)


def evaluate(data_path=REACTZYME_TSV, max_positives=MAX_POSITIVES, ratio=1, n_bits=N_BITS,
             seed=0, n_trees=N_TREES, out=RESULTS_PATH, model_out=MODEL_PATH,
             cover_all_reactions=COVER_ALL_REACTIONS):
    index = load_index()
    pairs = load_pairs(data_path, index=index)
    true_of = pairs.groupby("uniprot_id")["rhea_id"].agg(set).to_dict()
    all_reactions = np.unique(pairs["rhea_id"].to_numpy())
    print(f"{len(pairs)} positive pairs, {pairs['uniprot_id'].nunique()} enzymes, "
          f"{len(all_reactions)} reactions")

    if max_positives and max_positives < len(pairs):
        pairs = subsample_positives(pairs, max_positives, seed, cover_all_reactions)
        print(f"subsampled to {len(pairs)} positives covering "
              f"{pairs['rhea_id'].nunique()} of {len(all_reactions)} reactions"
              f"{' (stratified)' if cover_all_reactions else ''}")

    neighbours = reaction_neighbours(index, all_reactions)
    bits_of = reaction_bit_lookup(index, n_bits)
    cache, rows = {}, []

    for split in SPLIT_GROUPS:
        train_idx, test_idx = grouped_split(pairs, split, seed=seed)
        train_pairs, test_pairs = pairs.iloc[train_idx], pairs.iloc[test_idx]
        # on a reaction split each side samples negatives from its own reactions only
        pools = ({"allowed_reactions": np.unique(train_pairs["rhea_id"])},
                 {"allowed_reactions": np.unique(test_pairs["rhea_id"])})
        if split == "enzyme":
            pools = ({"allowed_reactions": all_reactions},) * 2

        sets, models = {}, {}
        for strategy in NEGATIVE_STRATEGIES:
            common = dict(strategy=strategy, ratio=ratio, seed=seed,
                          true_of=true_of, neighbours=neighbours)
            train = build_dataset(train_pairs, **common | pools[0])
            test = build_dataset(test_pairs, **common | pools[1])
            X_train, y_train = featurize(train, bits_of, cache), train["label"].to_numpy()
            X_test, y_test = featurize(test, bits_of, cache), test["label"].to_numpy()
            models[strategy] = fit_model(X_train, y_train, n_trees, seed)
            sets[strategy] = (X_test, y_test)
            scores = models[strategy].predict_proba(X_test)[:, 1]
            rows.append({
                "split": split, "trained_on": strategy, "tested_on": strategy,
                "roc_auc": roc_auc_score(y_test, scores),
                "avg_precision": average_precision_score(y_test, scores),
                "n_train": len(y_train), "n_test": len(y_test),
                "test_positive_frac": y_test.mean(),
            })
            print(f"  {split:<9} {strategy:>6} -> {strategy:<6} "
                  f"AUC {rows[-1]['roc_auc']:.3f}  (train {len(y_train)}, test {len(y_test)})")

        X_hard, y_hard = sets["hard"]
        scores = models["random"].predict_proba(X_hard)[:, 1]
        rows.append({
            "split": split, "trained_on": "random", "tested_on": "hard",
            "roc_auc": roc_auc_score(y_hard, scores),
            "avg_precision": average_precision_score(y_hard, scores),
            "n_train": rows[-2]["n_train"], "n_test": len(y_hard),
            "test_positive_frac": y_hard.mean(),
        })
        print(f"  {split:<9} {'random':>6} -> {'hard':<6} AUC {rows[-1]['roc_auc']:.3f}")

    results = pd.DataFrame(rows)
    print(f"\n{'split':<10}{'trained':>8}{'tested':>8}{'ROC AUC':>10}{'avg prec':>10}{'n_test':>9}")
    for r in rows:
        print(f"{r['split']:<10}{r['trained_on']:>8}{r['tested_on']:>8}"
              f"{r['roc_auc']:>10.3f}{r['avg_precision']:>10.3f}{r['n_test']:>9}")

    print("\ntraining final model on all sampled pairs with hard negatives")
    full = build_dataset(pairs, strategy="hard", ratio=ratio, seed=seed,
                         true_of=true_of, neighbours=neighbours)
    model = fit_model(featurize(full, bits_of, cache), full["label"].to_numpy(), n_trees, seed)

    # Every reaction the final model actually saw, positives and sampled negatives alike.
    # predict.py compares a candidate's source_rhea_id against this to set `in_domain`:
    # ReactZyme covers only part of Rhea, so a candidate retrieved by C2 may be scored by a
    # model that never saw its chemistry, and a low score then means "outside the training
    # distribution" rather than "predicted incompatible".
    train_rhea_ids = np.unique(full["rhea_id"].to_numpy(dtype=np.int64))
    print(f"final model saw {len(train_rhea_ids)} distinct reactions "
          f"(ReactZyme has {len(all_reactions)} indexed)")

    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(out, index=False, float_format="%.4f")
        print(f"wrote {out}")
    if model_out:
        Path(model_out).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "n_bits": n_bits, "ratio": ratio,
                     "negatives": "hard", "feature_names": feature_names(n_bits),
                     "train_rhea_ids": train_rhea_ids}, model_out)
        print(f"wrote {model_out}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-path", type=Path, default=REACTZYME_TSV)
    parser.add_argument("--max-positives", type=int, default=MAX_POSITIVES,
                        help="positives to train on; 0 = all (needs ~14 GB)")
    parser.add_argument("--ratio", type=int, default=1, help="negatives per positive")
    parser.add_argument("--n-bits", type=int, default=N_BITS)
    parser.add_argument("--n-trees", type=int, default=N_TREES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cover-all-reactions", action=argparse.BooleanOptionalAction,
                        default=COVER_ALL_REACTIONS,
                        help="reserve one positive per reaction when subsampling, so "
                             "train_rhea_ids (and in_domain) covers every reaction "
                             "(default: on; --no-cover-all-reactions samples uniformly)")
    parser.add_argument("--out", type=lambda s: Path(s) if s else None, default=RESULTS_PATH)
    parser.add_argument("--model-out", type=lambda s: Path(s) if s else None, default=MODEL_PATH)
    args = parser.parse_args()
    evaluate(args.data_path, args.max_positives, args.ratio, args.n_bits,
             args.seed, args.n_trees, args.out, args.model_out, args.cover_all_reactions)


if __name__ == "__main__":
    main()
