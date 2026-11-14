"""Validate Component 1 against Rhea EC numbers (weak labels).

    python -m src.component1_classification.validate [--sample 2000] [--seed 0] [--out CSV]

Writes the per-class table to --out and overall counts to <out stem>_summary.csv.

Ground truth per reaction, from any of its EC numbers:
    redox           EC 1.*      (oxidation and reduction pooled — EC doesn't say which side)
    hydrolysis      EC 3.*
    decarboxylation EC 4.1.1.*

Only Rhea master reactions that have an EC number are scored. rhea2ec lists master IDs
while rhea-reaction-smiles has only directional IDs, so rhea-directions maps each master
to its LR SMILES (or its RL SMILES with the sides swapped back). EC is a
proxy, not truth: e.g. some EC 1 reactions genuinely consume water and split the
substrate, and some EC 3 reactions are not net hydrolyses as written in Rhea.
"""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

from src.component1_classification.classify import classify_reaction

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw"
DEFAULT_OUT = DATA_DIR / "processed" / "component1_validation.csv"

TARGETS = {
    "redox": (lambda ecs: any(ec.startswith("1.") for ec in ecs),
              lambda labels: "oxidation" in labels or "reduction" in labels),
    "decarboxylation": (lambda ecs: any(ec.startswith("4.1.1.") for ec in ecs),
                        lambda labels: "decarboxylation" in labels),
    "hydrolysis": (lambda ecs: any(ec.startswith("3.") for ec in ecs),
                   lambda labels: "hydrolysis" in labels),
}


def load_reaction_smiles(path):
    """rhea-reaction-smiles.tsv: two columns (rhea id, reaction SMILES), header optional."""
    df = pd.read_csv(path, sep="\t", header=None, names=["rhea_id", "smiles"], dtype=str)
    df = df[df["rhea_id"].str.isdigit()]  # drops a header row if present
    return df.assign(rhea_id=df["rhea_id"].astype(int))


def load_rhea2ec(path):
    """rhea2ec.tsv: RHEA_ID, DIRECTION, MASTER_ID, ID (EC). Returns {master_id: {ec, ...}}."""
    df = pd.read_csv(path, sep="\t", dtype=str)
    df.columns = [c.upper() for c in df.columns]
    if "DIRECTION" in df.columns:
        df = df[df["DIRECTION"] == "UN"]
    id_col = "MASTER_ID" if "MASTER_ID" in df.columns else "RHEA_ID"
    ec = df["ID"].str.removeprefix("EC:")
    return ec.groupby(df[id_col].astype(int)).agg(set).to_dict()


def load_directions(path):
    """rhea-directions.tsv: RHEA_ID_MASTER, _LR, _RL, _BI. Returns {master: (lr, rl)}."""
    df = pd.read_csv(path, sep="\t")
    return {m: (lr, rl) for m, lr, rl in
            zip(df["RHEA_ID_MASTER"], df["RHEA_ID_LR"], df["RHEA_ID_RL"])}


def master_reactions(smiles, masters, directions):
    """One row (master rhea_id, LR-oriented SMILES) per master ID in `masters`."""
    by_id = dict(zip(smiles["rhea_id"], smiles["smiles"]))
    rows = []
    for master in masters:
        lr, rl = directions.get(master, (None, None))
        if lr in by_id:
            rows.append((master, by_id[lr]))
        elif rl in by_id:
            left, _, right = by_id[rl].partition(">>")
            rows.append((master, f"{right}>>{left}"))
    return pd.DataFrame(rows, columns=["rhea_id", "smiles"])


def split_reaction_smiles(rxn):
    reactants, _, products = rxn.split(">")
    return reactants.split("."), products.split(".")


def evaluate(data_dir=RAW_DIR, sample=2000, seed=0, out=DEFAULT_OUT):
    smiles = load_reaction_smiles(data_dir / "rhea-reaction-smiles.tsv")
    ec_map = load_rhea2ec(data_dir / "rhea2ec.tsv")

    directions = load_directions(data_dir / "rhea-directions.tsv")
    df = master_reactions(smiles, ec_map, directions)
    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=seed)

    counts = {t: Counter() for t in TARGETS}
    label_counts, failures = Counter(), 0
    unlabelled = Counter()  # no class assigned: split by whether any target EC applies
    for rhea_id, rxn in zip(df["rhea_id"], df["smiles"]):
        try:
            labels = classify_reaction(*split_reaction_smiles(rxn))["reaction_classes"]
        except Exception:
            failures += 1
            continue
        label_counts.update(labels or ["(none)"])
        ecs = ec_map[rhea_id]
        if not labels:
            has_target = any(is_true(ecs) for is_true, _ in TARGETS.values())
            unlabelled["target_ec" if has_target else "other_ec"] += 1
        for target, (is_true, is_pred) in TARGETS.items():
            truth, pred = is_true(ecs), is_pred(labels)
            counts[target]["tp" if truth and pred else
                           "fp" if pred else
                           "fn" if truth else "tn"] += 1

    rows = []
    for target, c in counts.items():
        support = c["tp"] + c["fn"]
        rows.append({
            "class": target,
            "precision": c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else float("nan"),
            "recall": c["tp"] / support if support else float("nan"),
            "support": support,
            "tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
        })
    results = pd.DataFrame(rows)

    scored = len(df) - failures
    n_unlabelled = sum(unlabelled.values())
    summary = pd.DataFrame([
        ("reactions_scored", scored),
        ("failed_to_classify", failures),
        ("assigned_at_least_one_class", scored - n_unlabelled),
        ("assigned_no_class", n_unlabelled),
        ("assigned_no_class_other_ec", unlabelled["other_ec"]),
        ("assigned_no_class_target_ec", unlabelled["target_ec"]),
    ], columns=["metric", "value"])

    print(f"scored {scored} reactions with EC labels ({failures} failed to parse/classify)\n")
    print(f"{'class':<16}{'TP':>6}{'FP':>6}{'FN':>6}{'precision':>11}{'recall':>8}{'support':>9}")
    for r in rows:
        print(f"{r['class']:<16}{r['tp']:>6}{r['fp']:>6}{r['fn']:>6}"
              f"{r['precision']:>11.3f}{r['recall']:>8.3f}{r['support']:>9}")
    print("\npredicted label counts:", dict(label_counts.most_common()))
    print()
    for metric, value in summary.itertuples(index=False):
        print(f"{metric:<30}{value:>7}")

    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary_out = out.with_name(f"{out.stem}_summary.csv")
        results.to_csv(out, index=False, float_format="%.4f")
        summary.to_csv(summary_out, index=False)
        print(f"\nwrote {out} and {summary_out}")
    return results, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--sample", type=int, default=2000, help="0 = all reactions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=lambda s: Path(s) if s else None, default=DEFAULT_OUT,
                        help="per-class results CSV; summary goes to <stem>_summary.csv")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")  # [H+] and unparseable Rhea SMILES are noisy
    evaluate(args.data_dir, args.sample, args.seed, args.out)


if __name__ == "__main__":
    main()
