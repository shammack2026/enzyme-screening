"""Validate Component 1 against Rhea EC numbers (weak labels).

    python -m src.component1_classification.validate [--sample 2000] [--seed 0]

Ground truth per reaction, from any of its EC numbers:
    redox           EC 1.*      (oxidation and reduction pooled — EC doesn't say which side)
    hydrolysis      EC 3.*
    decarboxylation EC 4.1.1.*

Only Rhea master reactions (direction UN) that have an EC number are scored. EC is a
proxy, not truth: e.g. some EC 1 reactions genuinely consume water and split the
substrate, and some EC 3 reactions are not net hydrolyses as written in Rhea.
"""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

from src.component1_classification.classify import classify_reaction

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

TARGETS = {
    "redox": (lambda ecs: any(ec.startswith("1.") for ec in ecs),
              lambda labels: "oxidation" in labels or "reduction" in labels),
    "hydrolysis": (lambda ecs: any(ec.startswith("3.") for ec in ecs),
                   lambda labels: "hydrolysis" in labels),
    "decarboxylation": (lambda ecs: any(ec.startswith("4.1.1.") for ec in ecs),
                        lambda labels: "decarboxylation" in labels),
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


def split_reaction_smiles(rxn):
    reactants, _, products = rxn.split(">")
    return reactants.split("."), products.split(".")


def evaluate(data_dir=RAW_DIR, sample=2000, seed=0):
    smiles = load_reaction_smiles(data_dir / "rhea-reaction-smiles.tsv")
    ec_map = load_rhea2ec(data_dir / "rhea2ec.tsv")

    df = smiles[smiles["rhea_id"].isin(ec_map.keys())]
    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=seed)

    counts = {t: Counter() for t in TARGETS}
    label_counts, failures = Counter(), 0
    for rhea_id, rxn in zip(df["rhea_id"], df["smiles"]):
        try:
            labels = classify_reaction(*split_reaction_smiles(rxn))["reaction_classes"]
        except Exception:
            failures += 1
            continue
        label_counts.update(labels or ["(none)"])
        ecs = ec_map[rhea_id]
        for target, (is_true, is_pred) in TARGETS.items():
            truth, pred = is_true(ecs), is_pred(labels)
            counts[target]["tp" if truth and pred else
                           "fp" if pred else
                           "fn" if truth else "tn"] += 1

    print(f"scored {len(df) - failures} reactions with EC labels "
          f"({failures} failed to parse/classify)\n")
    print(f"{'class':<16}{'TP':>6}{'FP':>6}{'FN':>6}{'precision':>11}{'recall':>8}")
    for target, c in counts.items():
        precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else float("nan")
        recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else float("nan")
        print(f"{target:<16}{c['tp']:>6}{c['fp']:>6}{c['fn']:>6}{precision:>11.3f}{recall:>8.3f}")
    print("\npredicted label counts:", dict(label_counts.most_common()))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--sample", type=int, default=2000, help="0 = all reactions")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")  # [H+] and unparseable Rhea SMILES are noisy
    evaluate(args.data_dir, args.sample, args.seed)


if __name__ == "__main__":
    main()
