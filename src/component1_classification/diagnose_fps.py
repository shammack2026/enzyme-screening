"""One-off diagnostic: where do the decarboxylation and hydrolysis false positives come from?

    python -m src.component1_classification.diagnose_fps

For each class, breaks the false positives (predicted, but EC says otherwise) down by EC
first digit. A reaction with ECs in several classes is listed under the combined key,
e.g. "1,4". For decarboxylation it also counts how many FPs are redox true positives
(EC 1 and labelled oxidation/reduction) — i.e. oxidative decarboxylations.
"""

from collections import Counter

from rdkit import RDLogger

from src.component1_classification.classify import classify_reaction
from src.component1_classification.validate import (
    RAW_DIR, TARGETS, load_directions, load_reaction_smiles, load_rhea2ec,
    master_reactions, split_reaction_smiles,
)

CLASSES = ("decarboxylation", "hydrolysis")


def ec_first_digits(ecs):
    return "EC " + ",".join(sorted({ec.split(".")[0] for ec in ecs}))


def ec_subclasses(ecs):
    return ",".join(sorted({".".join(ec.split(".")[:3]) for ec in ecs}))


def main(data_dir=RAW_DIR, top=10):
    RDLogger.DisableLog("rdApp.*")
    ec_map = load_rhea2ec(data_dir / "rhea2ec.tsv")
    df = master_reactions(load_reaction_smiles(data_dir / "rhea-reaction-smiles.tsv"),
                          ec_map, load_directions(data_dir / "rhea-directions.tsv"))

    is_redox_true, is_redox_pred = TARGETS["redox"]
    by_digit = {c: Counter() for c in CLASSES}
    by_subclass = {c: Counter() for c in CLASSES}  # FPs outside EC 1, for spotting real errors
    decarb_redox_tp = 0

    for rhea_id, rxn in zip(df["rhea_id"], df["smiles"]):
        try:
            labels = classify_reaction(*split_reaction_smiles(rxn))["reaction_classes"]
        except Exception:
            continue
        ecs = ec_map[rhea_id]
        for c in CLASSES:
            is_true, is_pred = TARGETS[c]
            if not is_pred(labels) or is_true(ecs):
                continue
            by_digit[c][ec_first_digits(ecs)] += 1
            if not is_redox_true(ecs):
                by_subclass[c][ec_subclasses(ecs)] += 1
            if c == "decarboxylation" and is_redox_true(ecs) and is_redox_pred(labels):
                decarb_redox_tp += 1

    for c in CLASSES:
        total = sum(by_digit[c].values())
        print(f"{c} false positives: {total}")
        for key, n in by_digit[c].most_common():
            print(f"  {key:<12}{n:>5}  {n / total:6.1%}")
        if c == "decarboxylation":
            print(f"  also redox true positives (oxidative decarboxylation): "
                  f"{decarb_redox_tp} ({decarb_redox_tp / total:.1%})")
        print(f"  top non-EC-1 subclasses:")
        for key, n in by_subclass[c].most_common(top):
            print(f"    {key:<24}{n:>5}")
        print()


if __name__ == "__main__":
    main()
