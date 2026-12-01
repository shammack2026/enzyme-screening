"""End-to-end pipeline: reaction SMILES in, ranked candidate enzymes out.

    python -m src.pipeline                                  # the built-in RHEA:10000 demo
    python -m src.pipeline --reactants CCO O=O --products CC=O OO

One function chains all five components over the shared candidate table described in
ARCHITECTURE.md. Each component takes the table and returns it with its own column(s)
added, so the hand-off is a function chain rather than glue code:

    C1  classify_reaction()  -> reaction_classes + features      (metadata; see below)
    C2  generate_candidates()-> uniprot_id, source_rhea_id, similarity_score
        add_sequences()      -> + sequence
    C3  add_compatibility()  -> + compatibility_score, in_domain
    C4  add_property()       -> + predicted_tm
    C5  rank()               -> + norm_*, objective_score, tier, rank (ordered)

C1's label is **informational only**. C2 fingerprints the reaction directly and never
consumes the class, so the label is attached to the result for reporting and is not used to
filter candidates — a misclassified reaction cannot silently shrink the candidate pool.

The prediction steps load artifacts built offline (the C2 index, the C3 and C4 models).
They are checked up front, before C2 runs and before any sequence is fetched, so a missing
artifact fails immediately with the command that builds it rather than halfway through.
"""

import argparse
from typing import NamedTuple

import pandas as pd

from src.component1_classification.classify import classify_reaction
from src.component2_similarity.build_index import INDEX_PATH
from src.component2_similarity.candidates import generate_candidates
from src.component2_similarity.sequences import add_sequences
from src.component3_compatibility.predict import add_compatibility
from src.component3_compatibility.train import MODEL_PATH as C3_MODEL_PATH
from src.component4_property.predict import add_property
from src.component4_property.train import MODEL_PATH as C4_MODEL_PATH
from src.component5_optimization.optimize import rank

# the running example: RHEA:10000, pentanamide + H2O = pentanoate + NH4+
EXAMPLE_REACTANTS = ["CCCCC(N)=O", "O"]
EXAMPLE_PRODUCTS = ["CCCCC(=O)[O-]", "[NH4+]"]

REQUIRED_ARTIFACTS = (
    (INDEX_PATH, "python -m src.component2_similarity.build_index"),
    (C3_MODEL_PATH, "python -m src.component3_compatibility.train"),
    (C4_MODEL_PATH, "python -m src.component4_property.train"),
)


class PipelineResult(NamedTuple):
    """Unpacks as a tuple; the named fields are the intended access."""
    ranked: pd.DataFrame
    reaction_classes: list[str]
    features: dict
    n_retrieved: int
    n_out_of_domain: int


def check_artifacts(artifacts=None):
    """Raise if any offline artifact is missing, naming the step that builds each one.

    `artifacts` is read at call time, not bound as a default, so the module-level list
    stays overridable.
    """
    artifacts = REQUIRED_ARTIFACTS if artifacts is None else artifacts
    missing = [(path, command) for path, command in artifacts if not path.exists()]
    if missing:
        detail = "\n".join(f"  {path} — build it with: {command}" for path, command in missing)
        raise FileNotFoundError(
            f"{len(missing)} pipeline artifact(s) missing:\n{detail}")


def run_pipeline(reactant_smiles: list[str], product_smiles: list[str], top_k: int = 50,
                 w_compat: float = 0.5, w_tm: float = 0.5, method: str = "weighted",
                 top_n: int = 100, ood_policy: str = "separate",
                 sequence_source=None, skip_artifact_check: bool = False) -> PipelineResult:
    """Run C1-C5 and return the ranked candidates plus C1's reaction classes.

    `sequence_source` is passed through to C2's add_sequences, so a local FASTA reader can
    stand in for the UniProt REST call.
    """
    if not skip_artifact_check:
        check_artifacts()

    classification = classify_reaction(reactant_smiles, product_smiles)

    candidates = generate_candidates(reactant_smiles, product_smiles, top_k=top_k)
    candidates = (add_sequences(candidates) if sequence_source is None
                  else add_sequences(candidates, source=sequence_source))

    candidates = add_compatibility(reactant_smiles, product_smiles, candidates)
    candidates = add_property(candidates)

    ranked = rank(candidates, w_compat=w_compat, w_tm=w_tm, method=method,
                  top_n=top_n, ood_policy=ood_policy)

    out_of_domain = int((~candidates["in_domain"].fillna(False).astype(bool)).sum()) \
        if "in_domain" in candidates.columns else 0
    return PipelineResult(
        ranked=ranked,
        reaction_classes=classification["reaction_classes"],
        features=classification["features"],
        n_retrieved=len(candidates),
        n_out_of_domain=out_of_domain,
    )


def format_summary(result: PipelineResult, show: int = 10) -> str:
    """Human-readable run summary: the label, the counts, and the top ranked enzymes."""
    classes = ", ".join(result.reaction_classes) or "none detected"
    lines = [
        f"reaction class : {classes}  (informational; does not filter candidates)",
        f"candidates     : {result.n_retrieved} retrieved, "
        f"{result.n_out_of_domain} flagged out-of-domain",
    ]
    if result.ranked.empty:
        lines.append("\nno candidates to rank.")
        return "\n".join(lines)

    tiers = result.ranked["tier"].value_counts().to_dict()
    lines.append(f"ranked         : {len(result.ranked)} rows "
                 f"({tiers.get('in_domain', 0)} in-domain, "
                 f"{tiers.get('out_of_domain', 0)} out-of-domain tier)")
    lines.append(f"\ntop {min(show, len(result.ranked))} candidates:")
    header = f"{'rank':>5}  {'uniprot':<10}{'compat':>8}{'Tm (C)':>9}{'score':>8}  tier"
    lines.append(header)
    for row in result.ranked.head(show).itertuples():
        compat = "    n/a" if pd.isna(row.compatibility_score) else f"{row.compatibility_score:8.3f}"
        tm = "      n/a" if pd.isna(row.predicted_tm) else f"{row.predicted_tm:9.1f}"
        lines.append(f"{row.rank:>5}  {row.uniprot_id:<10}{compat}{tm}"
                     f"{row.objective_score:8.3f}  {row.tier}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reactants", nargs="+", metavar="SMILES",
                        help=f"default: {' '.join(EXAMPLE_REACTANTS)}")
    parser.add_argument("--products", nargs="+", metavar="SMILES",
                        help=f"default: {' '.join(EXAMPLE_PRODUCTS)}")
    parser.add_argument("--top-k", type=int, default=50, help="C2 source reactions")
    parser.add_argument("--w-compat", type=float, default=0.5)
    parser.add_argument("--w-tm", type=float, default=0.5)
    parser.add_argument("--method", choices=("weighted", "pareto"), default="weighted")
    parser.add_argument("--top-n", type=int, default=100, help="C5 cap per tier")
    parser.add_argument("--ood-policy", choices=("separate", "exclude", "include"),
                        default="separate")
    parser.add_argument("--show", type=int, default=10, help="rows to print")
    args = parser.parse_args()

    if (args.reactants is None) != (args.products is None):
        parser.error("pass both --reactants and --products, or neither for the example")
    reactants = args.reactants or EXAMPLE_REACTANTS
    products = args.products or EXAMPLE_PRODUCTS
    if args.reactants is None:
        print("no reaction given — running the built-in example (RHEA:10000, "
              "pentanamide hydrolysis)\n")

    print(f"reactants      : {' + '.join(reactants)}")
    print(f"products       : {' + '.join(products)}")
    try:
        result = run_pipeline(reactants, products, top_k=args.top_k, w_compat=args.w_compat,
                              w_tm=args.w_tm, method=args.method, top_n=args.top_n,
                              ood_policy=args.ood_policy)
    except FileNotFoundError as error:
        raise SystemExit(f"\n{error}")   # the message already names each build step
    print(format_summary(result, show=args.show))


if __name__ == "__main__":
    main()
