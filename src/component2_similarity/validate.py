"""Validate Component 2 retrieval: leave-one-out recall@k over Rhea reactions.

    python -m src.component2_similarity.validate [--sample 1000] [--seed 0] [--top-k 50]

For each sampled Rhea reaction with known Swiss-Prot enzymes, the reaction itself is
hidden from the index and its SMILES is used as the query. A hit@k means at least one of
its known enzymes is among the first k candidate rows. This measures how well the
pipeline finds enzymes for a reaction Rhea doesn't contain yet, via similar reactions.

Caveats:
  * Enzymes from the same source reaction share a score, so their order within it
    (alphabetical by accession) is arbitrary — small-k recall carries that noise.
  * "ceiling" = the share of held-out reactions where some known enzyme is also annotated
    to another indexed reaction; no similarity method can find enzymes beyond that.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import RDLogger

from src.component1_classification.validate import (
    RAW_DIR, load_directions, load_reaction_smiles, master_reactions, split_reaction_smiles,
)
from src.component2_similarity.candidates import generate_candidates, load_index

KS = (1, 10, 50, 100, 500)


def evaluate(data_dir=RAW_DIR, sample=1000, seed=0, top_k=50, ks=KS):
    index = load_index()
    rng = np.random.default_rng(seed)
    pool = index.rhea_ids[index.has_enzymes]
    held_out = rng.choice(pool, size=min(sample, len(pool)), replace=False) if sample else pool

    directions = load_directions(data_dir / "rhea-directions.tsv")
    smiles = master_reactions(load_reaction_smiles(data_dir / "rhea-reaction-smiles.tsv"),
                              held_out, directions)

    reactions_of = defaultdict(set)  # uniprot_id -> reactions it is annotated to
    for rhea_id in pool:
        for uniprot_id in index.enzymes[rhea_id]:
            reactions_of[uniprot_id].add(rhea_id)

    hits, ceiling, empty, list_lengths, top_sims = np.zeros(len(ks) + 1), 0, 0, [], []
    for rhea_id, rxn in zip(smiles["rhea_id"], smiles["smiles"]):
        true = set(index.enzymes[rhea_id])
        ceiling += any(reactions_of[u] - {rhea_id} for u in true)
        cands = generate_candidates(*split_reaction_smiles(rxn), top_k=top_k,
                                    index=index, exclude_rhea_ids=[rhea_id])
        if cands.empty:
            empty += 1
            continue
        list_lengths.append(len(cands))
        top_sims.append(cands["similarity_score"].iloc[0])
        is_true = cands["uniprot_id"].isin(true).to_numpy()
        first_hit = np.argmax(is_true) if is_true.any() else np.inf
        hits += [first_hit < k for k in ks] + [is_true.any()]

    n = len(smiles)
    print(f"held out {n} reactions with known enzymes (top_k={top_k} source reactions each); "
          f"{empty} returned no candidates (all-zero fingerprint or no similar reaction)\n")
    print(f"{'k':>8}{'recall@k':>10}")
    for k, h in zip(ks, hits):
        print(f"{k:>8}{h / n:>10.3f}")
    print(f"{'all':>8}{hits[-1] / n:>10.3f}   (any true enzyme anywhere in the candidate list)")
    print(f"{'ceiling':>8}{ceiling / n:>10.3f}   (true enzyme annotated to another reaction)")
    print(f"\ncandidate list length: median {np.median(list_lengths):.0f}, "
          f"max {max(list_lengths)}; top-1 similarity: median {np.median(top_sims):.3f}")
    return dict(zip([*ks, "all"], hits / n)) | {"ceiling": ceiling / n}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--sample", type=int, default=1000, help="0 = all reactions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    evaluate(args.data_dir, args.sample, args.seed, args.top_k)


if __name__ == "__main__":
    main()
