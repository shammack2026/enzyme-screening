"""Component 2 — reaction similarity -> candidate enzymes.

generate_candidates(reactant_smiles, product_smiles, top_k=50) -> DataFrame
    columns: uniprot_id, source_rhea_id, similarity_score

DRFP-fingerprints the query reaction, ranks indexed Rhea reactions by Tanimoto
similarity, takes the top_k most similar reactions that have Swiss-Prot enzymes, and
expands them to those enzymes — one row per uniprot_id, keeping its highest similarity
and the reaction that produced it. Uses the prebuilt index (see build_index.py).
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from src.component2_similarity.build_index import INDEX_PATH, reaction_fingerprint

COLUMNS = ["uniprot_id", "source_rhea_id", "similarity_score"]


class ReactionIndex:
    def __init__(self, fps, rhea_ids, pair_rhea, pair_uniprot, n_bits, radius):
        self.fps = fps  # packed bits, (n_reactions, n_bits/8)
        self.rhea_ids = rhea_ids
        self.n_bits, self.radius = int(n_bits), int(radius)
        pairs = pd.DataFrame({"rhea_id": pair_rhea, "uniprot_id": pair_uniprot})
        self.enzymes = pairs.groupby("rhea_id")["uniprot_id"].agg(sorted).to_dict()
        self.has_enzymes = np.isin(rhea_ids, list(self.enzymes))
        self.n_set = np.bitwise_count(fps).sum(axis=1)

    @classmethod
    def load(cls, path=INDEX_PATH):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — build it with `python -m src.component2_similarity.build_index`")
        with np.load(path) as z:
            return cls(**{k: z[k] for k in z.files})

    def tanimoto(self, fp):
        """Similarity of a 0/1 query fingerprint to every indexed reaction."""
        q = np.packbits(fp.astype(np.uint8))
        inter = np.bitwise_count(self.fps & q).sum(axis=1)
        union = self.n_set + int(np.bitwise_count(q).sum()) - inter
        return np.divide(inter, union, out=np.zeros(len(inter)), where=union > 0)


@lru_cache(maxsize=None)
def load_index(path=INDEX_PATH):
    return ReactionIndex.load(path)


def reaction_smiles(reactant_smiles, product_smiles):
    """Validate both sides and join them into 'A.B>>C.D' (DRFP accepts junk silently)."""
    for side, smiles in (("reactant", reactant_smiles), ("product", product_smiles)):
        if isinstance(smiles, str):
            raise TypeError(f"{side}_smiles must be a list of SMILES, not a str")
        if not smiles:
            raise ValueError(f"no {side} SMILES given")
        for smi in smiles:
            if not smi or Chem.MolFromSmiles(smi) is None:
                raise ValueError(f"could not parse {side} SMILES: {smi!r}")
    return ".".join(reactant_smiles) + ">>" + ".".join(product_smiles)


def generate_candidates(reactant_smiles: list[str], product_smiles: list[str], top_k: int = 50,
                        index: ReactionIndex | None = None,
                        exclude_rhea_ids=()) -> pd.DataFrame:
    """`exclude_rhea_ids` hides reactions from the search (leave-one-out validation)."""
    index = index or load_index()
    rxn = reaction_smiles(reactant_smiles, product_smiles)
    sim = index.tanimoto(reaction_fingerprint(rxn, index.n_bits, index.radius))

    eligible = index.has_enzymes & (sim > 0)
    if len(exclude_rhea_ids):
        eligible &= ~np.isin(index.rhea_ids, list(exclude_rhea_ids))
    rows = np.flatnonzero(eligible)
    # most similar first; ties broken by Rhea ID so results are deterministic
    top = rows[np.lexsort((index.rhea_ids[rows], -sim[rows]))][:top_k]

    records = [(uniprot_id, int(index.rhea_ids[i]), float(sim[i]))
               for i in top for uniprot_id in index.enzymes[index.rhea_ids[i]]]
    return (pd.DataFrame(records, columns=COLUMNS)
            .drop_duplicates("uniprot_id", keep="first")  # rows already ordered best-first
            .reset_index(drop=True))
