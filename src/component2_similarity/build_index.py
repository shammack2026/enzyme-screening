"""Component 2 — build the reaction similarity index (run once, offline).

    python -m src.component2_similarity.build_index

Fingerprints every Rhea master reaction with DRFP and saves, in one compressed .npz:
    fps           uint8 (n_reactions, n_bits/8)  DRFP bits, np.packbits-packed
    rhea_ids      int64 (n_reactions,)           master Rhea ID of each fingerprint row
    pair_rhea     int64 (n_pairs,)               rhea2uniprot mapping as parallel arrays:
    pair_uniprot  str   (n_pairs,)               master Rhea ID -> Swiss-Prot accession
    n_bits, radius                               DRFP settings, reused for query encoding
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from drfp import DrfpEncoder
from rdkit import RDLogger

from src.component1_classification.validate import (
    RAW_DIR, load_directions, load_reaction_smiles, master_reactions,
)

PROCESSED_DIR = RAW_DIR.parent / "processed"
INDEX_PATH = PROCESSED_DIR / "component2_index.npz"

N_BITS = 2048
RADIUS = 3


def reaction_fingerprint(rxn_smiles, n_bits=N_BITS, radius=RADIUS):
    """DRFP bit vector (uint8 0/1) for one 'A.B>>C.D' reaction SMILES."""
    return DrfpEncoder.encode([rxn_smiles], n_folded_length=n_bits, radius=radius)[0]


def load_rhea2uniprot(path):
    """rhea2uniprot_sprot.tsv -> DataFrame(rhea_id, uniprot_id) of unique master pairs.

    Columns are RHEA_ID, DIRECTION, MASTER_ID, ID (UniProt accession). Directional rows
    repeat pairs already listed under the master, so pairs are keyed on MASTER_ID.
    """
    df = pd.read_csv(path, sep="\t", dtype=str)
    expected = {"RHEA_ID", "DIRECTION", "MASTER_ID", "ID"}
    if not expected <= set(df.columns):
        raise ValueError(f"{path}: expected columns {sorted(expected)}, got {list(df.columns)}")
    pairs = df[["MASTER_ID", "ID"]].drop_duplicates()
    return pd.DataFrame({"rhea_id": pairs["MASTER_ID"].astype(int).to_numpy(),
                         "uniprot_id": pairs["ID"].to_numpy()})


def build_index(data_dir=RAW_DIR, n_bits=N_BITS, radius=RADIUS):
    directions = load_directions(data_dir / "rhea-directions.tsv")
    smiles = load_reaction_smiles(data_dir / "rhea-reaction-smiles.tsv")
    reactions = master_reactions(smiles, directions, directions)

    fps, rhea_ids, failed = [], [], 0
    for i, (rhea_id, rxn) in enumerate(zip(reactions["rhea_id"], reactions["smiles"]), 1):
        try:
            fps.append(reaction_fingerprint(rxn, n_bits, radius))
            rhea_ids.append(rhea_id)
        except Exception:
            failed += 1
        if i % 2000 == 0:
            print(f"  fingerprinted {i}/{len(reactions)}")

    fps = np.array(fps, dtype=np.uint8)
    pairs = load_rhea2uniprot(data_dir / "rhea2uniprot_sprot.tsv")
    n_empty = int((fps.sum(axis=1) == 0).sum())
    print(f"{len(rhea_ids)} reactions fingerprinted ({failed} failed, {n_empty} all-zero, "
          f"e.g. transport with identical sides); {len(pairs)} reaction-enzyme pairs, "
          f"{pairs['rhea_id'].isin(rhea_ids).sum()} on indexed reactions")
    return {
        "fps": np.packbits(fps, axis=1),
        "rhea_ids": np.array(rhea_ids, dtype=np.int64),
        "pair_rhea": pairs["rhea_id"].to_numpy(dtype=np.int64),
        "pair_uniprot": pairs["uniprot_id"].to_numpy(dtype=str),
        "n_bits": np.int64(n_bits),
        "radius": np.int64(radius),
    }


def save_index(index, path=INDEX_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **index)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=INDEX_PATH)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    save_index(build_index(args.data_dir), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
