"""Component 3 — featurization of reactions and enzyme sequences.

A pair is featurized as [reaction DRFP bits | enzyme sequence descriptors]:

  * reaction — the DRFP bits already computed for Component 2's index, so a training
    reaction and a query reaction are encoded identically.
  * enzyme — AMINO_ACIDS fractions plus global physicochemical descriptors from
    Biopython's ProtParam. Cheap, interpretable, and no sequence model needed.

ProtParam rejects the non-standard residues that appear in a few hundred Swiss-Prot
sequences (B, O, U, X, Z), so descriptors are computed on the sequence with those
stripped out; `length` still counts the real sequence.
"""

import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_NON_STANDARD = str.maketrans("", "", "BOUXZ")

DESCRIPTOR_NAMES = [
    "length", "molecular_weight", "aromaticity", "instability_index",
    "isoelectric_point", "gravy", "helix_fraction", "turn_fraction", "sheet_fraction",
    "charge_ph7", "non_standard_fraction",
] + [f"frac_{aa}" for aa in AMINO_ACIDS]


def enzyme_descriptors(sequence: str) -> np.ndarray:
    """Physicochemical + composition descriptors for one amino-acid sequence."""
    clean = sequence.upper().translate(_NON_STANDARD)
    if not clean:
        return np.zeros(len(DESCRIPTOR_NAMES), dtype=np.float32)
    protein = ProteinAnalysis(clean)
    # amino_acids_percent is 0-100 in Biopython; store true fractions
    composition = {aa: pct / 100.0 for aa, pct in protein.amino_acids_percent.items()}
    helix, turn, sheet = protein.secondary_structure_fraction()
    return np.array([
        len(sequence),
        protein.molecular_weight(),
        protein.aromaticity(),
        protein.instability_index(),
        protein.isoelectric_point(),
        protein.gravy(),
        helix, turn, sheet,
        protein.charge_at_pH(7.0),
        1.0 - len(clean) / len(sequence),
        *(composition.get(aa, 0.0) for aa in AMINO_ACIDS),
    ], dtype=np.float32)


def descriptor_matrix(sequences, cache=None) -> np.ndarray:
    """Descriptors for many sequences; `cache` dict reuses repeated sequences."""
    cache = {} if cache is None else cache
    rows = []
    for seq in sequences:
        if seq not in cache:
            cache[seq] = enzyme_descriptors(seq)
        rows.append(cache[seq])
    return np.array(rows, dtype=np.float32)


def fold_bits(bits, n_bits):
    """Fold a bit matrix down to n_bits by OR-ing equal-width slices (standard folding)."""
    width = bits.shape[1]
    if n_bits == width:
        return bits
    if width % n_bits:
        raise ValueError(f"cannot fold {width} bits into {n_bits}")
    return bits.reshape(len(bits), width // n_bits, n_bits).max(axis=1)


def pair_features(reaction_bits, descriptors) -> np.ndarray:
    """Concatenate per-pair reaction bits and enzyme descriptors into the model matrix."""
    return np.hstack([reaction_bits.astype(np.float32), descriptors]).astype(np.float32)


def feature_names(n_bits):
    return [f"drfp_{i}" for i in range(n_bits)] + DESCRIPTOR_NAMES
