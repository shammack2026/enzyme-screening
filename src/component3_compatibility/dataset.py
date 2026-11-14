"""Component 3 — training pairs, negative sampling, and grouped train/test splits.

ReactZyme gives positive enzyme-reaction pairs only; the negatives are ours to generate,
and how we generate them decides whether the measured AUC means anything:

  * "random" negatives pair an enzyme with a reaction drawn uniformly from the pool. Most
    such reactions are nothing like anything the enzyme does, so the task collapses into
    "does this reaction look like the kind this enzyme family acts on" and AUC inflates.
  * "hard" negatives pair an enzyme with a reaction that is *similar* (Component 2's DRFP
    Tanimoto) to one the enzyme really catalyses, but that it is not annotated to. This is
    the discrimination the pipeline actually needs from Component 3.

Splits are grouped, never random over pairs: a "reaction" split puts no Rhea master ID on
both sides, an "enzyme" split puts no accession on both sides. Random pair splits would
leak near-duplicate rows (the same reaction with 4,000 enzymes) across the split.

The .pt split archives ReactZyme publishes are deliberately unused: the same three split
types are reproducible from the TSV (group on Rhea ID, on Entry, or on Date of creation),
and reading them would mean unpickling a downloaded file.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.component1_classification.validate import RAW_DIR
from src.component3_compatibility.features import fold_bits

REACTZYME_TSV = RAW_DIR / "reactzyme" / "cleaned_uniprot_rhea.tsv"
NEIGHBOURS_PATH = RAW_DIR.parent / "processed" / "component3_neighbours.npz"

SPLIT_GROUPS = {"reaction": "rhea_id", "enzyme": "uniprot_id"}
NEGATIVE_STRATEGIES = ("random", "hard")


def load_pairs(path=REACTZYME_TSV, index=None) -> pd.DataFrame:
    """ReactZyme TSV -> one row per (enzyme, reaction) positive pair.

    Columns: Entry, EC number, Rhea ID (';'-joined 'RHEA:n' master IDs), Date of
    creation, Sequence. Pairs whose reaction is not in the Component 2 index are dropped,
    since those reactions have no fingerprint to featurize.
    """
    df = pd.read_csv(path, sep="\t", dtype=str)
    expected = {"Entry", "Rhea ID", "Sequence"}
    if not expected <= set(df.columns):
        raise ValueError(f"{path}: expected columns {sorted(expected)}, got {list(df.columns)}")
    df = df.dropna(subset=["Rhea ID", "Sequence"])
    exploded = df.assign(rhea_id=df["Rhea ID"].str.split(";")).explode("rhea_id")
    pairs = pd.DataFrame({
        "uniprot_id": exploded["Entry"].to_numpy(),
        "rhea_id": exploded["rhea_id"].str.removeprefix("RHEA:").astype(int).to_numpy(),
        "sequence": exploded["Sequence"].to_numpy(),
    }).drop_duplicates(["uniprot_id", "rhea_id"])
    if index is not None:
        pairs = pairs[pairs["rhea_id"].isin(index.rhea_ids)]
    return pairs.reset_index(drop=True)


def reaction_bit_lookup(index, n_bits=None):
    """{rhea_id: DRFP bit row} from the Component 2 index, optionally folded smaller."""
    bits = np.unpackbits(index.fps, axis=1)
    if n_bits:
        bits = fold_bits(bits, n_bits)
    return dict(zip(index.rhea_ids.tolist(), bits))


def reaction_neighbours(index, rhea_ids, top_n=50, block=512, cache_path=NEIGHBOURS_PATH):
    """For each reaction in `rhea_ids`, its `top_n` most Tanimoto-similar other reactions.

    Returns (ids, neighbours) where neighbours[i] holds Rhea IDs ordered by decreasing
    similarity to ids[i]. Computed by blocked matmul over unpacked bits and cached, since
    it is reused by every hard-negative run.
    """
    ids = np.unique(np.asarray(rhea_ids, dtype=np.int64))
    top_n = min(top_n, len(ids) - 1)  # a reaction is never its own neighbour
    if top_n < 1:
        raise ValueError("need at least two reactions to compute neighbours")
    cache_path = Path(cache_path) if cache_path else None
    if cache_path and cache_path.exists():
        with np.load(cache_path) as z:
            if np.array_equal(z["ids"], ids) and z["neighbours"].shape[1] >= top_n:
                return z["ids"], z["neighbours"][:, :top_n]

    row_of = {rid: i for i, rid in enumerate(index.rhea_ids.tolist())}
    bits = np.unpackbits(index.fps, axis=1)[[row_of[r] for r in ids.tolist()]].astype(np.float32)
    n_set = bits.sum(axis=1)
    neighbours = np.zeros((len(ids), top_n), dtype=np.int64)
    for start in range(0, len(ids), block):
        chunk = bits[start:start + block]
        inter = chunk @ bits.T
        union = n_set[start:start + block, None] + n_set[None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        np.fill_diagonal(sim[:, start:start + len(chunk)], -1.0)  # never its own neighbour
        top = np.argpartition(-sim, top_n, axis=1)[:, :top_n]
        order = np.take_along_axis(sim, top, axis=1).argsort(axis=1)[:, ::-1]
        neighbours[start:start + len(chunk)] = ids[np.take_along_axis(top, order, axis=1)]
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, ids=ids, neighbours=neighbours)
    return ids, neighbours


def build_dataset(pairs, strategy="hard", ratio=1, seed=0, index=None, top_n=50,
                  allowed_reactions=None, true_of=None, neighbours=None):
    """Positives from `pairs` plus `ratio` sampled negatives each; adds a `label` column.

    Hard negatives are drawn from the most similar reactions to the positive's own
    reaction; both strategies skip reactions the enzyme is actually annotated to.

    `allowed_reactions` restricts which reactions negatives may use — on a reaction split,
    each side is given its own reactions, so no reaction crosses the split via a negative.
    `true_of` ({uniprot_id: {rhea_id}}) should come from the *full* pair table when `pairs`
    is a subset, so a held-out true reaction is never sampled as a negative.
    `neighbours` is a precomputed (ids, table) from reaction_neighbours, shared across runs.
    """
    if strategy not in NEGATIVE_STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {NEGATIVE_STRATEGIES}")
    rng = np.random.default_rng(seed)
    pool = np.unique(pairs["rhea_id"].to_numpy() if allowed_reactions is None
                     else np.asarray(list(allowed_reactions), dtype=np.int64))
    allowed = set(pool.tolist())
    if true_of is None:
        true_of = pairs.groupby("uniprot_id")["rhea_id"].agg(set).to_dict()

    if strategy == "hard":
        if neighbours is None:
            if index is None:
                raise ValueError("hard negatives need the Component 2 index or a neighbour table")
            neighbours = reaction_neighbours(
                index, np.union1d(pool, pairs["rhea_id"].to_numpy()), top_n=top_n)
        ids, table = neighbours
        neighbours_of = {rid: table[i] for i, rid in enumerate(ids.tolist())}

    rows = []
    for uniprot_id, rhea_id, sequence in pairs.itertuples(index=False):
        excluded = true_of[uniprot_id]
        if strategy == "hard":
            options = [r for r in neighbours_of[rhea_id].tolist()
                       if r not in excluded and r in allowed]
            picked = (rng.choice(options, size=min(ratio, len(options)), replace=False)
                      if options else [])
        else:
            picked, attempts = [], 0
            while len(picked) < ratio and attempts < 10 * ratio:
                candidate = int(rng.choice(pool))
                attempts += 1
                if candidate not in excluded and candidate not in picked:
                    picked.append(candidate)
        rows.extend((uniprot_id, int(r), sequence, 0) for r in picked)

    negatives = pd.DataFrame(rows, columns=["uniprot_id", "rhea_id", "sequence", "label"])
    positives = pairs.assign(label=1)
    return (pd.concat([positives, negatives], ignore_index=True)
            .sample(frac=1.0, random_state=seed).reset_index(drop=True))


def grouped_split(data, split="reaction", test_size=0.2, seed=0):
    """Train/test index arrays with no `split` group appearing on both sides."""
    if split not in SPLIT_GROUPS:
        raise ValueError(f"unknown split {split!r}, expected one of {tuple(SPLIT_GROUPS)}")
    groups = data[SPLIT_GROUPS[split]]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(splitter.split(data, groups=groups))
