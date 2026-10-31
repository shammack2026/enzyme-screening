# Architecture & Data Flow

How the five components connect. The design goal: intermediate results pass
automatically between components. This is achieved by making every component share
**one data contract** — a single candidate table that flows through the pipeline and
accumulates columns. Everything keys on `uniprot_id`.

## The data contract (the backbone)

A pandas DataFrame, one row per candidate enzyme, growing left-to-right as it passes
through the pipeline:

| column | added by | meaning |
|---|---|---|
| `uniprot_id` | C2 | enzyme identifier — the join key |
| `sequence` | C2 | amino acid sequence |
| `source_rhea_id` | C2 | which known reaction it matched |
| `similarity_score` | C2 | Tanimoto similarity to the input reaction |
| `compatibility_score` | C3 | P(enzyme catalyzes the input reaction) |
| `predicted_tm` | C4 | predicted melting temperature (°C) |
| `objective_score` / `rank` | C5 | final ranking |

If every component takes this table and returns it with its column(s) added, the
hand-off is a function chain — no glue code.

## Pipeline flow

```
input: reactant_smiles, product_smiles
   │
   ├─ C1  classify_reaction()      → reaction_classes + features (annotates the run)
   │
   ├─ C2  generate_candidates()    → CREATES candidate table
   │                                  (uniprot_id, sequence, source_rhea_id, similarity_score)
   │
   ├─ C3  add_compatibility()      → + compatibility_score
   │
   ├─ C4  add_property()           → + predicted_tm
   │
   └─ C5  rank()                   → + objective_score, sorted
        │
        output: ranked candidate enzymes
```

## What each folder exposes

### `src/component1_classification/` — `classify.py`
```python
classify_reaction(reactant_smiles, product_smiles) -> dict
    # {"reaction_classes": ["oxidation", "decarboxylation"], "features": {...}}  (multi-label)
```
RDKit parses the molecules, computes formula / functional-group deltas, applies the
rules. Output annotates the run (and can optionally filter what C2 searches for).
Validated against Rhea EC labels (see DATA_SOURCES.md).

### `src/component2_similarity/` — `candidates.py`
```python
generate_candidates(reaction_smiles, top_k=50) -> DataFrame
```
Loads the preprocessed Rhea reaction DB from `data/processed/`, fingerprints the input
reaction, ranks known reactions by Tanimoto, attaches enzymes via `rhea2uniprot`.
**Creates** the candidate table.

### `src/component3_compatibility/` — `train.py` + `predict.py`
```python
# train.py   — run once, offline; trains RF on ReactZyme/EnzymeMap, saves model.pkl
add_compatibility(reaction_smiles, candidates_df) -> DataFrame   # + compatibility_score
```
Featurizes the reaction + each enzyme sequence, runs the trained classifier.
NOTE: negative sampling strategy lives here — see the pitfall in DATA_SOURCES.md.

### `src/component4_property/` — `train.py` + `predict.py`
```python
# train.py   — run once, offline; trains regressor on FLIP meltome, saves model.pkl
add_property(candidates_df) -> DataFrame   # + predicted_tm
```
Featurizes each sequence (length, AA composition, physicochemical features), runs the
trained regressor. Predicts Tm for candidates it never saw labeled — evaluate on
generalization (FLIP mixed split).

### `src/component5_optimization/` — `optimize.py`
```python
rank(candidates_df, w_compat=0.5, w_tm=0.5, method="weighted"|"pareto") -> DataFrame
```
Combines `compatibility_score` + `predicted_tm`, returns the table sorted. Supports
weighted sum and Pareto front. Validate on controlled scenarios + weight sensitivity.

### Top level — `src/pipeline.py`
```python
def run_pipeline(reactant_smiles, product_smiles):
    info  = classify_reaction(reactant_smiles, product_smiles)   # C1
    cands = generate_candidates(reaction_smiles)                 # C2
    cands = add_compatibility(reaction_smiles, cands)            # C3
    cands = add_property(cands)                                  # C4
    return rank(cands)                                           # C5
```

### Shared — `src/data.py`
One place for loading/preprocessing the raw datasets (Rhea, ReactZyme, FLIP meltome)
from `data/raw/` into clean tables in `data/processed/`. Keeps I/O logic out of the
components.

## Two design rules

1. **Train offline, predict online.** C3 and C4 each separate `train.py` (run once,
   saves `model.pkl`) from `predict.py` (loads the model, runs on candidates). Never
   retrain inside `run_pipeline`.
2. **One join key.** Every table carries `uniprot_id` through from C2 onward, so the
   compatibility score and the Tm prediction always attach to the right enzyme.
