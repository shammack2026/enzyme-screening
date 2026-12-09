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
| `in_domain` | C3 | did C3 train on this candidate's source reaction? |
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
   │                                  (uniprot_id, source_rhea_id, similarity_score)
   │      add_sequences()          → + sequence
   │
   ├─ C3  add_compatibility()      → + compatibility_score, in_domain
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

### `src/component2_similarity/` — `build_index.py` + `candidates.py` + `sequences.py`
```python
# build_index.py — run once, offline; DRFP-fingerprints every Rhea master reaction and
#                  saves fingerprints + rhea2uniprot pairs to data/processed/component2_index.npz
generate_candidates(reactant_smiles, product_smiles, top_k=50) -> DataFrame
    # uniprot_id, source_rhea_id, similarity_score — one row per enzyme
add_sequences(candidates_df) -> DataFrame   # + sequence (UniProt REST; source is swappable)
```
Fingerprints the input reaction, ranks indexed reactions by Tanimoto, expands the top_k
reactions to their Swiss-Prot enzymes, keeps each enzyme's best match.
**Creates** the candidate table. Validated by leave-one-out recall@k (`validate.py`).

### `src/component3_compatibility/` — `features.py` + `dataset.py` + `train.py` + `predict.py`
```python
# train.py — run once, offline; trains RF on ReactZyme positives + sampled negatives,
#            saves data/processed/component3_model.pkl. Defaults (60k positives, stratified
#            to cover every reaction) reproduce the shipped model, whose stored
#            train_rhea_ids — and so in_domain — covers all 10,776 ReactZyme reactions.
#            Held-out ROC AUC: 0.796 reaction split, 0.924 enzyme split (hard negatives).
add_compatibility(reactant_smiles, product_smiles, candidates_df) -> DataFrame
    # + compatibility_score, in_domain   (needs the `sequence` column)
```
Features are the reaction's DRFP bits (reused from the C2 index, folded to 1024) plus
Biopython sequence descriptors. `dataset.py` holds the negative sampling — random or
hard (negatives drawn from C2's nearest reactions) at a configurable ratio — and the
grouped reaction/enzyme splits. ReactZyme's own `.pt` splits are deliberately unused;
see the module docstring. NOTE: negative sampling is the pitfall in DATA_SOURCES.md.

### `src/component4_property/` — `features.py` + `train.py` + `predict.py`
```python
# train.py — run once, offline; trains RandomForestRegressor (xgboost optional) on the
#            FLIP meltome mixed split, saves data/processed/component4_model.pkl
add_property(candidates_df) -> DataFrame   # + predicted_tm (deg C; needs `sequence`)
```
`features.py` imports C3's descriptors rather than redefining them, so a candidate's C3
and C4 features stay in step. The mixed split is reproduced from FLIP's cluster columns:
80% of clusters contribute all members to train, the held-out 20% contribute only their
representatives to test. Predicts Tm for candidates it never saw labeled.

### `src/component5_optimization/` — `optimize.py`
```python
rank(candidates_df, w_compat=0.5, w_tm=0.5, method="weighted"|"pareto",
     top_n=100, ood_policy="separate"|"exclude"|"include") -> DataFrame
    # + norm_compatibility, norm_tm, objective_score, tier, rank (+ pareto_front)
weight_sensitivity(candidates_df, k=10, n_steps=11) -> DataFrame   # sweep w_tm 0->1
```
Pure optimization — no model, no data. Both objectives are **min-max normalized over the
candidate set** before combining, because raw `compatibility_score` (0-1) and
`predicted_tm` (deg C, compressed toward the mean) are not comparable. `ood_policy` tiers
candidates on C3's boolean `in_domain` column (see the C3/C4 universe mismatch in
DATA_SOURCES.md), so a candidate scored outside C3's training distribution is tiered below
the ranked list rather than mixed into it. Validated on controlled scenarios + weight
sensitivity.

### Top level — `src/pipeline.py`
```python
run_pipeline(reactant_smiles, product_smiles, top_k=50, w_compat=0.5, w_tm=0.5,
             method="weighted", top_n=100, ood_policy="separate") -> PipelineResult
    # PipelineResult(ranked, reaction_classes, features, n_retrieved, n_out_of_domain)

python -m src.pipeline                      # built-in RHEA:10000 demo
python -m src.pipeline --reactants CCO O=O --products CC=O OO
```
Chains C1-C5 over the candidate table. Two things it does beyond calling them in order:
the three offline artifacts (C2 index, C3/C4 models) are checked **before** C2 runs and
before any sequence is fetched, so a missing one fails immediately naming the build command;
and C1's label is attached to the result as metadata only — C2 fingerprints the reaction
directly, so a misclassification can never shrink the candidate pool.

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
