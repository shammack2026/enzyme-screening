# Automated Enzyme Screening Pipeline

A five-component pipeline that takes a reaction (as reactant and product SMILES) and
returns a ranked list of candidate enzymes predicted to catalyse it. Every component
shares one data contract — a candidate table keyed on `uniprot_id` that accumulates
columns as it passes through — so the hand-off between components is a function chain
rather than glue code. See [ARCHITECTURE.md](ARCHITECTURE.md) for the contract and
[DATA_SOURCES.md](DATA_SOURCES.md) for which dataset feeds which component and why.

**Status: all five components implemented and chained end to end by `src/pipeline.py`.**

```bash
python -m src.pipeline      # the full demo on RHEA:10000, once the artifacts are built
```

| | component | entry point | state |
|---|---|---|---|
| C1 | rule-based reaction classification | `classify_reaction()` | done, validated |
| C2 | reaction similarity → candidate enzymes | `generate_candidates()` | done, validated |
| C3 | ML enzyme–reaction compatibility | `add_compatibility()` | done, validated |
| C4 | ML thermostability (Tm) prediction | `add_property()` | done, validated |
| C5 | multiobjective ranking | `rank()` | done, validated |

The guiding principle: **reuse data assembly, build the methods.** Every dataset is
reused as-is; every rule set, model and optimizer here is written from scratch.

---

## Setup

Developed on Python 3.14 (3.14.4, Linux/WSL); no version-specific features are used, so
3.11+ should work (untested below 3.14).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pulls rdkit, pandas, numpy, scikit-learn, scipy, matplotlib, drfp,
biopython, pyarrow, xgboost, joblib, requests, jupyter and pytest. xgboost is needed only
for C4's optional `--model xgb|both` comparison; the saved model is a scikit-learn forest.
There is deliberately **no PyTorch dependency** (see "Why ReactZyme's own splits are
unused" below).

## Running the tests

```bash
python -m pytest            # 116 tests
```

114 of the 116 tests use small in-memory fixtures and pass with **no data downloaded**
(verified by hiding the artifacts); the 2 remaining tests skip automatically until the C2
index and the models are built. This is the quickest way
to confirm a working install.

---

## Downloading the data

Nothing in `data/raw/` is version-controlled; all of it is re-downloadable. Total ≈ 240 MB.

**Rhea** (C1 validation, C2 index) — CC-BY-4.0, <https://www.rhea-db.org/download>:

```bash
cd data/raw
for f in rhea-reaction-smiles.tsv rhea2ec.tsv rhea-directions.tsv rhea2uniprot_sprot.tsv; do
  curl -L -o "$f" "https://ftp.expasy.org/databases/rhea/tsv/$f"
done
```

**ReactZyme** (C3 training) — MIT, <https://zenodo.org/records/11494913>:

```bash
mkdir -p data/raw/reactzyme && cd data/raw/reactzyme
curl -L -o cleaned_uniprot_rhea.tsv \
  "https://zenodo.org/api/records/11494913/files/cleaned_uniprot_rhea.tsv/content"
```

`cleaned_uniprot_rhea.tsv` (87 MB) is the only ReactZyme file the code reads. The record
also publishes three `.pt` split archives, which this project does not use.

**FLIP meltome** (C4) — the HuggingFace copy of the FLIP clusters table, which carries the
cluster assignments the mixed split needs:

```bash
mkdir -p data/raw/meltome && curl -L -o data/raw/meltome/flip_clusters.parquet \
  "https://huggingface.co/api/datasets/cradle-bio/FLIP_clusters/parquet/default/train/0.parquet"
```

## Building the derived artefacts

Both are git-ignored (`*.npz`, `*.pkl`) and must be regenerated after cloning:

```bash
python -m src.component2_similarity.build_index    # ~5 min  → component2_index.npz (2.6 MB)
python -m src.component3_compatibility.train       # ~4 min  → component3_model.pkl (608 MB)
python -m src.component4_property.train            # ~1 min  → component4_model.pkl
```

`build_index` must run first: C3 reuses the C2 fingerprints, so a reaction is encoded
identically whether it is a training example or a live query.

## Reproducing the reported numbers

```bash
python -m src.component1_classification.validate --sample 0   # ~20 s
python -m src.component2_similarity.validate                  # ~20 s
python -m src.component3_compatibility.train                  # ~4 min
python -m src.component4_property.train --model both          # ~2 min
```

Results are written to `data/processed/component{1,3,4}_validation.csv` (committed, so the
reported numbers can be diffed against a re-run). All three are seeded and deterministic.

---

## Results

### C1 — rule-based classification vs. Rhea EC labels

7,390 EC-labelled master reactions, 0 parse failures. EC is a *weak* label: the first
digit maps only roughly onto the target classes (EC 1 ≈ redox, EC 3 ≈ hydrolysis,
EC 4.1.1 ≈ decarboxylation).

| class | precision | recall | support |
|---|---|---|---|
| redox | 0.975 | 0.860 | 2556 |
| decarboxylation | 0.257 | 0.986 | 147 |
| hydrolysis | 0.711 | 0.942 | 979 |

**The decarboxylation precision is mostly a ground-truth artefact, not a chemistry
error.** `diagnose_fps.py` breaks the false positives down by EC digit: 66% are EC 1
(oxidative decarboxylases, of which 247 are simultaneously labelled as redox by the
classifier) and 23% are EC 2 (acyl transfers that release CO₂). All of them do release
CO₂ as Rhea writes them; EC 4.1.1 simply does not cover them. The genuine errors are a
small minority — the clearest being EC 4.2.3 reactions in the hydrolysis column, where
diphosphate loss plus water addition mimics hydrolysis.

Redox recall is capped by the cofactor lookup table: reactions oxidised by FAD, quinones
or cytochromes are missed. Adding their InChIKeys to `PARTICIPANT_INCHIKEYS` is the
obvious extension.

### C2 — retrieval, leave-one-out recall@k

1,000 held-out reactions. Each query reaction is **removed from the index** before its own
SMILES is used as the query, otherwise every reaction trivially retrieves itself at
similarity 1.0.

| k | 1 | 10 | 50 | 100 | 500 | anywhere |
|---|---|---|---|---|---|---|
| recall@k | 0.283 | 0.433 | 0.515 | 0.541 | 0.581 | 0.613 |

The **ceiling is 0.763**: for 24% of held-out reactions, no known enzyme is annotated to
any *other* indexed reaction, so no similarity method can retrieve it. Against that
ceiling, 0.613 is ~80% of what is achievable. Enzymes sharing a source reaction share a
score and are ordered arbitrarily (by accession), so small-k figures carry that noise.

### C3 — compatibility classifier, ROC AUC

Random forest (300 trees) on DRFP reaction bits + Biopython sequence descriptors;
60,000 positives stratified to cover every ReactZyme reaction, 1:1 negatives.

| split | trained on | tested on | ROC AUC | avg precision |
|---|---|---|---|---|
| reaction | random | random | 0.843 | 0.849 |
| **reaction** | **hard** | **hard** | **0.796** | **0.778** |
| reaction | random | hard | 0.611 | 0.611 |
| enzyme | random | random | 0.955 | 0.961 |
| **enzyme** | **hard** | **hard** | **0.924** | **0.930** |
| enzyme | random | hard | 0.841 | 0.852 |

The bold rows are the defensible numbers. **The reaction split is the honest one** — no
Rhea reaction appears on both sides, so the model must generalise to unseen chemistry.
The enzyme split stays high because a held-out enzyme's *reaction* is usually still in
training, and reaction identity carries most of the signal.

**Negative sampling dominates the result, exactly as DATA_SOURCES.md warns.** The
`random → hard` rows take the random-negative models and score them on hard negatives:
0.843 → 0.611 and 0.955 → 0.841. That collapse is the inflation random negatives buy you,
measured rather than asserted. Hard negatives here are reactions that are *similar*
(C2 DRFP Tanimoto) to one the enzyme really catalyses but that it is not annotated to —
which is the discrimination the pipeline actually needs.

### C4 — Tm regression, FLIP meltome mixed split

83,440 measurements over 33,989 unique sequences in 15,579 clusters. Trained on 66,747
rows from 12,463 clusters; tested on the 3,116 representatives of the held-out clusters.

| model | MAE (°C) | RMSE (°C) | R² |
|---|---|---|---|
| mean baseline | 8.04 | 11.30 | −0.000 |
| **random forest** | **5.52** | **7.41** | **0.570** |
| xgboost | 5.67 | 7.51 | 0.558 |

The random forest is saved as the model; xgboost was compared (`--model both`) and is
marginally worse here, so the simpler model stands. Train R² is 0.897 against test 0.570,
so the forest is fitting the training clusters hard — expected, and the reason the split
has to be cluster-based.

**R² ≈ 0.57 from composition descriptors alone is better than DATA_SOURCES.md's "modest"
expectation, but read it with two caveats.** First, much of the signal is organism-level:
thermophile proteins have distinctive amino-acid composition, so the model partly infers
"what kind of organism is this from" rather than the specific fold's stability. Second,
**predictions compress toward the mean** — sd(predicted) / sd(actual) = 0.70, the test
range is 41–89 °C against a true 28–99 °C, and only 177 of the 254 genuinely
thermostable (> 70 °C) sequences are predicted above 70 °C. 15.3% of test sequences are
off by more than 10 °C.

*Implication for C5:* `predicted_tm` discriminates much less between candidates than its
raw units suggest — on a real candidate list the spread was ~5 °C. Weighting raw
`compatibility_score` against raw `predicted_tm` would silently let compatibility dominate.
Both objectives should be normalised (z-scored or min-maxed over the candidate set) before
any weighted sum, and the Pareto path is the safer default.

### C5 — multiobjective ranking

No dataset and no metric to report: C5 is an optimizer, so it is validated on controlled
scenarios where the right answer is known by construction (31 tests) plus a weight
sensitivity sweep. The tests pin the behaviour that matters: a candidate dominating on both
objectives ranks first; a hand-built Pareto front is recovered exactly, with no dominated
point admitted and no front member dominating another; the `top_n` cap, the three
`ood_policy` modes and empty input all behave; and the ranking is deterministic under ties.

**Normalization is load-bearing, and a test guards it.** On a real candidate list for
pentanamide hydrolysis, `compatibility_score` spans 0.15-0.57 while `predicted_tm` spans
only 49.9-55.0 °C. A raw weighted sum is numerically dominated by the Tm column, so the
weights would be decorative. After normalization the sweep behaves as it should:

| w_tm | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| top pick | Q9TUI8 | O08914 | O08914 | O08914 | O08914 | P43251 |
| mean Tm of top 5 (°C) | 53.68 | 53.68 | 53.68 | 54.06 | 54.36 | 54.36 |
| top-5 shared with w_tm=0 | 5 | 5 | 5 | 4 | 3 | 3 |

The Pareto mode is the safer default for reporting, since it admits a candidate like
P43251 — weak compatibility (0.17) but the highest predicted Tm — to front 1 rather than
burying it, and leaves the trade-off explicit instead of resolving it with a weight nobody
can defend.

---

## Design decisions worth knowing

**Why ReactZyme's own splits are unused.** The three `.pt` archives are PyTorch pickles.
Reading them would mean unpickling a downloaded file (arbitrary code execution) and taking
on a PyTorch dependency that nothing else here needs — sklearn covers every model in this
project. All three split types are reproducible from the TSV anyway: group on Rhea master
ID (reaction split), on `Entry` (enzyme split), or on `Date of creation` (time split).
The only thing the published splits buy is leaderboard comparability against deep
graph/protein-LM models, which a descriptor-based random forest is not competing with.

**Two leakage traps in C3, both closed.** (1) On a reaction split, each side samples
negatives only from its own reactions — otherwise a training pair's hard negative can be a
*test* reaction, putting test chemistry into training. (2) Negatives are checked against
the full annotation table, so a reaction held out for an enzyme is never handed back to
that enzyme as a negative. Grouped splits are used throughout; a random split over pairs
would leak near-duplicates (one reaction can carry 4,000 enzymes).

**C2 and C3 draw enzymes from different universes — the integration gotcha in
DATA_SOURCES.md is real and measurable.** C2 retrieves from Rhea's full
`rhea2uniprot_sprot` (236,488 proteins, 14,339 reactions); C3 trains on ReactZyme
(178,451 enzymes, 10,776 indexed reactions). Worked example: for pentanamide hydrolysis,
C2's top hit is P95896 on RHEA:10000 at similarity 1.0, but C3 scores it only 0.17 —
because **RHEA:10000 does not appear in ReactZyme at all**, and P95896 appears there under
a different reaction. The model is not misbehaving (on held-out ReactZyme pairs, positives
score a median 0.78 vs 0.35 for negatives, AUC 0.876); the candidate is simply outside its
training distribution. **Implication for C5:** `compatibility_score` is trustworthy mainly
for candidates whose reactions ReactZyme covers. That coverage should be carried as its own
column rather than hidden inside the score. **That is what the `in_domain` flag does.**
`train.py` stores every Rhea reaction the final model actually saw in the model bundle, and
`add_compatibility` sets `in_domain` per candidate by comparing its `source_rhea_id` against
that set (bare and `RHEA:`-prefixed spellings both match; a missing or unparseable ID counts
as out of domain). C5's `ood_policy` tiers on it, so the P95896 case above now arrives
labelled rather than silently mixed in: it is flagged out-of-domain and ranked in the lower
tier instead of looking like a confident "incompatible" verdict.

The flag records the reactions the *trained model* saw, so how C3 is trained decides how
strict it is. **The defaults reproduce the shipped model**: 60,000 positives, stratified so
one positive per reaction is reserved before the rest are filled at random, which makes
`train_rhea_ids` cover **all 10,776** ReactZyme reactions. A flagged candidate therefore
means its chemistry is genuinely absent from ReactZyme, not merely missed by a subsample.

Overrides, if you need them: `--max-positives 5000` for a fast dev run, `--max-positives 0`
for all 242,505 positives (needs ~14 GB peak; the 60k default peaks at 3.8 GB in ~4 min),
and `--no-cover-all-reactions` to sample uniformly instead. The last two change which
reactions count as in-domain, and C5's tiering follows the flag — so a model trained with
narrower coverage will push more candidates into the flagged tier.

**Protonation and charge.** Rhea writes molecules as their pH 7.3 major microspecies, so
raw hydrogen counts move with protonation state. C1 therefore uses `H − formal charge`,
which is protonation-invariant, and matches cofactors on the first 14 characters of the
InChIKey (the connectivity block), so charged and neutral NADH match one entry. The redox
fallback uses a degree-of-reduction count rather than the naive "loses 2H / gains O",
which would label every hydrolysis an oxidation.

---

## Layout

```
src/component1_classification/   classify.py  validate.py  diagnose_fps.py
src/component2_similarity/       build_index.py  candidates.py  sequences.py  validate.py
src/component3_compatibility/    features.py  dataset.py  train.py  predict.py
src/component4_property/         features.py  train.py  predict.py
src/component5_optimization/     optimize.py
src/pipeline.py                  run_pipeline() — chains C1-C5, plus the CLI
tests/                           test_component1.py ... test_component5.py  test_pipeline.py
data/raw/                        downloaded datasets (git-ignored)
data/processed/                  validation CSVs (committed); index + model (git-ignored)
```

Each component's `validate.py` is a standalone CLI with `--help`. Shared Rhea loaders live
in `src/component1_classification/validate.py` and are imported by the later components.

## Pipeline usage (C1–C5)

The orchestrator is the normal entry point:

```python
from src.pipeline import run_pipeline

result = run_pipeline(["CCCCC(N)=O", "O"], ["CCCCC(=O)[O-]", "[NH4+]"], method="pareto")
result.reaction_classes     # ['hydrolysis'] — metadata; it does not filter candidates
result.n_retrieved          # 2940 candidates from C2
result.n_out_of_domain      # 8 flagged outside C3's training distribution
result.ranked               # the ranked table (ranked tier first, flagged tier below)
```

On the example reaction that prints 2,940 candidates retrieved, 100 ranked in-domain and
8 in the flagged tier. It unpacks as a tuple too
(`ranked, classes, features, n_retrieved, n_ood = result`).

Or call the components directly, which is what `run_pipeline` does:

```python
from src.component1_classification.classify import classify_reaction
from src.component2_similarity.candidates import generate_candidates
from src.component2_similarity.sequences import add_sequences
from src.component3_compatibility.predict import add_compatibility
from src.component4_property.predict import add_property
from src.component5_optimization.optimize import rank

reactants, products = ["CCCCC(N)=O", "O"], ["CCCCC(=O)[O-]", "[NH4+]"]

info  = classify_reaction(reactants, products)          # {'reaction_classes': ['hydrolysis'], ...}
cands = generate_candidates(reactants, products, top_k=10)
cands = add_sequences(cands)                            # + sequence  (UniProt REST)
cands = add_compatibility(reactants, products, cands)   # + compatibility_score, in_domain
cands = add_property(cands)                             # + predicted_tm (°C)
ranked = rank(cands, method="pareto")                   # + objective_score, rank, tier
```

`add_sequences` fetches from the UniProt REST API in batches of 100; its `source=`
argument accepts any `list[str] -> dict[accession, sequence]` callable, so a local
Swiss-Prot FASTA reader can replace the network call (that reader is not written yet).
Candidate lists are large — median 492 enzymes, up to 14,397 for promiscuous reactions —
so C4/C5 should expect to cap them.
