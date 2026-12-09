# Automated Enzyme Screening & Selection

Given a biochemical reaction, this workflow finds and ranks the enzymes most likely to
catalyze it — combining rule-based cheminformatics, two machine-learning models, and
multiobjective optimization into a single pipeline that runs end to end from one command.

**Input:** a reaction, as reactant and product SMILES.
**Output:** a ranked list of candidate enzymes, each with a compatibility score, a
predicted melting temperature, and a confidence flag.

> Built as a final project for CHE 497 (AI for Molecular, Materials, and Process
> Engineering). The emphasis is on honest validation and workflow design — every
> component is tested on its own, and the interesting results are the *limitations* the
> testing surfaced.

![Workflow diagram](docs/workflow.png)

## Results at a glance

| Component | Type | How it's validated | Headline result |
|---|---|---|---|
| **1 — Reaction classification** | Rule-based (RDKit) | Precision/recall vs. 7,390 EC-labeled Rhea reactions | Recall 0.86–0.99 across classes |
| **2 — Candidate retrieval** | Rule-based (DRFP + Tanimoto) | Leave-one-out recall@k on 1,000 reactions | recall@50 = 0.52 (ceiling 0.76) |
| **3 — Compatibility** | ML (random forest classifier) | ROC-AUC, reaction & enzyme splits, hard negatives | AUC 0.80 (reaction split, hard negatives) |
| **4 — Thermostability** | ML (random forest regressor) | MAE / R² on FLIP meltome (mixed split) | MAE 5.5 °C, R² 0.57 |
| **5 — Ranking** | Optimization (weighted sum + Pareto) | Correctness on controlled cases | Known-optimum & Pareto-front tests pass |

## Example

```text
$ python -m src.pipeline
reaction class : hydrolysis  (informational; does not filter candidates)
candidates     : 2940 retrieved, 8 flagged out-of-domain
ranked         : 108 rows (100 in-domain, 8 out-of-domain tier)

top 10 candidates:
 rank  uniprot     compat   Tm (C)   score  tier
    1  O00519       0.624     53.7   0.601  in_domain
    2  P97612       0.604     53.5   0.580  in_domain
    3  Q72L58       0.147     82.5   0.573  in_domain
    ...
```

Note rank 3: a weak compatibility (0.147) but a high predicted Tm (82.5 °C) still earns a
top spot — the optimizer normalizes the two objectives so thermostability actually counts.

## How it works

A single **candidate table**, created by Component 2 and keyed on UniProt ID, flows
through the pipeline and gains a column at each step — so the couplings are just "add a
column," with no manual steps between components.

1. **Reaction classification (rule-based).** RDKit detects the transformation(s) —
   oxidation, reduction, decarboxylation, hydrolysis — from the balanced participants
   (CO₂, H₂O, O₂, NAD(P)) and atom/functional-group changes. Multi-label.
2. **Candidate retrieval (rule-based).** Fingerprints the reaction with DRFP and ranks
   ~18,000 known Rhea reactions by Tanimoto similarity, expanding the closest matches to
   their enzymes. Creates the candidate table.
3. **Compatibility (ML).** A random forest scores whether each candidate enzyme actually
   catalyzes the reaction, from the reaction fingerprint plus sequence descriptors.
   Trained on ReactZyme.
4. **Thermostability (ML).** A random forest regresses absolute melting temperature from
   the enzyme sequence. Trained on the FLIP meltome benchmark.
5. **Ranking (optimization).** Normalizes the compatibility and Tm objectives and ranks
   by weighted sum or Pareto front, keeping out-of-distribution candidates in a separate
   flagged tier.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full data contract and
[`DATA_SOURCES.md`](DATA_SOURCES.md) for the data choices.

## Findings worth knowing

These are the results that make the project more than a wiring exercise:

- **Negative sampling can fake out a metric.** Trained and tested on easy (random)
  negatives, the compatibility model scores AUC 0.84 — but that same model collapses to
  0.61 (near chance) on *hard* negatives (enzymes on similar-but-different reactions).
  Tripling the training data did not close the gap, so the inflation is driven by the
  sampling strategy, not data volume. The honest number is 0.80, measured on hard
  negatives throughout.
- **A confident score can mean "never seen."** Component 2 retrieves from all of Rhea,
  but Component 3 only trained on part of it. A candidate whose reaction was never in
  training gets a low score that looks like "incompatible" but really means "unanchored."
  An `in_domain` coverage flag surfaces this instead of hiding it in the number.
- **Much of the thermostability signal is organism-level.** The Tm model partly detects
  thermophile organisms from amino-acid composition rather than fold-specific stability —
  which inflates R² across a multi-organism dataset but limits per-protein resolution.
- **Objectives must be normalized before combining.** Raw Tm (~50 °C) swamps raw
  compatibility (~0.3) in a weighted sum, so the weights would be decorative. Normalizing
  over the candidate set fixes it; Pareto ranking sidesteps the scale problem entirely.

## Limitations

- The enzyme representation is thin — 31 composition-level descriptors against 1,024
  reaction-fingerprint bits — so reaction identity dominates the compatibility model.
  Protein-language-model (ESM) embeddings are the evidence-backed next step.
- The compatibility model is trained on a 60,000-positive subsample that covers every
  ReactZyme reaction but not every pair (full training exceeded available memory).
- ~24% of reactions have enzymes annotated to no other reaction, so they are unreachable
  by similarity retrieval regardless of depth (the 0.76 recall ceiling).
- EC numbers are a weak ground-truth label for a chemical classifier, and the coverage
  flag is exact reaction-ID membership (a coarse, conservative proxy for "in distribution").

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

Datasets and trained models are not included (see `.gitignore`); they are regenerable
from the steps below.

```bash
# 1. Download the data (Rhea, ReactZyme, FLIP meltome) into data/raw/ — see DATA_SOURCES.md

# 2. Build Component 2's similarity index, then train Components 3 and 4
python -m src.component2_similarity.build_index
python -m src.component3_compatibility.train      # reproduces the shipped model
python -m src.component4_property.train

# 3. Run the full pipeline on the built-in example
python -m src.pipeline
```

Run the test suite (most tests need no data):

```bash
python -m pytest
```

## Data & citations

The workflow is built on public datasets, downloaded at reproduction time (not
redistributed here). Please cite the original work:

| Dataset | Use | License | Reference |
|---|---|---|---|
| **Rhea** | Reactions & EC labels (C1–C2) | CC-BY-4.0 | Lombardot et al., *Updates in Rhea: SPARQLing biochemical reaction data*, Nucleic Acids Research (2019) |
| **ReactZyme** | Enzyme–reaction pairs (C3) | MIT | *ReactZyme: A Benchmark for Enzyme-Reaction Prediction*, arXiv:2408.13659 (Zenodo 11494913) |
| **FLIP / Meltome Atlas** | Melting temperatures (C4) | AFL-3.0 | Dallago et al., *FLIP*, NeurIPS 2021; Jarzab et al., *Meltome atlas*, Nature Methods (2020) |

The FLIP meltome data was obtained via the third-party `cradle-bio/FLIP_clusters` copy on
Hugging Face rather than the official FLIP release. AFL-3.0 is the license declared by the
official [FLIP repository](https://github.com/J-SNACKKB/FLIP); the Hugging Face copy
declares no license of its own, so check terms before redistributing the data itself.

## Acknowledgements

Built with [RDKit](https://www.rdkit.org/), [scikit-learn](https://scikit-learn.org/),
[Biopython](https://biopython.org/), [XGBoost](https://xgboost.ai/), and the
**DRFP** differential reaction fingerprint (Probst et al., *Reaction classification and
yield prediction using the differential reaction fingerprint DRFP*, Digital Discovery,
2022), which Component 2 depends on directly.

## License

[MIT](LICENSE) © 2026 Shay Hammack
