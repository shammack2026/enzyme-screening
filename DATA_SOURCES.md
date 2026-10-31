# Data Sources & Design Decisions

Reference for the automated enzyme screening/selection pipeline. Single source of
truth for which dataset feeds which component, how to access it, and the known
pitfalls to design around. Build against this.

## Guiding principle

**Reuse data assembly; build the methods.** Every dataset below is reused for data
assembly. Every model, rule set, and optimizer is built from scratch — those are the
parts that constitute the actual contribution and that need to be understood and
defended, not the plumbing.

## The shared identifier backbone

Everything joins on a consistent identifier space:

- **Enzymes** → UniProt accession (e.g. `P00334`)
- **Reactions** → Rhea ID and/or EC number

Carry the **UniProt accession** through every component. When Component 3 emits
candidate enzymes, the accession is the key Component 4 uses to look up or predict
thermostability, and the key Component 5 ranks on. If the identifier space stays
consistent, "automatic hand-off between components" is a table join, not fuzzy
matching.

---

## Component 1 — Rule-Based Reaction Classification

**Build:** RDKit rules to detect oxidation, reduction, decarboxylation, hydrolysis
from reactant/product SMILES. (No shortcut — this is original work.)

**Reuse (validation set only):** Rhea
- `rhea-reaction-smiles.tsv` — reaction SMILES (RDKit-computed) = the input format
  your rules consume
- `rhea2ec.tsv` — EC numbers as a weak ground-truth label. First EC digit roughly
  maps to target classes: EC 1 = oxidoreductases (oxidation/reduction),
  EC 3 = hydrolases (hydrolysis), EC 4.1.1 = carboxy-lyases (decarboxylation).
- `rhea-relationships.tsv` — Rhea's own reaction hierarchy, as a secondary reference

Download: https://www.rhea-db.org/download (License: CC-BY-4.0)

**Note:** Clean oxidation/reduction/decarboxylation detection ideally wants atom
mapping. Without it, compare molecular formulas / functional-group counts
(decarboxylation = loss of CO2, hydrolysis = addition of H2O, etc.). Works for clear
cases, gets fragile fast — scope the rule set accordingly.

---

## Component 2 — Reaction Similarity & Candidate Enzyme Generation

**Build:** fingerprint + similarity (Tanimoto) retrieval that maps an input reaction
to similar known reactions, then returns their associated enzymes as candidates.

**Reuse:** Rhea
- `rhea-reaction-smiles.tsv` — the known-reaction database to search against
- `rhea2uniprot_sprot.tsv` — attaches enzyme sequences (via UniProt) to each reaction
- Optional: `cthoyt/rhea-fingerprints` (GitHub) publishes ready-made reaction SMILES +
  DRFP (differential reaction fingerprint) dataframes loadable directly from raw
  GitHub, plus pretrained EC classifiers. DRFP is a strong similarity representation.

Why Rhea over KEGG/BRENDA: SMILES-native and cleanly licensed. KEGG's API has usage
restrictions; BRENDA's strength is kinetics, not machine-readable structures.

---

## Component 3 — ML Enzyme–Reaction Compatibility

**Build:** negative sampling, feature extraction (reaction fingerprints + enzyme
sequence descriptors), and a supervised classifier (random forest baseline).

**Reuse (positive pairs + sequences):** pick one
- **ReactZyme** — 178,463 positive enzyme–reaction pairs (178,327 enzymes, 7,726
  reactions), from SwissProt + Rhea. Largest, closest to our task.
  Zenodo: https://zenodo.org/records/11494913
- **EnzymeMap / CLIPZyme** — 46,356 atom-mapped, balanced enzymatic reactions (16,776
  reactions, 12,749 enzymes), enzyme info from BRENDA. Smaller but atom-mapped (also
  helps Component 1).
- **ESP** — 18,351 pairs, substrate-focused. Simplest starting point.

**CRITICAL pitfall — negative sampling.** The datasets give positives; we generate
negatives. Random enzyme–reaction pairings make the task trivially easy and inflate
ROC-AUC into meaninglessness. Instead:
- sample *plausible* negatives (enzymes catalyzing related-but-different reactions)
- split by reaction or enzyme family so test cases aren't near-duplicates of training

This is the single most common reason these models look great in validation and mean
nothing.

---

## Component 4 — ML Enzyme Property Prediction (absolute Tm)

**Target decision:** absolute melting temperature (Tm), not mutational ΔTm.

**Build:** sequence descriptors (length, amino acid composition, physicochemical
features) + a regression model.

**Reuse:** **FLIP benchmark, "meltome" task, "mixed split."**
- Sequence → absolute Tm regression, already ML-ready with standard train/test splits
- Underlying data = Meltome Atlas (mass-spec thermal proteome profiling)
- **Use the mixed split:** sequences clustered by identity, 80% of clusters to train /
  20% to test — prevents performance overestimation from near-identical sequences
  leaking across the split
- Download: https://benchmark.protein.properties (a HuggingFace copy of the meltome
  mixed split also exists if easier to load)

**NOT ProThermDB** for this target. ProThermDB (~31,500 entries) is largely
*mutational* ΔΔG / ΔTm relative to a wild type — it answers "does this mutation
stabilize the protein," not "what is this enzyme's absolute Tm." Wrong shape for
per-candidate property prediction.

**Expectation setting:** Tm from simple sequence descriptors gives modest R². This is
a known-hard problem — frame it as a baseline, not a failure.

---

## Component 5 — Multiobjective Enzyme Selection & Optimization

**Build:** everything. Combine Component 3 compatibility scores + Component 4 property
predictions; balance objectives via weighting factors and/or Pareto optimization;
output a ranked candidate list.

**Reuse:** nothing external — consumes only the upstream model outputs.

**Validation:** controlled synthetic scenarios where the optimal answer is known, plus
sensitivity analysis on how rankings shift as weights change.

---

## Cross-cutting integration gotcha

Components draw enzymes from **different universes**: Component 3 candidates come from
ReactZyme/EnzymeMap (Rhea + SwissProt/BRENDA), while Component 4 trains on Meltome
Atlas proteins. They overlap but don't match.

**Consequence:** most candidate enzymes from Component 3 will have **no measured Tm** —
Component 4 must *predict* Tm for enzymes it never saw labeled. That's the model's job,
not a bug, but it means:
- Component 4 must be evaluated on **generalization** (→ mixed split), not just fit
- everything joins on UniProt accession — carry it through from Component 3

Raise this as a known design consideration in the writeup; it's sharper to name it
yourself than to be asked about it.

---

## First steps

Before any modeling, download the three reusable datasets and inspect their columns /
shapes:

1. Rhea: `rhea-reaction-smiles.tsv`, `rhea2ec.tsv`, `rhea2uniprot_sprot.tsv` (C1/C2)
2. ReactZyme (Zenodo) or EnzymeMap (C3)
3. FLIP meltome mixed split (C4)

Knowing the exact columns each provides is what makes the inter-component hand-off
concrete.
