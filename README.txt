===============================================================================
AUTOMATED ENZYME SCREENING & SELECTION
CHE 497 - AI for Molecular, Materials, and Process Engineering - Final Project
Shay Hammack
===============================================================================

CONTENTS
  1. What this is
  2. Requirements and setup
  3. Download the data
  4. How to run
  5. What to expect
  6. Trying a different reaction
  7. What is in this package
  8. Notes and data citations


-------------------------------------------------------------------------------
1. WHAT THIS IS
-------------------------------------------------------------------------------

Given a biochemical reaction as reactant and product SMILES, this workflow finds
and ranks the enzymes most likely to catalyze it. It chains five components into
one pipeline: (1) a rule-based RDKit classifier that labels the transformation as
oxidation, reduction, decarboxylation and/or hydrolysis; (2) a DRFP reaction-
fingerprint similarity search that retrieves candidate enzymes from ~18,000 known
Rhea reactions; (3) a random-forest classifier that scores whether each candidate
enzyme actually catalyzes the query reaction, trained on ReactZyme with hard
negatives; (4) a random-forest regressor that predicts each candidate's melting
temperature, trained on the FLIP meltome benchmark; and (5) a multiobjective
optimizer that normalizes the two objectives and ranks candidates by weighted sum
or Pareto front, keeping out-of-distribution candidates in a separate flagged
tier. Everything runs from the single notebook in this package.


-------------------------------------------------------------------------------
2. REQUIREMENTS AND SETUP
-------------------------------------------------------------------------------

Python 3.14 (developed and tested on 3.14.4). No version-specific features are
used, so 3.11+ should work, but it is untested below 3.14.

An internet connection is required while the notebook runs: enzyme sequences are
fetched from the UniProt REST API rather than shipped with this package.

From inside this package's folder:

    python3 -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

That installs rdkit, scikit-learn, biopython, numpy, pandas, matplotlib, drfp,
pyarrow, xgboost, joblib, requests, and jupyter, all version-pinned.


-------------------------------------------------------------------------------
3. DOWNLOAD THE DATA
-------------------------------------------------------------------------------

The raw datasets (~108 MB) are too large to include and are NOT in this package.
Download them with the commands below, run from this package's folder. The file
names and folders must match exactly, or the notebook's relative paths will not
resolve.

First create the folders:

    mkdir -p data/raw/reactzyme data/raw/meltome

(a) ReactZyme enzyme-reaction pairs - trains Component 3 (87 MB)

    curl -L -o data/raw/reactzyme/cleaned_uniprot_rhea.tsv \
      https://zenodo.org/records/11494913/files/cleaned_uniprot_rhea.tsv

(b) FLIP meltome melting temperatures - trains Component 4 (21 MB)

    NOTE: this file must be RENAMED to flip_clusters.parquet, as below.

    curl -L -o data/raw/meltome/flip_clusters.parquet \
      https://huggingface.co/datasets/cradle-bio/FLIP_clusters/resolve/main/data/train-00000-of-00001.parquet

Those two files are all that is required. The Component 2 similarity index ships
pre-built in this package (data/processed/component2_index.npz, 2.7 MB), because
building it fingerprints all 18,276 Rhea reactions and takes about 17 minutes.

OPTIONAL - only if you want the notebook to rebuild that index from scratch:
delete data/processed/component2_index.npz and download the three Rhea files
below (20 MB). The notebook detects the missing index and rebuilds it, which adds
roughly 17 minutes to the run.

    curl -L -o data/raw/rhea-reaction-smiles.tsv \
      https://ftp.expasy.org/databases/rhea/tsv/rhea-reaction-smiles.tsv
    curl -L -o data/raw/rhea-directions.tsv \
      https://ftp.expasy.org/databases/rhea/tsv/rhea-directions.tsv
    curl -L -o data/raw/rhea2uniprot_sprot.tsv \
      https://ftp.expasy.org/databases/rhea/tsv/rhea2uniprot_sprot.tsv

When you are done, the layout should look like this:

    <this folder>/
      Hammack_FinalCode.ipynb
      README.txt
      requirements.txt
      src/
      data/
        processed/
          component2_index.npz                   (shipped)
        raw/
          reactzyme/cleaned_uniprot_rhea.tsv      (downloaded, 87 MB)
          meltome/flip_clusters.parquet           (downloaded, 21 MB)

The notebook's first code cells print a check of every one of these files, with
an OK or MISSING marker, before doing any work.


-------------------------------------------------------------------------------
4. HOW TO RUN
-------------------------------------------------------------------------------

    jupyter notebook Hammack_FinalCode.ipynb

Then: Kernel > Restart & Run All.

That is the whole procedure. No cell needs editing, nothing is manual, and the
cells must not be run out of order (each one builds on the candidate table the
previous one produced).

If a required data file is missing, the notebook stops in Section 0 with a plain
message naming the file and pointing back to section 3 above, instead of failing
later with a confusing error.


-------------------------------------------------------------------------------
5. WHAT TO EXPECT
-------------------------------------------------------------------------------

Runtime: about 4 to 6 minutes for a complete Restart & Run All. The notebook
prints a timing for each section and a total at the end.

MODELS ARE RETRAINED DURING THE RUN. The trained model files are far too large to
ship (608 MB for Component 3, 512 MB for Component 4), so the notebook retrains
both from the downloaded data, with fixed seeds, as part of the run. They are
written to data/processed/notebook/.

To keep that fast enough, the notebook trains a reduced but fully reproducible
configuration - Component 3 on 25,000 positives with 200 trees instead of 60,000
with 300, and Component 4 with 100 trees instead of 300. Section 4 of the
notebook explains this and prints a table comparing the retrained numbers against
the full-scale numbers reported in the written report. Component 4 reproduces the
report almost exactly (R2 0.568 vs 0.570). Component 3's reaction-split results
and its headline negative-sampling finding both reproduce; its enzyme-split AUC
reads lower than the full-scale model's, for the reason given in that section.

Reproducibility: SEED = 0 is set once at the top of the notebook and threaded
into NumPy, Python's random module, and every scikit-learn random_state, so
re-running produces identical numbers.


-------------------------------------------------------------------------------
6. TRYING A DIFFERENT REACTION
-------------------------------------------------------------------------------

Section 1 of the notebook is a single input cell holding the reaction, and it is
the only cell meant to be edited:

    REACTANT_SMILES = ["CCCCC(N)=O", "O"]
    PRODUCT_SMILES  = ["CCCCC(=O)[O-]", "[NH4+]"]
    REACTION_LABEL  = "RHEA:10000  pentanamide + H2O -> pentanoate + NH4+"

It defaults to RHEA:10000, a hydrolysis, so the notebook runs out of the box.
Two other reactions are included in that cell, commented out - an oxidation
(RHEA:15149) and one that is both an oxidation and a decarboxylation
(RHEA:16189). Comment out the three active lines, uncomment one of those blocks,
and choose Kernel > Restart & Run All again. You can also write your own SMILES.

Every downstream cell reads only REACTANT_SMILES and PRODUCT_SMILES, so no other
cell needs to be touched. The workflow has been tested end to end on reactions
other than the default.


-------------------------------------------------------------------------------
7. WHAT IS IN THIS PACKAGE
-------------------------------------------------------------------------------

    Hammack_FinalCode.ipynb   the notebook, saved with all outputs and figures
    README.txt                this file
    requirements.txt          pinned dependencies
    src/                      the five components plus the pipeline orchestrator
      component1_classification/   rule-based reaction classification
      component2_similarity/       DRFP index, candidate retrieval, sequences
      component3_compatibility/    compatibility model: features, training, predict
      component4_property/         thermostability model: training, predict
      component5_optimization/     weighted-sum and Pareto ranking
      pipeline.py                  end-to-end orchestrator (C1 -> C5)
    data/processed/component2_index.npz   pre-built similarity index (2.7 MB)

The notebook imports from src/ rather than reimplementing anything, so the code
graded here is the same code the report describes.


-------------------------------------------------------------------------------
8. NOTES AND DATA CITATIONS
-------------------------------------------------------------------------------

The datasets are public and are downloaded at run time rather than redistributed
in this package. Please cite the original work:

  Rhea (reactions, EC labels) - CC-BY-4.0
    Lombardot et al., "Updates in Rhea: SPARQLing biochemical reaction data,"
    Nucleic Acids Research (2019).

  ReactZyme (enzyme-reaction pairs) - MIT
    "ReactZyme: A Benchmark for Enzyme-Reaction Prediction," arXiv:2408.13659;
    data from Zenodo record 11494913.

  FLIP / Meltome Atlas (melting temperatures) - AFL-3.0
    Dallago et al., "FLIP: Benchmark tasks in fitness landscape inference for
    proteins," NeurIPS 2021; Jarzab et al., "Meltome atlas," Nature Methods
    (2020). AFL-3.0 is the license of the official FLIP repository
    (github.com/J-SNACKKB/FLIP). The Hugging Face copy used above declares no
    license of its own, so check terms before redistributing the data itself.

  DRFP (reaction fingerprint, a direct dependency)
    Probst et al., "Reaction classification and yield prediction using the
    differential reaction fingerprint DRFP," Digital Discovery (2022).

Project code is MIT licensed.
