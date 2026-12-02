# CLAUDE.md — Epilepsy Ion Channel Variant Project

This file gives Claude Code the full context for this project. Read it at the start of every session.

## Who I am and how to work with me

- I'm Joseph, a 4th-year UC Irvine student (Business Information Management, Bioinformatics minor). Strong quantitative/finance background; newer to structural biology.
- This is the final project for my bioinformatics ML class. My professor allows AI tools but grades on **whether I understand what the code does and what the results mean**. Publication-level rigor is expected.
- **Before writing code for a new step, explain the concept in plain language first** (what it does, why it matters, what could go wrong). Keep the explanation short, then write the code.
- Write readable code: clear names, short functions, minimal comments. Prefer simple, standard approaches over clever ones. I need to defend every line.
- **Comment format (no other comments or docstrings):** one comment per function or code group, to the right of its middle line, with the arrow pointing at the code: `### <- this function exists to ...`. Explanations go in chat, `notes.md` or the README.
- After each phase, help me write a short paragraph in `notes.md` in my own words.
- Time is tight: ~2 weeks total. Flag scope risks early and suggest cuts rather than letting things slip.

## Research question

**Among epilepsy-associated ion channel variants, does a mutation's predicted effect on folding stability (destabilization) explain pathogenicity as well as its 3D structural location (structural context) does?**

One-sentence version: We train classifiers to predict whether epilepsy channel missense variants are pathogenic, and compare models built on stability against models built on 3D location, to learn which mechanism better explains disease.

This is an **association** study, not causal. We can say "structural context carries information that predicts pathogenicity," not "these variants cause epilepsy by X."

## Why it matters (for the report)

- ~50M people have epilepsy (WHO); up to 70% could be seizure-free with proper diagnosis/treatment; ~1/3 are drug-resistant.
- Genetic testing in early-onset epilepsy often returns variants of uncertain significance (VUS).
- In sodium channel genes, mechanism determines treatment: SCN1A loss-of-function (Dravet) → sodium channel blockers worsen seizures; SCN2A gain-of-function → blockers often help.
- Understanding *how* pathogenic variants break the protein improves VUS interpretation and points toward mechanism-matched treatment.

## Design (locked)

### Input / output
- Input: one missense variant (gene, position, wild-type aa, mutant aa)
- Output: probability the variant is pathogenic (supervised binary classification)

### Gene panel (start with 5, expand only if on schedule)
SCN1A, SCN2A, SCN8A, KCNQ2, KCNQ3 — see `config/genes.yaml`. Possible additions: KCNT1, CACNA1A, GRIN2A, GRIN2B.

### Features
1. **Stability:** predicted ΔΔG from **ThermoMPNN** (switched from FoldX for speed — FoldX is one mutation at a time and too slow for 2 weeks; note this change in the progress report). CHECK THE SIGN CONVENTION in ThermoMPNN's README.
2. **Structural context:** 2-channel 32×32 image per mutated position from the AlphaFold structure:
   - take the 32 residues nearest (Cα distance) to the mutated residue, including itself, sorted by sequence index
   - channel 1: pairwise Cα distance matrix, scaled (÷20 Å, clipped to 1)
   - channel 2: pairwise mean pLDDT ÷ 100
3. **Conservation + substitution (given to ALL models):** Shannon entropy per position from a jackhmmer MSA (EBI HMMER web server); BLOSUM62 score of the substitution. These are shared so model differences come only from stability vs. structure.

### Models
| Model | Inputs | Method |
|---|---|---|
| 0 Baseline | entropy + BLOSUM62 | L2 logistic regression |
| A Destabilization | baseline + ΔΔG + abs(ΔΔG) | L2 logistic regression |
| B Structural context | 32×32 image + baseline features | 2D CNN |
| C Combined | Model B + ΔΔG | 2D CNN |

CNN: conv3×3(16)→ReLU→maxpool→conv3×3(32)→ReLU→maxpool→flatten→concat tabular→dense→dropout→sigmoid. Class-weighted BCE, Adam, early stopping on a held-out *training* gene, 10 seeds averaged.

Logistic regression: `Pipeline(StandardScaler, LogisticRegression(class_weight="balanced"))`, tune C with GroupKFold on training genes only.

### Evaluation
- **Leave-one-gene-out CV** (no fixed split exists). One shared split function used by every model.
- Metrics: AUROC and AUPRC (report the positive-rate baseline for AUPRC), pooled and per gene.
- Bootstrap 95% CIs (1,000 resamples); paired bootstrap for differences (A−0, B−0, C−B, B−A).
- Save out-of-fold predictions to `results/predictions_<model>.csv`; all evaluation reads from these files.

### Analysis
- Map misclassified pathogenic variants to UniProt channel regions (transmembrane segments, voltage sensor S4, pore, loops).
- Optional (only if on schedule by day 9): gain- vs loss-of-function comparison of ΔΔG. Hypothesis: destabilization explains LoF, not GoF (an overactive channel must stay intact).

## Data sources
- **ClinVar** — `https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz`. Filter: GRCh38, gene in panel, missense (parse `p.Xxx123Yyy` from `Name`; drop `Ter` and `=`), review status ≥1 star. P/LP → 1, B/LB → 0, everything else dropped.
- **gnomAD** — per-gene missense export from the gnomAD browser, labeled 0 ("likely benign"); remove overlaps with ClinVar; optionally require allele count ≥2.
- **AlphaFold DB** — one structure per UniProt ID; pLDDT is in the B-factor column. Drop variants at residues with pLDDT < 70.
- **UniProt** — canonical sequences (for position checks) and region annotations.

## Critical pitfalls (check these!)
1. **Transcript/isoform mismatch:** ClinVar/gnomAD positions may use a transcript that differs from the UniProt canonical sequence. Verify the wild-type aa matches the UniProt sequence at that position; drop mismatches and RECORD how many were dropped.
2. **Data leakage:** never use the test gene for tuning, early stopping, or scaling. Always split by gene.
3. **ΔΔG sign convention:** if single-feature AUROC of ΔΔG is < 0.5, the sign is probably flipped.
4. **Class imbalance:** severe-disease genes have few benign ClinVar variants — that's why gnomAD is added and AUPRC is reported.
5. **Large proteins on 6 GB GPU:** if ThermoMPNN runs out of memory on ~2,000-residue proteins, run in domain-sized chunks.

## Known limitations (for the report)
ClinVar label circularity (older predictors used in classification); gnomAD ≠ confirmed benign; ThermoMPNN trained mostly on small soluble domains (domain shift to membrane channels); few genes; AlphaFold structures are predictions.

## Prior work to cite and differentiate from
- Brünger et al. (2023) *Brain* 146(3):923–934 — 163 structural features across 30 ion channels; pathogenic variants enriched at pore-lining and α-helix residues (statistical enrichment, not predictive comparison).
- Gerasimavicius, Liu & Marsh (2020) *Sci Rep* 10:15387 — FoldX ΔΔG distinguishes pathogenic from benign variants across many proteins (not ion-channel specific).
- Differentiation: they measured location OR stability; we compare which better *explains* pathogenicity in one epilepsy-channel dataset.

## Hardware
- **Desktop PC:** RTX 2060 (6 GB VRAM — measured with nvidia-smi/torch; earlier notes said 8 GB), 1 TB storage. Use for ThermoMPNN and CNN training (CUDA). Cannot run overnight — no jobs that need to run while I sleep.
- **MacBook:** fine for data cleaning, logistic regression, analysis, writing. PyTorch can use Apple Silicon GPU (MPS) if available.
- Code must run on both: pick device with `cuda` → `mps` → `cpu` fallback. Commit processed outputs (small CSVs/NPYs) so nothing has to be recomputed when switching machines. Large raw downloads stay out of git.

## Repo layout
```
config/genes.yaml          gene panel + UniProt IDs
data/raw/                  downloads (gitignored)
data/processed/            variants.csv, features.csv, patches/ (committed if small)
src/                       pipeline code (one module per step)
notebooks/                 exploration and sanity-check plots
results/                   predictions_*.csv, metrics tables
figures/                   final report figures
docs/project_plan.md       phase-by-phase plan with checkpoints
docs/proposal_summary.md   proposal text summary
notes.md                   my own-words notes per phase (report draft)
```

Suggested `src/` modules (create as we go): `data_clinvar.py`, `data_gnomad.py`, `uniprot.py`, `structures.py`, `patches.py`, `stability.py`, `conservation.py`, `build_features.py`, `splits.py`, `models_lr.py`, `models_cnn.py`, `evaluate.py`, `analysis.py`.

## Current status
Phase 0 done on PC (2026-11-25); repo at github.com/Jkwak525/CS184A-Final-Project.
Phase 1 done (2026-11-25): `data/processed/variants.csv` = 3,115 variants (2,003 P / 1,112 B).
Rebuild: `python -m src.data_clinvar`, `python -m src.data_gnomad`, `python -m src.build_variants`.
Decisions: both sources restricted to each gene's MANE transcript (refseq_transcript in genes.yaml); gnomAD via API with QC PASS + AC ≥ 2; gnomAD variants that ClinVar calls anything but B/LB are removed.
Phase 2 done (2026-11-27): `variants_filtered.csv` (pLDDT ≥ 70: 1,720 P / 363 B), `residues.csv`, 1,363 images in `data/processed/patches/` (patches.npy is gitignored — rebuild with `python -m src.structures` then `python -m src.patches`).
Decision: kept pLDDT ≥ 70 because unfiltered pLDDT alone has AUROC 0.82 (disorder confound) vs 0.55 after filtering.
Phase 3 done (2026-11-30): `features.csv` = 2,073 variants (1,714 P / 359 B; 10 dropped, no alignment at their residue). Rebuild: `python -m src.stability`, `python -m src.conservation`, `python -m src.build_features`.
Phase 4 done (2026-11-30): `results/predictions_{0,A,B,C}.csv`. Rebuild: `python -m src.models_lr`, `python -m src.models_cnn`.
Phase 5 done (2026-11-30): `results/phase5_*.csv`, `figures/phase5_model_comparison.png`. Rebuild: `python -m src.evaluate`, `python -m src.check_pooling`. Result: no clear difference between stability and structure within genes.
Decision: mean per-gene AUROC is the main metric, pooled reported beside it (chosen after seeing both point estimates; disclose). Bootstrap resamples residues within each gene.
Phase 6 done (2026-11-30; optional GoF/LoF comparison skipped 2026-12-01: needs new functional labels, time goes to the report): `results/phase6_*.csv`, `figures/phase6_*.png`. Rebuild: `python -m src.analysis`, `python -m src.check_regions`. Missed = below the gene's 80%-specificity cutoff (90% and 0.5 as sensitivity checks).
Open: MacBook environment; Phase 0–6 paragraphs in notes.md. Next: Phase 7 (writing).
