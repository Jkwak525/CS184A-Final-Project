# Notes (in my own words)

After each phase, write a short paragraph: what I did, why, and what I found. This becomes the first draft of the report.

## Phase 0 — Setup

## Phase 1 — Labeled variants
- Variants dropped for UniProt mismatch: 0 ClinVar, 0 gnomAD — after restricting both to each gene's main (MANE) transcript. Before that restriction gnomAD had 321 mismatches, all on alternative transcripts (see `results/phase1_*_counts.csv`).
- Final counts per gene (pathogenic / benign): KCNQ2 358/164, KCNQ3 32/189, SCN1A 996/289, SCN2A 354/229, SCN8A 263/241 — total 2,003/1,112 (3,115 variants). Figure: `figures/phase1_class_balance.png`.
- gnomAD variants removed because ClinVar calls them P/LP, VUS or conflicting: 1,687 (mostly VUS).

(My paragraph:)


## Phase 2 — Structures and images

## Phase 3 — Stability and conservation
- Single-feature AUROC (ΔΔG):
- Single-feature AUROC (entropy):

## Phase 4 — Models

## Phase 5 — Evaluation

## Phase 6 — Analysis

## Changes from proposal
- Switched ΔΔG tool from FoldX to ThermoMPNN (speed: scores all mutations per protein in one GPU pass).
