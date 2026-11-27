# Notes (in my own words)

After each phase, write a short paragraph: what I did, why, and what I found. This becomes the first draft of the report.

## Phase 0 — Setup

## Phase 1 — Labeled variants
- Variants dropped for UniProt mismatch: 0 ClinVar, 0 gnomAD — after restricting both to each gene's main (MANE) transcript. Before that restriction gnomAD had 321 mismatches, all on alternative transcripts (see `results/phase1_*_counts.csv`).
- Final counts per gene (pathogenic / benign): KCNQ2 358/164, KCNQ3 32/189, SCN1A 996/289, SCN2A 354/229, SCN8A 263/241 — total 2,003/1,112 (3,115 variants). Figure: `figures/phase1_class_balance.png`.
- gnomAD variants removed because ClinVar calls them P/LP, VUS or conflicting: 1,687 (mostly VUS).

(My paragraph:)


## Phase 2 — Structures and images
- AlphaFold v6 canonical models (AF-<ID>-F1); sequence identical to UniProt for all 5 genes. (AlphaFold DB also has isoform models — avoided.)
- pLDDT ≥ 70 filter kept 85.9% of pathogenic but only 32.6% of benign variants → 1,720 P / 363 B (KCNQ2 32 B, KCNQ3 33 B). See `results/phase2_plddt_filter.csv`.
- Why keep 70: on all variants pLDDT alone gives AUROC 0.82 (a "folded vs disordered" confound); within pLDDT ≥ 70 it is 0.55. Filtering stops Model B winning by detecting disorder, and ΔΔG is meaningless in disordered regions anyway. Cost: conclusions apply to the well-folded parts of the channels.
- 1,363 images (one per position). Pore residue images = patchwork of distant segments packed together; C-terminal helix = single diagonal band.
- Limitation: AlphaFold models one chain. Na channels are one chain (pore complete); KCNQ pores are formed by 4 subunits, so KCNQ pore neighborhoods miss the other subunits.

(My paragraph:)

## Phase 3 — Stability and conservation
- Single-feature AUROC (ΔΔG):
- Single-feature AUROC (entropy):

## Phase 4 — Models

## Phase 5 — Evaluation

## Phase 6 — Analysis

## Changes from proposal
- Switched ΔΔG tool from FoldX to ThermoMPNN (speed: scores all mutations per protein in one GPU pass).
