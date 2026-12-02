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
- Single-feature AUROC (ΔΔG): 0.698 pooled (abs ΔΔG 0.710)
- Single-feature AUROC (entropy): 0.786 pooled (BLOSUM62 0.683). Per gene: `results/phase3_single_feature_auroc.csv`.
- ThermoMPNN sign: positive = destabilizing (trained on -ddG_ML). Ran on full-length proteins.
- jackhmmer: Reference Proteomes, 3 iterations, E 1e-10; rows covering >= 50% of the protein, exact duplicates removed, gaps ignored. Settings fixed before seeing AUROCs.
- 10 variants dropped (6 SCN1A, 3 KCNQ2, 1 KCNQ3): their residues are insertions relative to the final jackhmmer model, so entropy is undefined (`results/phase3_dropped_unaligned.csv`). Final set: 2,073 variants (1,714 P / 359 B).
- Limitation: 3 iterations pulled in distant channels (KCNQ3 median identity to query about 0.36), so entropy reflects the wider channel family, and alignment depth differs by gene.

(My paragraph:)

## Phase 4 — Models
- Four out-of-fold prediction files, 2,073 variants each, every variant once. Repeat CNN run was byte-identical.
- Leakage check on placeholder entropy: flipping KCNQ2 labels left KCNQ2 predictions unchanged (Models 0, A, C).
- Caution: each fold tunes its own C, so probability scales differ between genes (Model 0 C ranged 0.001 to 0.1). Pooled AUROC mixes those scales; read it next to per-gene AUROC.
- Limitation: SCN1A, SCN2A and SCN8A are close relatives, so leave-one-gene-out still trains on similar proteins.

(My paragraph:)

## Phase 5 — Evaluation
- Main metric: mean of the five per-gene AUROCs; pooled beside it. Disclose: chosen after seeing both point estimates, before any CIs.
- Bootstrap: 1,000 resamples of whole residues within each gene (variants at one residue share image and entropy; 2,073 variants, 1,355 residues), same rows for every model. Resampling single variants gives nearly the same intervals.
- Mean per-gene AUROC [95% CI]: 0 0.837 [0.807, 0.863]; A 0.844 [0.815, 0.870]; B 0.851 [0.826, 0.877]; C 0.852 [0.825, 0.876].
- Mean per-gene differences: A−0 +0.007 [−0.003, 0.017]; B−0 +0.014 [−0.009, 0.037]; C−B +0.000 [−0.007, 0.007]; B−A +0.007 [−0.016, 0.030]. All include 0, and so does every single-gene difference.
- Pooled differences: A−0 +0.037 [0.024, 0.051]; B−0 −0.001 [−0.023, 0.023]; C−B +0.001 [−0.006, 0.008]; B−A −0.037 [−0.056, −0.017].
- AUPRC (chance = positive rate): mean per gene 0.929 / 0.927 / 0.938 / 0.937 (chance 0.745), no difference excludes 0. Pooled 0.930 / 0.955 / 0.945 / 0.948 (chance 0.827); A−0, B−0 and A over B exclude 0.
- Why pooled disagrees (checked after seeing results): 75% of pooled pairs compare variants from different genes. Same-gene pairs: 0.844 / 0.855 / 0.852 / 0.855; cross-gene pairs: 0.793 / 0.838 / 0.789 / 0.789. Giving every fold the same C (0.1 or more) lifts Model 0 pooled from 0.806 to about 0.829, so A−0 shrinks from 0.037 to about 0.013. Most, not all, of A's pooled gain over Model 0 is fold scale. Not tested for the CNNs.
- Draft interpretation: Within genes we found no clear difference between stability and structure (B−A CI −0.016 to 0.030), and neither clearly improved on conservation + BLOSUM62. This is not proof that they are equal. Adding ΔΔG to the CNN did little (C−B within about ±0.007). Stability's pooled advantage comes mainly from cross-gene comparisons and partly reflects how folds were scaled.
- Limits: CIs describe these five genes and these trained models, not new genes or retraining. No multiple-comparison correction. A and B also differ in method (logistic regression vs CNN), so B−A is not purely stability vs structure.

(My paragraph:)

## Phase 6 — Analysis
- Regions: UniProt topology of each protein, six groups. Pore = S5, pore helix, the stretch from pore helix to S6 (holds the selectivity filter), S6. SCN1A segment boundaries differ from its paralogs' by up to several residues, so edges are approximate.
- Missed (fixed before looking) = pathogenic variant scoring at or below its gene's 80%-specificity cutoff. The cutoff uses the test gene's benign labels, which is fine for describing errors but is not a deployable threshold. KCNQ2/KCNQ3 cutoffs rest on 31/32 benign variants.
- Overall missed: 0 30.4%, A 28.5%, B 25.4%, C 25.2%; B−A −0.031 [−0.091, 0.059].
- No region shows a B−A difference whose interval excludes 0 at 80% or 90% specificity. At probability 0.5, B misses more in large cytoplasmic parts (+0.162 [0.097, 0.224]) and overall (+0.033 [0.012, 0.055]), but 0.5 mixes fold scales. Pore and extracellular directions are not stable across cutoffs.
- A and B share most misses: 312 missed by both, 177 by A only, 124 by B only, 1,101 found by both.
- Contrast chosen after seeing results: every model misses fewer pathogenic variants in S4+pore than elsewhere (80% rule: 0 −0.123, A −0.122, B −0.198, C −0.161; intervals exclude 0 at all three cutoffs). In KCNQ3 Model 0 goes the other way (only 6 pathogenic variants elsewhere).
- But they also raise more false alarms there: benign flagged in S4+pore vs elsewhere, 80% rule: 0 33% vs 16%, A 33% vs 17%, B 46% vs 14%, C 44% vs 15%. For B and C the excess excludes 0 at every cutoff. Only 57 benign variants in S4+pore.
- Draft interpretation: the models miss fewer variants in S4 and the pore partly because they call more of everything there pathogenic. Training data are 94% pathogenic in these regions, and Model 0 shows the pattern without ΔΔG or an image, so it is not specific to stability or structure. It looks larger for B and C, but B vs A was not tested on this contrast.
- ΔΔG: medians higher for pathogenic than benign in all six regions; largest gap in extracellular loops (1.26 vs 0.09 kcal/mol), smallest in S4 (4 benign, uninformative) and short linkers. Descriptive only: not tested, and genes are mixed.
- Skipped: gain- vs loss-of-function comparison (optional). It needs functional labels from outside ClinVar; time goes to the report instead. Mention as future work.

(My paragraph:)

## Changes from proposal
- Switched ΔΔG tool from FoldX to ThermoMPNN (speed: scores all mutations per protein in one GPU pass).
- CNN seeds raised from 3 to 10, decided before any real Model B/C results: on placeholder data, two single-seed GPU runs with the same seed differed by up to 0.22 in predicted probability. Training was also made deterministic.
