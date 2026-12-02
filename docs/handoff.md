# Handoff: Epilepsy Ion Channel Variant Project (PC → MacBook)

Written 2026-12-01. Give this file to Claude Code on the MacBook at the start of the session. It summarizes everything done on the PC (Phases 0–6) and what comes next. `CLAUDE.md` in the repo is still the main instruction file; read it too.

---

## 1. Get the repo

```bash
git clone https://github.com/Jkwak525/CS184A-Final-Project.git
cd CS184A-Final-Project
```

If the repo was already cloned, run `git pull`. The latest commit is `d45f2e9` (Phases 3–6).

Set up Python (the PC uses 3.11):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch          # default Mac build; uses Apple Silicon GPU (MPS) if available
```

**Nothing has to be recomputed for the report.** All processed data, predictions, result tables and figures are committed. These are not in git, and are only needed to rerun earlier steps:
- `data/raw/*`: ClinVar file, gnomAD exports, AlphaFold structures, ThermoMPNN, jackhmmer alignments.
- `data/processed/patches/patches.npy`: structural images. To rerun the CNNs, rebuild with `python -m src.structures` and then `python -m src.patches`.
- ThermoMPNN and jackhmmer were run on the PC. Don't rerun them on the Mac; `ddg.csv` and `entropy.csv` are committed.

To rerun evaluation and analysis only, which needs just committed files:

```bash
python -m src.evaluate        # ~3 min
python -m src.check_pooling
python -m src.analysis
python -m src.check_regions
```

---

## 2. How to work with Joseph

- Joseph is a 4th-year UC Irvine student (Business Information Management, Bioinformatics minor). He is strong in quantitative work and finance, and newer to structural biology.
- This is the final project for a bioinformatics ML class. The professor allows AI tools but **grades on whether Joseph understands what the code does and what the results mean.** Publication-level rigor is expected.
- **Now: Joseph is writing the report and the slide deck for the final presentation**, and wants to understand every phase well enough to answer questions afterward. Explain the concepts in plain language and quiz him if he asks. Don't just write text for him; his own words go in the "(My paragraph:)" slots in `notes.md`.
- Code comment style, which is required: no docstrings or other comments. Use one comment per function or code group, placed to the right of its middle line: `### <- this function exists to ...`.
- Write short functions with clear names, and prefer standard approaches. Commit or push only when Joseph asks.

---

## 3. Research question and design

**Question:** Among epilepsy-associated ion channel missense variants, does a mutation's predicted effect on folding stability (ΔΔG) explain pathogenicity as well as its 3D structural location does?

This is an association study, not a causal one.

**Genes (5):** SCN1A (P35498), SCN2A (Q99250), SCN8A (Q9UQD0), KCNQ2 (O43526), KCNQ3 (O43525).

**Labels:**
- Pathogenic (1): ClinVar P/LP.
- Benign (0): ClinVar B/LB plus gnomAD missense variants with QC PASS and AC ≥ 2, excluding any that ClinVar calls something other than B/LB.
- ClinVar entries need at least 1 review star.
- Both sources are restricted to each gene's MANE transcript.

**Features:**
- **Stability:** ThermoMPNN ΔΔG, where positive means destabilizing; also |ΔΔG|.
- **Structure:** a 2×32×32 image per residue, built from the 32 residues nearest by Cα distance. Channel 1 is distance ÷ 20 Å (clipped at 1); channel 2 is mean pLDDT ÷ 100. Source: the AlphaFold v6 model.
- **Shared by all models:** conservation as Shannon entropy from a jackhmmer alignment, and the BLOSUM62 score of the substitution.

**Models:**

| Model | Inputs | Method |
|---|---|---|
| 0 Baseline | entropy + BLOSUM62 | L2 logistic regression |
| A Stability | baseline + ΔΔG + abs(ΔΔG) | L2 logistic regression |
| B Structure | 32×32 image + baseline | 2D CNN |
| C Combined | B + ΔΔG | 2D CNN |

**Logistic regression:** StandardScaler, class-balanced, C tuned by GroupKFold on training genes only.

**CNN:**
- Architecture: conv(16) → pool → conv(32) → pool → concatenate tabular features → dense(64) → dropout 0.5.
- Training: class-weighted loss, Adam with learning rate 1e-3, batch size 64.
- Early stopping (patience 10) on the training gene closest to 20% of the training variants.
- 10 seeds averaged; training is deterministic on GPU.

**Evaluation:**
- Leave-one-gene-out: each gene is the test set once.
- Metrics: AUROC and AUPRC, pooled and per gene.
- Uncertainty: 1,000 bootstrap resamples, drawing **whole residues within each gene**, with paired differences.

---

## 4. Results by phase

### Phase 1: labeled variants
- 3,115 variants (2,003 pathogenic, 1,112 benign). No mismatches against UniProt once both sources were restricted to MANE transcripts.
- Pathogenic / benign by gene: KCNQ2 358/164, KCNQ3 32/189, SCN1A 996/289, SCN2A 354/229, SCN8A 263/241.

### Phase 2: structures
- Variants at residues with pLDDT < 70 were dropped, leaving 1,720 pathogenic and 363 benign.
- **Why:** before filtering, pLDDT alone has an AUROC of 0.82, because benign variants sit in disordered regions. After filtering it is 0.55. Without the filter, the structure model could win simply by detecting disorder.
- **Cost:** conclusions apply only to the well-folded parts of the channels.
- **KCNQ pores:** AlphaFold models a single chain, but a KCNQ pore is built from 4 subunits. KCNQ pore neighborhoods are therefore incomplete.

### Phase 3: features
- Final dataset: **2,073 variants (1,714 pathogenic, 359 benign).**
- 10 variants were dropped because their residue has no alignment column (6 SCN1A, 3 KCNQ2, 1 KCNQ3).
- Single-feature AUROC, pooled: entropy 0.786, |ΔΔG| 0.710, ΔΔG 0.698, BLOSUM62 0.683.
- jackhmmer settings: Reference Proteomes, 3 iterations, E-value 1e-10. Kept rows cover at least 50% of the protein; exact duplicates were removed. Settings were fixed before any results were seen.
- **Limitation:** the search pulled in distant channels. For KCNQ3, half of the aligned sequences share 36% identity or less with it.

### Phase 4: models
- Out-of-fold predictions are in `results/predictions_{0,A,B,C}.csv`.
- A repeat CNN run was byte-identical.
- Leakage check: flipping a test gene's labels didn't change its predictions.

### Phase 5: evaluation (main results)

Mean per-gene AUROC is the main metric, with pooled AUROC reported beside it. **Disclose:** this choice was made after seeing both point estimates, but before any intervals existed.

| Model | Mean per-gene AUROC [95% CI] | Pooled AUROC |
|---|---|---|
| 0 Baseline | 0.837 [0.807, 0.863] | 0.806 |
| A Stability | 0.844 [0.815, 0.870] | 0.842 |
| B Structure | 0.851 [0.826, 0.877] | 0.805 |
| C Combined | 0.852 [0.825, 0.876] | 0.806 |

| Paired difference | Mean per gene | Pooled |
|---|---|---|
| A − 0 | +0.007 [−0.003, 0.017] | **+0.037 [0.024, 0.051]** |
| B − 0 | +0.014 [−0.009, 0.037] | −0.001 [−0.023, 0.023] |
| C − B | +0.000 [−0.007, 0.007] | +0.001 [−0.006, 0.008] |
| B − A | +0.007 [−0.016, 0.030] | **−0.037 [−0.056, −0.017]** |

- **Main finding:** within genes, there is no clear difference between stability and structure, and neither clearly beats the conservation + BLOSUM62 baseline. That is not proof they are equal. Adding ΔΔG to the CNN changed nothing.
- **AUPRC:** the mean per gene is 0.93–0.94 for all four models (chance is 0.745), and no difference excludes zero.
- **Why pooled favors stability:** about 75% of pooled pairs compare variants from different genes, and each fold's probabilities are on a different scale. Model A does much better on cross-gene pairs (0.838 vs about 0.79). With one shared C, pooled A − 0 shrinks from 0.037 to about 0.013. Most of A's pooled gain is therefore fold scaling. This diagnostic was run after seeing the results; see `results/phase5_pooling_pairs.csv` and `phase5_fixed_c.csv`.
- **Limitations:**
  - The intervals cover these five genes and these trained models, not new genes or retraining.
  - There is no correction for multiple comparisons.
  - B − A also compares a CNN with logistic regression, so it isn't a pure test of structure against stability.
- Figure: `figures/phase5_model_comparison.png`.

### Phase 6: error analysis by channel region

**Regions:** six UniProt topology groups:
- S1–S3
- S4 voltage sensor
- Pore: S5, the pore helix, the stretch from the pore helix to S6 (which holds the selectivity filter), and S6
- Extracellular loops
- Short cytoplasmic linkers
- Large cytoplasmic parts

**Missed:** a pathogenic variant scoring at or below its gene's 80%-specificity cutoff, a rule fixed in advance. 90% specificity and a flat 0.5 were run as sensitivity checks.

**Results:**
- Overall missed: 0 30%, A 29%, B 25%, C 25%. B − A is −0.031 [−0.091, 0.059].
- **No region shows a B − A difference that holds across cutoffs.** A and B share many of their misses: 312 are missed by both, 177 only by A and 124 only by B.
- **S4 + pore vs elsewhere** (contrast chosen after seeing the results):
  - Every model misses fewer pathogenic variants in S4 + pore (B: 15% vs 35% elsewhere).
  - The models also raise more false alarms there (B: 46% vs 14% of benign variants flagged; A: 33% vs 17%).
  - **Interpretation:** the models partly learn "this location is usually pathogenic," since 94% of variants there are pathogenic. The baseline shows the same pattern, so it isn't specific to stability or structure.
  - **Caveat:** only 57 benign variants fall in S4 + pore, 4 of them in S4.
- ΔΔG medians are higher for pathogenic than benign variants in all six regions. The gap is largest in extracellular loops (1.26 vs 0.09 kcal/mol). This is descriptive and untested.
- The optional gain- vs loss-of-function analysis was **skipped**, because it needs functional labels from outside ClinVar. List it as future work.
- Figures: `figures/phase6_miss_rate_by_region.png`, `figures/phase6_ddg_by_region.png`.

---

## 5. Changes from the proposal (disclose in the report)
1. The ΔΔG tool changed from FoldX to ThermoMPNN, which scores every mutation in a protein in one GPU pass.
2. CNN seeds were raised from 3 to 10 before any real results existed, because two GPU runs with the same seed differed. Training was also made deterministic.
3. Variants with pLDDT < 70 were filtered out (see Phase 2).
4. Mean per-gene AUROC became the main metric after the point estimates were seen.
5. Both diagnostics, pooling and S4 + pore, were run after seeing results.

## 6. Limitations (for the report)
- **Labels:**
  - ClinVar labels are partly circular, because older predictors helped classify variants.
  - gnomAD variants aren't confirmed benign.
  - KCNQ2 and KCNQ3 have only about 31 benign variants each.
- **Tools:**
  - ThermoMPNN was trained mostly on small soluble domains, not membrane channels.
  - AlphaFold structures are predictions of a single chain, so KCNQ pores are incomplete.
- **Design:**
  - There are only 5 genes, and SCN1A, SCN2A and SCN8A are close relatives, so leave-one-gene-out still trains on similar proteins.
  - The pLDDT filter limits conclusions to well-folded regions.

## 7. Prior work to cite
- Brünger et al. (2023) *Brain* 146(3):923–934. Structural features across 30 ion channels; pathogenic variants are enriched at pore-lining and α-helix residues. This was an enrichment study, not a predictive comparison.
- Gerasimavicius, Liu & Marsh (2020) *Sci Rep* 10:15387. FoldX ΔΔG separates pathogenic from benign variants across many proteins. Verify the DOI.
- How this project differs: earlier work measured location or stability; this project compares the two on one epilepsy-channel dataset.

---

## 8. Next steps (Phase 7)
1. **Report:** Intro (why it matters) → Related work → Data → Methods → Results → Discussion → Limitations.
   - Draft text is in `notes.md`, with one section per phase.
   - Joseph still needs to write the "(My paragraph:)" sections for Phases 0–6.
2. **Slide deck for the final presentation:**
   - Suggested figures: pipeline diagram (still to make), class balance (`phase1_class_balance.png`), example images (`phase2_example_patches.png`), ΔΔG by label (`phase3_ddg_by_label.png`), model comparison (`phase5_model_comparison.png`), miss rates by region (`phase6_miss_rate_by_region.png`).
3. **Prepare for questions.** Likely ones, with short answers:
   - Why leave one gene out? To test on a gene the model never saw, like a new gene's variants of uncertain significance.
   - Why do pooled and per-gene AUROC disagree? Pooled pairs mostly compare across genes, and each fold's probabilities are on its own scale.
   - Which wins? Neither clearly. B − A is +0.007 [−0.016, 0.030].
   - Why the pLDDT filter? It removes the disorder shortcut (0.82 vs 0.55).
   - Why resample residues? Variants at one residue share their features, so they aren't independent.
   - Why fewer misses in S4 and the pore? Partly because the models call more of everything there pathogenic; the base rate there is 94% pathogenic.
4. **Clean up the README** with reproduction steps, which are already mostly there.
5. Commit daily.

## 9. Where things are
| Path | What |
|---|---|
| `CLAUDE.md` | instructions and status |
| `notes.md` | per-phase facts and draft interpretations (the report draft) |
| `docs/project_plan.md` | phase checklist |
| `src/` | pipeline, one module per step (run order in README) |
| `data/processed/` | `variants.csv`, `variants_filtered.csv`, `residues.csv`, `ddg.csv`, `entropy.csv`, `features.csv` |
| `results/` | predictions and all `phaseN_*.csv` tables |
| `figures/` | all figures |
