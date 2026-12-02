# Project Plan — 2 Weeks

Each phase ends with a checkpoint. Don't move on until it passes.
If behind schedule on Day 5: cut genes, not writing time.

## Phase 0: Setup (Day 1, ~2 hrs)
- [x] Create GitHub repo from this starter kit; push initial commit — github.com/Jkwak525/CS184A-Final-Project
- [x] Create Python environment from `requirements.txt` (install PyTorch per README instructions for your machine) — PC done (torch 2.14.1+cu126, CUDA OK); MacBook pending
- [x] Verify UniProt IDs in `config/genes.yaml` against uniprot.org
- **Checkpoint:** environment installs on both machines; `python -c "import torch, Bio, sklearn"` works

## Phase 1: Labeled variants (Days 1–3) — hardest phase
- [x] Download ClinVar `variant_summary.txt.gz` to `data/raw/` — 2026-11-23 release
- [x] Filter: GRCh38, panel genes, missense only, review ≥1 star, label mapping — `src/data_clinvar.py`
- [x] Download gnomAD missense per gene (GraphQL API instead of browser export, for reproducibility); label 0; remove ClinVar overlap — `src/data_gnomad.py`
- [x] **Verify wild-type aa matches UniProt canonical sequence at each position; drop + count mismatches** — `src/build_variants.py`
- [x] Deduplicate on (gene, position, wt, mut); drop conflicting labels
- **Checkpoint:** `data/processed/variants.csv` (gene, uniprot_id, position, wt_aa, mut_aa, label, source) + bar chart of pathogenic vs benign per gene

## Phase 2: Structures + structural images (Days 3–4)
- [x] Download AlphaFold structures for each UniProt ID — canonical AF-<ID>-F1 v6 models; sequences verified identical to UniProt
- [x] Extract Cα coordinates and pLDDT (B-factor column) — `src/structures.py` → `residues.csv`
- [x] Drop variants at residues with pLDDT < 70 — `variants_filtered.csv` (1,720 P / 363 B)
- [x] Build 2-channel 32×32 image per mutated position; save `.npy` — `src/patches.py`, 1,363 images
- [x] Plot a few images (pore residue vs loop residue) — `figures/phase2_example_patches.png`
- **Checkpoint:** one image per position; I can explain what each pixel means

## Phase 3: Stability + conservation features (Days 4–5)
- [x] Run ThermoMPNN on each structure (PC GPU); CHECK SIGN CONVENTION
- [x] jackhmmer MSAs via EBI HMMER web server → Shannon entropy per position
- [x] BLOSUM62 score per substitution (Biopython)
- [x] Merge into `data/processed/features.csv`
- [x] Plot ΔΔG by label; single-feature AUROC for ΔΔG and entropy
- **Checkpoint:** no missing values; single-feature AUROCs > 0.5

## Phase 4: Models (Days 6–9)
- [x] Shared leave-one-gene-out split function
- [x] Models 0 and A (sklearn logistic regression, C tuned with GroupKFold on training genes)
- [x] Models B and C (PyTorch CNN, early stopping on held-out training gene, 10 seeds)
- [x] Save out-of-fold predictions to `results/predictions_<model>.csv`
- **Checkpoint:** 4 prediction files, every variant appears exactly once in each

## Phase 5: Evaluation (Days 8–9)
- [x] AUROC + AUPRC pooled and per gene (report AUPRC positive-rate baseline)
- [x] Bootstrap 95% CIs (1,000 resamples)
- [x] Paired bootstrap differences: A−0, B−0, C−B, B−A
- **Checkpoint:** results table + 3–4 sentence interpretation in `notes.md`

## Phase 6: Analysis (Days 10–11)
- [x] Download UniProt region annotations
- [x] Error analysis: where do each model's missed pathogenic variants fall?
- [x] (Optional) GoF vs LoF ΔΔG comparison: skipped (decided 2026-12-01)
- **Checkpoint:** 2–3 figures supporting a clear claim

## Phase 7: Writing (Days 12–14)
- [ ] Report: Intro (why) → Related work → Data → Methods → Results → Discussion → Limitations
- [ ] Figures: pipeline, class balance, ΔΔG by label, model comparison w/ CIs, error analysis by region
- [ ] Clean README with reproduction steps

## Rules
- Commit daily (switching between PC and MacBook)
- Never touch the test gene during tuning
- Explain the concept before coding each step
