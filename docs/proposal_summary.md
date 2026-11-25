# Proposal Summary

## 1. Summary
This project will compare protein destabilization and 3D structural location as explanations for disease-causing mutations in epilepsy-associated ion channel genes (e.g., SCN1A, SCN2A, KCNQ2). We will train logistic regression models on predicted stability changes (ΔΔG) and a 2D convolutional neural network on AlphaFold-derived residue contact maps to classify missense variants as pathogenic or benign, using labeled variants from ClinVar and population variants from gnomAD. Models will be evaluated with leave-one-gene-out cross-validation using AUROC and AUPRC against a conservation-only baseline, followed by error analysis of pathogenic variants that each model misses.

## 2. Problem definition
Genetic testing for early-onset epilepsy often returns missense variants of uncertain significance, and in ion channel genes such as SCN1A and SCN2A, *how* a variant disrupts the protein can determine whether common sodium channel–blocking drugs help or worsen seizures. Input: a missense variant described by predicted ΔΔG, a 32×32 contact-map image of its 3D neighborhood, and evolutionary conservation. Output: probability the variant is pathogenic.

## 3. Methods
See CLAUDE.md "Design (locked)". Note: proposal named FoldX for ΔΔG; switched to ThermoMPNN for speed.

## 4. Data
Supervised learning. Primary label source: ClinVar. Also gnomAD, AlphaFold DB, UniProt.

## 5. Evaluation
Leave-one-gene-out CV; AUROC and AUPRC with bootstrap 95% CIs; paired bootstrap model comparisons; error analysis.

## 6. Software
Python, pandas, NumPy, Biopython, ThermoMPNN (replaces FoldX), HMMER/jackhmmer (EBI web), scikit-learn, PyTorch, matplotlib/seaborn, GitHub.

## 7. Milestones (original proposal)
- Week 8: data + features
- Week 9: models + experiments, progress report
- Week 10: analysis + final report

## References
- Brünger, T., et al. (2023). Conserved patterns across ion channels correlate with variant pathogenicity and clinical phenotypes. *Brain, 146*(3), 923–934. https://doi.org/10.1093/brain/awac305
- Gerasimavicius, L., Liu, X., & Marsh, J. A. (2020). Identification of pathogenic missense mutations using protein stability predictors. *Scientific Reports, 10*, 15387. (verify DOI)
