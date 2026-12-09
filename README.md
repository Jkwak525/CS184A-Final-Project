# Destabilization vs. Structural Context in Epilepsy Ion Channel Variants

CS184A final project. Does a missense variant's predicted effect on protein stability (ΔΔG) explain pathogenicity as well as its 3D structural location does?

I trained four models on 2,073 variants in five epilepsy ion channel genes (SCN1A, SCN2A, SCN8A, KCNQ2, KCNQ3) and evaluated them with leave-one-gene-out cross-validation. Within genes, neither stability nor structure clearly beat the other or a conservation baseline (mean per-gene AUROC 0.837 to 0.852). Full details are in the final report.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install PyTorch separately for your machine (https://pytorch.org/get-started/locally/).

## Reproducing the results

Processed data, predictions and figures are already committed, so the evaluation steps run without downloading anything. To rebuild from scratch, put ClinVar's `variant_summary.txt.gz` in `data/raw/` and get ThermoMPNN at the version used:

```bash
git clone https://github.com/Kuhlman-Lab/ThermoMPNN.git data/raw/ThermoMPNN
git -C data/raw/ThermoMPNN checkout 370f76ec62bd929f7425e311d8df04a0d094990f
```

Then run in order:

```bash
python -m src.data_clinvar
python -m src.data_gnomad
python -m src.build_variants
python -m src.structures
python -m src.patches
python -m src.stability
python -m src.conservation
python -m src.build_features
python -m src.models_lr
python -m src.models_cnn
python -m src.evaluate
python -m src.check_pooling
python -m src.analysis
python -m src.check_regions
```

## Data sources

- ClinVar (2026-11-23 release): pathogenic and benign labels
- gnomAD v4: population variants used as benign
- UniProt: reference sequences and channel region annotations
- AlphaFold DB v6: predicted structures
- EBI HMMER (jackhmmer): alignments for conservation

## Layout

- `src/`: pipeline code, one module per step
- `config/genes.yaml`: gene panel and settings
- `data/processed/`: variant and feature tables
- `results/`: predictions and result tables
- `figures/`: report figures
