# Destabilization vs. Structural Context in Epilepsy Ion Channel Variants

**Question:** Among epilepsy-associated ion channel missense variants, does predicted protein destabilization explain pathogenicity as well as 3D structural location does?

We train classifiers (logistic regression and a 2D CNN) to predict whether variants are pathogenic, and compare models built on stability (ΔΔG) against models built on the 3D structural neighborhood, evaluated with leave-one-gene-out cross-validation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install PyTorch separately for your machine (see https://pytorch.org/get-started/locally/):
- **PC (NVIDIA RTX 2060):** choose the CUDA build
- **MacBook:** default build (uses Apple Silicon GPU via MPS if available)

ThermoMPNN (stability predictions) is installed separately on the PC — see its GitHub repository.

## Project structure
See `CLAUDE.md` for full context and `docs/project_plan.md` for the phase-by-phase plan.

## Reproducing results
Put ClinVar's `variant_summary.txt.gz` in `data/raw/`. Get ThermoMPNN once, pinned to the version used:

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

(Later phases to be added.)

## Data sources
ClinVar, gnomAD, AlphaFold Protein Structure Database, UniProt.
