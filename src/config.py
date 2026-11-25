"""Shared paths and settings, so every module reads config/genes.yaml the same way."""

from pathlib import Path

import yaml

# Project root = the folder that contains src/ (works on both PC and Mac).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


def load_config() -> dict:
    with open(PROJECT_ROOT / "config" / "genes.yaml") as f:
        return yaml.safe_load(f)


def core_genes() -> dict[str, str]:
    """Return {gene symbol: UniProt ID} for the core gene panel."""
    return {g["gene"]: g["uniprot_id"] for g in load_config()["core"]}


def core_transcripts() -> dict[str, str]:
    """Return {gene symbol: RefSeq transcript (no version)} for the core panel."""
    return {g["gene"]: g["refseq_transcript"] for g in load_config()["core"]}
