from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"  ### <- this group exists to keep every file path relative to the project root
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


def load_config() -> dict:
    with open(PROJECT_ROOT / "config" / "genes.yaml") as f:  ### <- this function exists to read the gene panel and settings from genes.yaml
        return yaml.safe_load(f)


def core_genes() -> dict[str, str]:
    return {g["gene"]: g["uniprot_id"] for g in load_config()["core"]}  ### <- this function exists to look up each gene's UniProt ID


def core_transcripts() -> dict[str, str]:
    return {g["gene"]: g["refseq_transcript"] for g in load_config()["core"]}  ### <- this function exists to look up each gene's RefSeq transcript
