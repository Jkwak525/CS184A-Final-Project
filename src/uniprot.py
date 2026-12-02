import json

import requests
from Bio import SeqIO

from src.config import RAW_DIR, core_genes

UNIPROT_FASTA_URL = "https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"  ### <- this group exists to set where sequences come from and are cached
CACHE_DIR = RAW_DIR / "uniprot"


def fetch_sequence(uniprot_id: str) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{uniprot_id}.fasta"
    if not path.exists():
        response = requests.get(UNIPROT_FASTA_URL.format(uniprot_id=uniprot_id), timeout=30)  ### <- this function exists to download and cache one protein's canonical sequence
        response.raise_for_status()
        path.write_text(response.text)
    return str(SeqIO.read(path, "fasta").seq)


def load_sequences() -> dict[str, str]:
    return {gene: fetch_sequence(uid) for gene, uid in core_genes().items()}  ### <- this function exists to collect the sequences of all panel genes


UNIPROT_JSON_URL = "https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
REGION_TYPES = {"Transmembrane", "Intramembrane", "Topological domain"}  ### <- this group exists to set which UniProt annotations to keep


def fetch_regions(uniprot_id: str) -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{uniprot_id}.json"
    if not path.exists():
        response = requests.get(UNIPROT_JSON_URL.format(uniprot_id=uniprot_id), timeout=30)
        response.raise_for_status()  ### <- this function exists to get membrane and pore region annotations from UniProt
        path.write_text(response.text)
    entry = json.loads(path.read_text())
    return [{"type": f["type"], "description": f.get("description", ""),
             "start": f["location"]["start"]["value"], "end": f["location"]["end"]["value"]}
            for f in entry.get("features", []) if f["type"] in REGION_TYPES]


def wt_matches(gene: str, position: int, wt_aa: str, sequences: dict[str, str]) -> bool:
    seq = sequences[gene]
    if not 1 <= position <= len(seq):  ### <- this function exists to catch isoform mismatches by checking the wild-type amino acid
        return False
    return seq[position - 1] == wt_aa
