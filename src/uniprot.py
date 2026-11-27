"""UniProt canonical sequences, and the wild-type amino acid check.

Why this matters: ClinVar and gnomAD number amino acids along a transcript,
while AlphaFold structures use the UniProt canonical sequence. If the two
disagree, a variant's position points at the wrong residue in the structure.
We catch this by checking that the reported wild-type amino acid is the one
UniProt has at that position.
"""

import json

import requests
from Bio import SeqIO

from src.config import RAW_DIR, core_genes

UNIPROT_FASTA_URL = "https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
CACHE_DIR = RAW_DIR / "uniprot"


def fetch_sequence(uniprot_id: str) -> str:
    """Return the canonical sequence, downloading the FASTA once and caching it."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{uniprot_id}.fasta"
    if not path.exists():
        response = requests.get(UNIPROT_FASTA_URL.format(uniprot_id=uniprot_id), timeout=30)
        response.raise_for_status()
        path.write_text(response.text)
    return str(SeqIO.read(path, "fasta").seq)


def load_sequences() -> dict[str, str]:
    """Return {gene symbol: canonical sequence} for the core panel."""
    return {gene: fetch_sequence(uid) for gene, uid in core_genes().items()}


UNIPROT_JSON_URL = "https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
REGION_TYPES = {"Transmembrane", "Intramembrane", "Topological domain"}


def fetch_regions(uniprot_id: str) -> list[dict]:
    """Return membrane-topology regions as [{type, description, start, end}].

    Examples: Transmembrane "Helical; Name=S4 of repeat I", Intramembrane "Pore-forming",
    Topological domain "Cytoplasmic". The UniProt JSON entry is cached in data/raw/uniprot/.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{uniprot_id}.json"
    if not path.exists():
        response = requests.get(UNIPROT_JSON_URL.format(uniprot_id=uniprot_id), timeout=30)
        response.raise_for_status()
        path.write_text(response.text)
    entry = json.loads(path.read_text())
    return [{"type": f["type"], "description": f.get("description", ""),
             "start": f["location"]["start"]["value"], "end": f["location"]["end"]["value"]}
            for f in entry.get("features", []) if f["type"] in REGION_TYPES]


def wt_matches(gene: str, position: int, wt_aa: str, sequences: dict[str, str]) -> bool:
    """True if UniProt has wt_aa at this 1-based position of the gene's protein."""
    seq = sequences[gene]
    if not 1 <= position <= len(seq):
        return False  # position falls off the end of the canonical protein
    return seq[position - 1] == wt_aa
