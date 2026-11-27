"""AlphaFold structures: download, extract Cα coordinates + pLDDT, filter variants.

Each residue is represented by its Cα atom (the backbone carbon at the residue's
center). AlphaFold stores its per-residue confidence (pLDDT, 0-100) in the PDB
file's B-factor column.

Run:  python -m src.structures
Output: data/raw/alphafold/AF-<ID>-F1-model_v*.pdb   (downloaded structures)
        data/processed/residues.csv                   (gene, position, aa, x, y, z, plddt)
        data/processed/variants_filtered.csv          (variants at pLDDT >= 70, with plddt column)
        results/phase2_plddt_filter.csv               (what the pLDDT filter removed, per gene/label)
"""

import numpy as np
import pandas as pd
import requests
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

from src.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, core_genes, load_config
from src.uniprot import load_sequences

ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
CACHE_DIR = RAW_DIR / "alphafold"


def download_structure(uniprot_id: str):
    """Download the canonical AlphaFold model once; return its local path.

    AlphaFold DB also has models for alternative isoforms (e.g. AF-O43526-2-F1).
    Their numbering differs, so we pick the canonical entry, AF-<ID>-F1, by name.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = sorted(CACHE_DIR.glob(f"AF-{uniprot_id}-F1-model_v*.pdb"))
    if cached:
        return cached[-1]
    entries = requests.get(ALPHAFOLD_API.format(uniprot_id=uniprot_id), timeout=30).json()
    canonical = next(e for e in entries if e["entryId"] == f"AF-{uniprot_id}-F1")
    path = CACHE_DIR / canonical["pdbUrl"].rsplit("/", 1)[-1]
    response = requests.get(canonical["pdbUrl"], timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def read_residues(pdb_path, gene: str) -> pd.DataFrame:
    """One row per residue: sequence position, amino acid, Cα x/y/z, pLDDT."""
    structure = PDBParser(QUIET=True).get_structure(gene, pdb_path)
    rows = []
    for residue in structure[0]["A"]:  # AlphaFold models have one model, one chain "A"
        ca = residue["CA"]
        x, y, z = ca.coord
        rows.append({"gene": gene, "position": residue.id[1], "aa": seq1(residue.get_resname()),
                     "x": x, "y": y, "z": z, "plddt": ca.bfactor})
    return pd.DataFrame(rows)


def check_matches_uniprot(residues: pd.DataFrame, uniprot_seq: str, gene: str):
    """The structure must have exactly the UniProt canonical sequence, numbered from 1."""
    structure_seq = "".join(residues["aa"])
    if structure_seq != uniprot_seq or residues["position"].tolist() != list(range(1, len(uniprot_seq) + 1)):
        raise ValueError(f"{gene}: AlphaFold sequence/numbering differs from UniProt canonical.")


def load_all_residues() -> pd.DataFrame:
    sequences = load_sequences()
    tables = []
    for gene, uniprot_id in core_genes().items():
        residues = read_residues(download_structure(uniprot_id), gene)
        check_matches_uniprot(residues, sequences[gene], gene)
        tables.append(residues)
    return pd.concat(tables, ignore_index=True)


def filter_by_plddt(variants: pd.DataFrame, residues: pd.DataFrame, min_plddt: float):
    """Attach each variant's pLDDT; keep only confidently predicted residues.

    Low-pLDDT regions (often flexible intracellular loops) have no reliable 3D
    position, so a structural image of them would be mostly noise.
    """
    variants = variants.merge(residues[["gene", "position", "plddt"]], on=["gene", "position"], how="left")
    assert variants["plddt"].notna().all(), "every variant position should exist in the structure"
    kept = variants[variants["plddt"] >= min_plddt].reset_index(drop=True)

    label_name = {0: "benign", 1: "pathogenic"}
    before = variants.groupby(["gene", "label"]).size().rename("before")
    after = kept.groupby(["gene", "label"]).size().rename("after")
    summary = pd.concat([before, after], axis=1).fillna(0).astype(int).reset_index()
    summary["label"] = summary["label"].map(label_name)
    summary["pct_kept"] = (100 * summary["after"] / summary["before"]).round(1)
    return kept, summary


def main():
    residues = load_all_residues()
    residues.to_csv(PROCESSED_DIR / "residues.csv", index=False)
    print("Residues per gene (all match UniProt):", residues["gene"].value_counts().to_dict())
    print("Share of residues with pLDDT >= 70:",
          residues.assign(ok=residues["plddt"] >= 70).groupby("gene")["ok"].mean().round(2).to_dict())

    variants = pd.read_csv(PROCESSED_DIR / "variants.csv")
    min_plddt = load_config()["filters"]["min_plddt"]
    kept, summary = filter_by_plddt(variants, residues, min_plddt)
    print(f"\npLDDT >= {min_plddt} filter:")
    print(summary.to_string(index=False))
    totals = summary.groupby("label")[["before", "after"]].sum()
    print("\nTotals:\n" + totals.assign(pct_kept=(100 * totals["after"] / totals["before"]).round(1)).to_string())

    kept.to_csv(PROCESSED_DIR / "variants_filtered.csv", index=False)
    summary.to_csv(RESULTS_DIR / "phase2_plddt_filter.csv", index=False)


if __name__ == "__main__":
    main()
