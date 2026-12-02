import json
import re
import time

import pandas as pd
import requests
from Bio.SeqUtils import seq1

from src.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, core_genes, core_transcripts, load_config

GNOMAD_API = "https://gnomad.broadinstitute.org/api"  ### <- this group exists to set where gnomAD data comes from and is cached
CACHE_DIR = RAW_DIR / "gnomad"

QUERY = """
query ($gene: String!) {
  gene(gene_symbol: $gene, reference_genome: GRCh38) {
    mane_select_transcript { ensembl_id refseq_id }
    variants(dataset: gnomad_r4) {
      variant_id consequence hgvsp transcript_id
      exome { ac filters }
      genome { ac filters }
    }
  }
}
"""

HGVSP_PATTERN = re.compile(r"^p\.(?P<wt>[A-Z][a-z]{2})(?P<position>\d+)(?P<mut>[A-Z][a-z]{2})$")  ### <- this group exists to match only missense protein changes


def fetch_gene(gene: str) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{gene}.json"
    if not path.exists():
        response = requests.post(GNOMAD_API, json={"query": QUERY, "variables": {"gene": gene}},
                                 timeout=120)
        response.raise_for_status()  ### <- this function exists to download and cache one gene's gnomAD variants
        payload = response.json()
        if "errors" in payload:
            raise RuntimeError(f"gnomAD API error for {gene}: {payload['errors']}")
        path.write_text(json.dumps(payload))
        time.sleep(5)
    return json.loads(path.read_text())["data"]["gene"]


def variants_table(gene: str, gene_data: dict) -> pd.DataFrame:
    mane_transcript = gene_data["mane_select_transcript"]["ensembl_id"]
    rows = []
    for v in gene_data["variants"]:
        exome, genome = v["exome"] or {}, v["genome"] or {}
        rows.append({
            "gene": gene,
            "variant_id": v["variant_id"],
            "consequence": v["consequence"],  ### <- this function exists to flatten the response, with MANE, allele count and QC columns
            "hgvsp": v["hgvsp"],
            "on_mane_transcript": v["transcript_id"] == mane_transcript,
            "allele_count": exome.get("ac", 0) + genome.get("ac", 0),
            "passes_qc": (bool(exome) and not exome.get("filters"))
                         or (bool(genome) and not genome.get("filters")),
        })
    return pd.DataFrame(rows)


def check_same_transcript(gene: str, gene_data: dict):
    refseq = (gene_data["mane_select_transcript"] or {}).get("refseq_id", "")
    if refseq.split(".")[0] != core_transcripts()[gene]:  ### <- this function exists to make sure gnomAD and ClinVar number positions the same way
        raise ValueError(f"{gene}: gnomAD MANE transcript {refseq} differs from ClinVar's "
                         f"{core_transcripts()[gene]}; positions would not line up.")


def build_gnomad() -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    tables = []
    for gene in core_genes():
        gene_data = fetch_gene(gene)
        check_same_transcript(gene, gene_data)
        tables.append(variants_table(gene, gene_data))
    df = pd.concat(tables, ignore_index=True)

    counts = [("all gnomAD variants in panel genes", len(df))]
    df = df[df["consequence"] == "missense_variant"]
    counts.append(("missense", len(df)))

    df = df[df["on_mane_transcript"]]
    counts.append(("protein change reported on the MANE transcript", len(df)))

    df = df[df["passes_qc"]]
    counts.append(("passed gnomAD QC filters", len(df)))

    min_ac = load_config()["filters"]["gnomad_min_allele_count"]  ### <- this function exists to filter to reliable missense variants, labeled likely benign
    df = df[df["allele_count"] >= min_ac]
    counts.append((f"allele count >= {min_ac}", len(df)))

    parsed = df["hgvsp"].str.extract(HGVSP_PATTERN)
    df = pd.concat([df, parsed], axis=1).dropna(subset=["position"])
    df["wt_aa"] = df["wt"].map(seq1)
    df["mut_aa"] = df["mut"].map(seq1)
    df["position"] = df["position"].astype(int)
    counts.append(("parsed protein change", len(df)))

    df["uniprot_id"] = df["gene"].map(core_genes())
    df["label"] = 0
    df["source"] = "gnomad"
    columns = ["gene", "uniprot_id", "position", "wt_aa", "mut_aa", "label", "source",
               "allele_count", "variant_id"]
    return df[columns].reset_index(drop=True), counts


def main():
    df, counts = build_gnomad()
    for step, n in counts:
        print(f"{n:>7,}  {step}")
    print("\nVariants per gene:")
    print(df["gene"].value_counts().to_string())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)  ### <- this function exists to run the gnomAD step and save its tables
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "gnomad_missense.csv", index=False)
    pd.DataFrame(counts, columns=["step", "rows_remaining"]).to_csv(
        RESULTS_DIR / "phase1_gnomad_counts.csv", index=False)


if __name__ == "__main__":
    main()
