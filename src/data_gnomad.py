"""Download missense variants per gene from gnomAD v4 and label them benign (0).

Why gnomAD: severe epilepsy genes have very few benign variants in ClinVar.
Variants seen (more than once) in ~800k gnomAD individuals are unlikely to cause
severe early-onset epilepsy, so we treat them as "likely benign". This is an
assumption, not a confirmed label -> it goes in the report's limitations.

Run:  python -m src.data_gnomad
Output: data/raw/gnomad/<GENE>.json         (raw API responses, cached)
        data/processed/gnomad_missense.csv   (one row per gnomAD variant)
        results/phase1_gnomad_counts.csv     (rows left after each filter step)
"""

import json
import re
import time

import pandas as pd
import requests
from Bio.SeqUtils import seq1

from src.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, core_genes, core_transcripts, load_config

GNOMAD_API = "https://gnomad.broadinstitute.org/api"
CACHE_DIR = RAW_DIR / "gnomad"

# GraphQL query: the gene's MANE transcript plus every variant gnomAD v4 has in it.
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

HGVSP_PATTERN = re.compile(r"^p\.(?P<wt>[A-Z][a-z]{2})(?P<position>\d+)(?P<mut>[A-Z][a-z]{2})$")


def fetch_gene(gene: str) -> dict:
    """Return the API response for one gene, using the cached copy if we have one."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{gene}.json"
    if not path.exists():
        response = requests.post(GNOMAD_API, json={"query": QUERY, "variables": {"gene": gene}},
                                 timeout=120)
        response.raise_for_status()
        payload = response.json()
        if "errors" in payload:
            raise RuntimeError(f"gnomAD API error for {gene}: {payload['errors']}")
        path.write_text(json.dumps(payload))
        time.sleep(5)  # be polite: the public API is rate limited
    return json.loads(path.read_text())["data"]["gene"]


def variants_table(gene: str, gene_data: dict) -> pd.DataFrame:
    """Flatten one gene's variants into a table with allele count and QC pass flag."""
    mane_transcript = gene_data["mane_select_transcript"]["ensembl_id"]
    rows = []
    for v in gene_data["variants"]:
        exome, genome = v["exome"] or {}, v["genome"] or {}
        rows.append({
            "gene": gene,
            "variant_id": v["variant_id"],
            "consequence": v["consequence"],
            "hgvsp": v["hgvsp"],
            # gnomAD sometimes reports the protein change on an alternative
            # transcript; those positions don't line up with UniProt.
            "on_mane_transcript": v["transcript_id"] == mane_transcript,
            # Total allele count across both gnomAD datasets.
            "allele_count": exome.get("ac", 0) + genome.get("ac", 0),
            # QC: an empty filters list means the variant PASSed in that dataset.
            "passes_qc": (bool(exome) and not exome.get("filters"))
                         or (bool(genome) and not genome.get("filters")),
        })
    return pd.DataFrame(rows)


def check_same_transcript(gene: str, gene_data: dict):
    """gnomAD numbers positions on the MANE transcript; make sure ClinVar uses the same one."""
    refseq = (gene_data["mane_select_transcript"] or {}).get("refseq_id", "")
    if refseq.split(".")[0] != core_transcripts()[gene]:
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

    # Singletons (seen once) are more likely to be errors or private damaging variants.
    min_ac = load_config()["filters"]["gnomad_min_allele_count"]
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

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "gnomad_missense.csv", index=False)
    pd.DataFrame(counts, columns=["step", "rows_remaining"]).to_csv(
        RESULTS_DIR / "phase1_gnomad_counts.csv", index=False)


if __name__ == "__main__":
    main()
