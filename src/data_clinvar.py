"""Filter ClinVar's variant_summary down to labeled missense variants in our genes.

Run:  python -m src.data_clinvar
Input:  data/raw/variant_summary.txt.gz
Output: data/processed/clinvar_missense.csv     (labeled variants, one row per ClinVar record)
        data/processed/clinvar_all_missense.csv (all missense, any classification)
        results/phase1_clinvar_counts.csv        (rows left after each filter step)
"""

import re

import pandas as pd
from Bio.SeqUtils import seq1

from src.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, core_genes, core_transcripts

CLINVAR_PATH = RAW_DIR / "variant_summary.txt.gz"

# Only these columns are needed; reading fewer columns keeps memory low.
COLUMNS = ["Type", "Name", "ClinicalSignificance", "ReviewStatus", "Assembly", "VariationID"]

# Name looks like: NM_001165963.4(SCN1A):c.5374G>A (p.Ala1792Thr)
# We capture transcript, gene, and the protein change. The trailing ")$" means
# frameshifts, deletions, "p.Thr1381=" (synonymous) etc. simply don't match.
NAME_PATTERN = re.compile(
    r"^(?P<transcript>NM_\d+)\.\d+\((?P<gene>[A-Z0-9]+)\):c\.\S+ "
    r"\(p\.(?P<wt>[A-Z][a-z]{2})(?P<position>\d+)(?P<mut>[A-Z][a-z]{2})\)$"
)

# ClinVar's review status -> "gold stars" (ClinVar's own documented mapping).
REVIEW_STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, single submitter": 1,
    "criteria provided, conflicting classifications": 1,
}  # anything else (no assertion / no criteria) = 0 stars

# Only clear-cut classifications get a label; everything else is dropped.
PATHOGENIC = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BENIGN = {"Benign", "Likely benign", "Benign/Likely benign"}


def read_panel_rows(path=CLINVAR_PATH) -> pd.DataFrame:
    """Read the big file in chunks, keeping only rows whose Name mentions a panel gene."""
    gene_regex = r"\((?:" + "|".join(core_genes()) + r")\)"
    kept = []
    for chunk in pd.read_csv(path, sep="\t", usecols=COLUMNS, dtype=str, chunksize=500_000):
        kept.append(chunk[chunk["Name"].str.contains(gene_regex, na=False)])
    return pd.concat(kept, ignore_index=True)


def parse_names(df: pd.DataFrame) -> pd.DataFrame:
    """Add transcript, gene, wt_aa, position, mut_aa columns; drop rows that aren't missense."""
    parsed = df["Name"].str.extract(NAME_PATTERN)
    df = pd.concat([df, parsed], axis=1).dropna(subset=["position"])
    # Ter = stop codon (nonsense / stop-loss), not missense.
    df = df[(df["wt"] != "Ter") & (df["mut"] != "Ter")].copy()
    df["wt_aa"] = df["wt"].map(seq1)    # "Ala" -> "A"
    df["mut_aa"] = df["mut"].map(seq1)
    df["position"] = df["position"].astype(int)
    return df.drop(columns=["wt", "mut"])


def label_from_significance(significance: str):
    if significance in PATHOGENIC:
        return 1
    if significance in BENIGN:
        return 0
    return None  # uncertain, conflicting, not provided, ... -> dropped


def filter_clinvar() -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Apply each filter in turn and record how many rows survive each step."""
    counts = []
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = read_panel_rows()
    counts.append(("rows mentioning a panel gene", len(df)))

    # ClinVar lists each variant once per genome build; keep one build.
    df = df[df["Assembly"] == "GRCh38"]
    counts.append(("GRCh38 only", len(df)))

    # Single-base changes only, to match gnomAD (which we query for SNVs).
    df = df[df["Type"] == "single nucleotide variant"]
    counts.append(("single nucleotide variants", len(df)))

    df = parse_names(df)
    counts.append(("missense (parsed p.Xxx123Yyy, no Ter / =)", len(df)))

    # Keep only the gene's main transcript so positions are comparable.
    expected = df["gene"].map(core_transcripts())
    df = df[df["transcript"] == expected]
    counts.append(("on the gene's main RefSeq transcript", len(df)))

    # Save every missense variant ClinVar knows about, whatever its classification.
    # gnomAD variants that ClinVar calls anything but benign get removed later.
    df[["gene", "position", "wt_aa", "mut_aa", "ClinicalSignificance"]].to_csv(
        PROCESSED_DIR / "clinvar_all_missense.csv", index=False)

    df["review_stars"] = df["ReviewStatus"].map(REVIEW_STARS).fillna(0).astype(int)
    df = df[df["review_stars"] >= 1]
    counts.append(("review status >= 1 star", len(df)))

    df["label"] = df["ClinicalSignificance"].map(label_from_significance)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    counts.append(("clear P/LP or B/LB classification", len(df)))

    df["uniprot_id"] = df["gene"].map(core_genes())
    df["source"] = "clinvar"
    df = df.rename(columns={"VariationID": "variation_id"})
    columns = ["gene", "uniprot_id", "position", "wt_aa", "mut_aa", "label", "source",
               "transcript", "review_stars", "variation_id"]
    return df[columns].reset_index(drop=True), counts


def main():
    df, counts = filter_clinvar()
    for step, n in counts:
        print(f"{n:>7,}  {step}")
    print("\nLabels per gene (0 = benign, 1 = pathogenic):")
    print(df.groupby(["gene", "label"]).size().unstack(fill_value=0).to_string())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "clinvar_missense.csv", index=False)
    pd.DataFrame(counts, columns=["step", "rows_remaining"]).to_csv(
        RESULTS_DIR / "phase1_clinvar_counts.csv", index=False)


if __name__ == "__main__":
    main()
