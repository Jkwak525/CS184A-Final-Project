import re

import pandas as pd
from Bio.SeqUtils import seq1

from src.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, core_genes, core_transcripts

CLINVAR_PATH = RAW_DIR / "variant_summary.txt.gz"  ### <- this group exists to choose the input file and needed columns

COLUMNS = ["Type", "Name", "ClinicalSignificance", "ReviewStatus", "Assembly", "VariationID"]

NAME_PATTERN = re.compile(
    r"^(?P<transcript>NM_\d+)\.\d+\((?P<gene>[A-Z0-9]+)\):c\.\S+ "
    r"\(p\.(?P<wt>[A-Z][a-z]{2})(?P<position>\d+)(?P<mut>[A-Z][a-z]{2})\)$"  ### <- this group exists to match only missense names such as NM_001165963.4(SCN1A):c.5374G>A (p.Ala1792Thr)
)

REVIEW_STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,  ### <- this group exists to convert review status to stars (anything else is 0)
    "criteria provided, single submitter": 1,
    "criteria provided, conflicting classifications": 1,
}

PATHOGENIC = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}  ### <- this group exists to define the only classifications that get a label
BENIGN = {"Benign", "Likely benign", "Benign/Likely benign"}


def read_panel_rows(path=CLINVAR_PATH) -> pd.DataFrame:
    gene_regex = r"\((?:" + "|".join(core_genes()) + r")\)"
    kept = []
    for chunk in pd.read_csv(path, sep="\t", usecols=COLUMNS, dtype=str, chunksize=500_000):  ### <- this function exists to read the huge ClinVar file in chunks, keeping only panel genes
        kept.append(chunk[chunk["Name"].str.contains(gene_regex, na=False)])
    return pd.concat(kept, ignore_index=True)


def parse_names(df: pd.DataFrame) -> pd.DataFrame:
    parsed = df["Name"].str.extract(NAME_PATTERN)
    df = pd.concat([df, parsed], axis=1).dropna(subset=["position"])
    df = df[(df["wt"] != "Ter") & (df["mut"] != "Ter")].copy()
    df["wt_aa"] = df["wt"].map(seq1)  ### <- this function exists to extract the amino acid change and drop non-missense rows
    df["mut_aa"] = df["mut"].map(seq1)
    df["position"] = df["position"].astype(int)
    return df.drop(columns=["wt", "mut"])


def label_from_significance(significance: str):
    if significance in PATHOGENIC:
        return 1
    if significance in BENIGN:  ### <- this function exists to turn ClinVar's classification into 1, 0 or dropped
        return 0
    return None


def filter_clinvar() -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    counts = []
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = read_panel_rows()
    counts.append(("rows mentioning a panel gene", len(df)))

    df = df[df["Assembly"] == "GRCh38"]
    counts.append(("GRCh38 only", len(df)))

    df = df[df["Type"] == "single nucleotide variant"]
    counts.append(("single nucleotide variants", len(df)))

    df = parse_names(df)
    counts.append(("missense (parsed p.Xxx123Yyy, no Ter / =)", len(df)))

    expected = df["gene"].map(core_transcripts())
    df = df[df["transcript"] == expected]
    counts.append(("on the gene's main RefSeq transcript", len(df)))

    df[["gene", "position", "wt_aa", "mut_aa", "ClinicalSignificance"]].to_csv(  ### <- this function exists to apply each filter and count the rows that survive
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

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)  ### <- this function exists to run the ClinVar step and save its tables
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "clinvar_missense.csv", index=False)
    pd.DataFrame(counts, columns=["step", "rows_remaining"]).to_csv(
        RESULTS_DIR / "phase1_clinvar_counts.csv", index=False)


if __name__ == "__main__":
    main()
