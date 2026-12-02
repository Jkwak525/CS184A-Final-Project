import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from src.data_clinvar import BENIGN
from src.uniprot import load_sequences, wt_matches

KEY = ["gene", "position", "wt_aa", "mut_aa"]
OUTPUT_COLUMNS = ["gene", "uniprot_id", "position", "wt_aa", "mut_aa", "label", "source"]  ### <- this group exists to define what identifies a variant and which columns are saved


def drop_wt_mismatches(df: pd.DataFrame, sequences: dict) -> tuple[pd.DataFrame, int]:
    ok = [wt_matches(g, p, w, sequences) for g, p, w in zip(df["gene"], df["position"], df["wt_aa"])]
    ok = pd.Series(ok, index=df.index)  ### <- this function exists to drop and count variants that disagree with UniProt
    return df[ok], int((~ok).sum())


def drop_gnomad_not_benign_in_clinvar(gnomad: pd.DataFrame, clinvar_all: pd.DataFrame):
    not_benign = clinvar_all[~clinvar_all["ClinicalSignificance"].isin(BENIGN)][KEY].drop_duplicates()
    merged = gnomad.merge(not_benign, on=KEY, how="left", indicator=True)  ### <- this function exists to remove gnomAD variants ClinVar does not call benign
    keep = merged["_merge"] == "left_only"
    return gnomad[keep.values], int((~keep).sum())


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    grouped = df.groupby(KEY).agg(
        uniprot_id=("uniprot_id", "first"),
        n_labels=("label", "nunique"),
        label=("label", "first"),
        source=("source", lambda s: "+".join(sorted(set(s)))),  ### <- this function exists to keep one row per variant and drop conflicting labels
    ).reset_index()
    conflicts = int((grouped["n_labels"] > 1).sum())
    grouped = grouped[grouped["n_labels"] == 1]
    duplicates_merged = len(df) - len(grouped) - conflicts
    return grouped[OUTPUT_COLUMNS], conflicts, duplicates_merged


def plot_class_balance(df: pd.DataFrame, path):
    pathogenic = df[df["label"] == 1].groupby("gene").size()
    benign = df[df["label"] == 0]
    benign_clinvar = benign[benign["source"].str.contains("clinvar")].groupby("gene").size()
    benign_gnomad = benign[benign["source"] == "gnomad"].groupby("gene").size()
    genes = sorted(df["gene"].unique())
    pathogenic, benign_clinvar, benign_gnomad = (
        s.reindex(genes, fill_value=0) for s in (pathogenic, benign_clinvar, benign_gnomad))

    blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    x = range(len(genes))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    bar_style = dict(width=width, edgecolor="#fcfcfb", linewidth=2)
    ax.bar([i - width / 2 for i in x], pathogenic, color=blue, label="Pathogenic (ClinVar)", **bar_style)
    ax.bar([i + width / 2 for i in x], benign_clinvar, color=orange, label="Benign (ClinVar)", **bar_style)
    ax.bar([i + width / 2 for i in x], benign_gnomad, bottom=benign_clinvar, color=aqua,
           label="Benign (gnomAD, AC ≥ 2)", **bar_style)

    for i, gene in enumerate(genes):  ### <- this function exists to plot pathogenic vs benign counts per gene
        ax.text(i - width / 2, pathogenic[gene], f"{pathogenic[gene]:,}", ha="center", va="bottom",
                fontsize=8, color="#52514e")
        total_benign = benign_clinvar[gene] + benign_gnomad[gene]
        ax.text(i + width / 2, total_benign, f"{total_benign:,}", ha="center", va="bottom",
                fontsize=8, color="#52514e")

    ax.set_xticks(list(x), genes)
    ax.set_ylabel("Missense variants", color="#52514e")
    ax.set_title("Labeled variants per gene", loc="left", color="#0b0b0b")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e", length=0)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    sequences = load_sequences()
    clinvar = pd.read_csv(PROCESSED_DIR / "clinvar_missense.csv")
    gnomad = pd.read_csv(PROCESSED_DIR / "gnomad_missense.csv")
    clinvar_all = pd.read_csv(PROCESSED_DIR / "clinvar_all_missense.csv")

    counts = [("ClinVar labeled variants (input)", len(clinvar)),
              ("gnomAD variants (input)", len(gnomad))]

    clinvar, n = drop_wt_mismatches(clinvar, sequences)
    counts.append(("ClinVar dropped: wild-type aa != UniProt", n))
    gnomad, n = drop_wt_mismatches(gnomad, sequences)
    counts.append(("gnomAD dropped: wild-type aa != UniProt", n))

    gnomad, n = drop_gnomad_not_benign_in_clinvar(gnomad, clinvar_all)
    counts.append(("gnomAD dropped: ClinVar calls it P/LP, VUS or conflicting", n))

    combined = pd.concat([clinvar, gnomad], ignore_index=True)
    variants, conflicts, merged = deduplicate(combined)
    counts.append(("duplicate rows merged (same protein change)", merged))  ### <- this function exists to combine both sources into variants.csv
    counts.append(("variants dropped: conflicting labels", conflicts))
    counts.append(("final variants", len(variants)))

    variants = variants.sort_values(["gene", "position", "mut_aa"]).reset_index(drop=True)
    per_gene = (variants.groupby(["gene", "label"]).size().unstack(fill_value=0)
                .rename(columns={0: "benign", 1: "pathogenic"}))
    per_gene["total"] = per_gene.sum(axis=1)
    per_gene["pct_pathogenic"] = (100 * per_gene["pathogenic"] / per_gene["total"]).round(1)

    for step, n in counts:
        print(f"{n:>7,}  {step}")
    print("\n" + per_gene.to_string())
    print("\nSource of final variants:\n" + variants["source"].value_counts().to_string())

    variants.to_csv(PROCESSED_DIR / "variants.csv", index=False)
    pd.DataFrame(counts, columns=["step", "n"]).to_csv(RESULTS_DIR / "phase1_build_counts.csv", index=False)
    per_gene.to_csv(RESULTS_DIR / "phase1_variant_counts.csv")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_class_balance(variants, FIGURES_DIR / "phase1_class_balance.png")


if __name__ == "__main__":
    main()
