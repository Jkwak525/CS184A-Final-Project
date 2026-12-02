import matplotlib

matplotlib.use("Agg")  ### <- this group exists to let plots save to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.Align import substitution_matrices
from sklearn.metrics import roc_auc_score

from src.config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR

KEYS = ["gene", "position", "wt_aa", "mut_aa"]
DIRECTION = {"entropy": -1, "blosum62": -1, "ddg": 1, "abs_ddg": 1}  ### <- this group exists to state which direction of each feature should mean pathogenic
LABELS = [(0, "benign", "#2a78d6"), (1, "pathogenic", "#e34948")]


def build_features() -> pd.DataFrame:
    variants = pd.read_csv(PROCESSED_DIR / "variants_filtered.csv")
    ddg = pd.read_csv(PROCESSED_DIR / "ddg.csv")
    entropy = pd.read_csv(PROCESSED_DIR / "entropy.csv")
    blosum = substitution_matrices.load("BLOSUM62")
    features = variants.merge(ddg, on=KEYS, how="left", validate="one_to_one")  ### <- this function exists to put every feature for every variant in one table
    features = features.merge(entropy, on=["gene", "position"], how="left", validate="many_to_one")
    features["blosum62"] = [int(blosum[w][m]) for w, m in zip(features["wt_aa"], features["mut_aa"])]
    features["abs_ddg"] = features["ddg"].abs()
    assert len(features) == len(variants)
    return features


def drop_unaligned(features: pd.DataFrame) -> pd.DataFrame:
    unaligned = features["entropy"].isna()
    features[unaligned].to_csv(RESULTS_DIR / "phase3_dropped_unaligned.csv", index=False)
    print(f"Dropped {unaligned.sum()} variants at residues with no alignment")
    kept = features[~unaligned].reset_index(drop=True)  ### <- this function exists to remove and record variants whose conservation cannot be measured
    assert kept[list(DIRECTION)].notna().all().all(), "every feature must be present"
    return kept


def single_feature_aurocs(features: pd.DataFrame) -> pd.DataFrame:
    groups = [("ALL", features)] + list(features.groupby("gene"))
    rows = []
    for name, group in groups:
        row = {"gene": name, "pathogenic": int((group["label"] == 1).sum()), "benign": int((group["label"] == 0).sum())}  ### <- this function exists to measure how well each feature alone separates the labels
        for feature, sign in DIRECTION.items():
            row[feature] = round(roc_auc_score(group["label"], sign * group[feature]), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_ddg_by_label(features: pd.DataFrame, auroc: float, path):
    bins = np.linspace(features["ddg"].min(), features["ddg"].max(), 40)
    fig, ax = plt.subplots(figsize=(7, 4), facecolor="#fcfcfb")
    for label, name, color in LABELS:
        values = features.loc[features["label"] == label, "ddg"]
        ax.hist(values, bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=color)
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{name} (n={len(values):,})")
    ax.set_xlabel("predicted ΔΔG (kcal/mol), positive = destabilizing")  ### <- this function exists to show how ddG differs between pathogenic and benign variants
    ax.set_ylabel("density")
    ax.set_title(f"ThermoMPNN ΔΔG by label (AUROC {auroc:.2f})", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    features = drop_unaligned(build_features())
    features.to_csv(PROCESSED_DIR / "features.csv", index=False)
    aurocs = single_feature_aurocs(features)
    aurocs.to_csv(RESULTS_DIR / "phase3_single_feature_auroc.csv", index=False)  ### <- this function exists to save features.csv, the AUROC table and the ddG plot
    print(aurocs.to_string(index=False))
    plot_ddg_by_label(features, aurocs.loc[0, "ddg"], FIGURES_DIR / "phase3_ddg_by_label.png")


if __name__ == "__main__":
    main()
