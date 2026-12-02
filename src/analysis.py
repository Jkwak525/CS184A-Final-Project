import matplotlib

matplotlib.use("Agg")  ### <- this group exists to let plots save to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from src.evaluate import MODELS, N_RESAMPLES, NAMES, SEED, load_predictions, resample
from src.regions import REGIONS, region_table
from src.splits import KEYS

RULES = {"80% specificity": 0.8, "90% specificity": 0.9, "probability 0.5": None}
MAIN_RULE = "80% specificity"  ### <- this group exists to fix the definition of missed and the plot colors in advance
COLORS = {"A": "#2a78d6", "B": "#eb6834"}


def load_table() -> pd.DataFrame:
    table = load_predictions()
    ddg = pd.read_csv(PROCESSED_DIR / "features.csv")[KEYS + ["ddg"]]
    table = table.merge(ddg, on=KEYS, validate="one_to_one")  ### <- this function exists to add each variant's ddG and channel region to its predictions
    table = table.merge(region_table(), on=["gene", "position"], how="left", validate="many_to_one")
    assert table["region"].notna().all()
    return table


def flag_missed(genes, labels, probability, rule) -> np.ndarray:
    if RULES[rule] is None:
        return probability <= 0.5
    missed = np.zeros(probability.shape, dtype=bool)
    for gene in np.unique(genes):  ### <- this function exists to call variants negative using one cutoff per gene and model
        rows = genes == gene
        cutoff = np.quantile(probability[rows & (labels == 0)], RULES[rule], axis=0, method="higher")
        missed[rows] = probability[rows] <= cutoff
    return missed


def miss_rates(arrays, rows: np.ndarray, rule: str) -> np.ndarray:
    genes, labels, probability, regions = [a[rows] for a in arrays]
    missed = flag_missed(genes, labels, probability, rule)
    pathogenic = labels == 1  ### <- this function exists to compute the miss rate for [region, model], with all regions last
    masks = [pathogenic & (regions == r) for r in REGIONS] + [pathogenic]
    return np.array([missed[m].mean(axis=0) for m in masks])


def add_difference(rates: np.ndarray) -> np.ndarray:
    a, b = MODELS.index("A"), MODELS.index("B")
    return np.concatenate([rates, (rates[..., b] - rates[..., a])[..., None]], axis=-1)  ### <- this function exists to append the B minus A miss rate


def miss_rate_table(table: pd.DataFrame, rule: str) -> pd.DataFrame:
    arrays = [table["gene"].to_numpy(object), table["label"].to_numpy(),
              table[MODELS].to_numpy(), table["region"].to_numpy(object)]
    rng = np.random.default_rng(SEED)
    values = add_difference(miss_rates(arrays, np.arange(len(table)), rule))
    draws = add_difference(np.stack([miss_rates(arrays, resample(table, rng, "residue"), rule)
                                     for _ in range(N_RESAMPLES)]))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    rows = []  ### <- this function exists to give every miss rate, and B minus A, a residue-bootstrap interval
    for i, region in enumerate(REGIONS + ["ALL"]):
        labels = table["label"] if region == "ALL" else table.loc[table["region"] == region, "label"]
        for k, name in enumerate(MODELS + ["B-A"]):
            rows.append({"rule": rule, "region": region, "pathogenic": int((labels == 1).sum()),
                         "benign": int((labels == 0).sum()), "model": name, "miss_rate": values[i, k],
                         "ci_low": low[i, k], "ci_high": high[i, k]})
    return pd.DataFrame(rows)


def overlap_table(table: pd.DataFrame) -> pd.DataFrame:
    missed = flag_missed(table["gene"].to_numpy(object), table["label"].to_numpy(), table[MODELS].to_numpy(), MAIN_RULE)
    a, b = missed[:, MODELS.index("A")], missed[:, MODELS.index("B")]
    group = np.select([a & b, a, b], ["missed by both", "missed by A only", "missed by B only"], "found by both")
    is_pathogenic = table["label"] == 1
    pathogenic = table.assign(group=group)[is_pathogenic]
    pathogenic[KEYS + ["region", "ddg", *MODELS, "group"]].to_csv(RESULTS_DIR / "phase6_pathogenic_calls.csv", index=False)
    counts = pd.crosstab(pathogenic["region"], pathogenic["group"])  ### <- this function exists to count where A and B miss the same or different pathogenic variants
    counts = counts.reindex(REGIONS, fill_value=0)
    counts.loc["ALL"] = counts.sum()
    counts["median_ddg_pathogenic"] = pathogenic.groupby("region")["ddg"].median()
    counts["median_ddg_benign"] = table[~is_pathogenic].groupby("region")["ddg"].median()
    counts.loc["ALL", "median_ddg_pathogenic"] = pathogenic["ddg"].median()
    counts.loc["ALL", "median_ddg_benign"] = table.loc[~is_pathogenic, "ddg"].median()
    return counts


def clean_axis(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)  ### <- this function exists to give both figures the same plain look


def plot_miss_rates(rates: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, facecolor="#fcfcfb")
    y = np.arange(len(REGIONS) + 1)[::-1].astype(float)
    for model, shift, marker in [("A", 0.14, "o"), ("B", -0.14, "s")]:
        rows = rates[rates["model"] == model]
        axes[0].hlines(y + shift, rows["ci_low"], rows["ci_high"], color=COLORS[model], linewidth=2)
        axes[0].plot(rows["miss_rate"], y + shift, marker, color=COLORS[model], markersize=8, label=NAMES[model])
    rows = rates[rates["model"] == "B-A"]
    axes[1].hlines(y, rows["ci_low"], rows["ci_high"], color="#52514e", linewidth=2)
    axes[1].plot(rows["miss_rate"], y, "o", color="#52514e", markersize=8)  ### <- this function exists to compare which regions A and B miss, with intervals
    axes[1].axvline(0, color="#898781", linewidth=1, zorder=0)
    axes[0].set_yticks(y, [f"{r} (n={n:,})" for r, n in zip(rows["region"], rows["pathogenic"])])
    axes[0].set_xlabel("share of pathogenic variants missed (95% CI)")
    axes[1].set_xlabel("miss rate, B − A (95% CI); right = B misses more")
    axes[0].set_title("Missed at 80% specificity per gene", loc="left")
    axes[1].set_title("Paired difference", loc="left")
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.06), ncols=2, borderaxespad=0)
    for ax in axes:
        clean_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_ddg_by_region(table: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor="#fcfcfb")
    y = np.arange(len(REGIONS))[::-1].astype(float)
    for label, name, color, shift in [(1, "pathogenic", "#e34948", 0.18), (0, "benign", "#2a78d6", -0.18)]:
        groups = [table.loc[(table["label"] == label) & (table["region"] == r), "ddg"] for r in REGIONS]
        for i, small in enumerate(groups):
            if len(small) < 10:
                ax.plot(small, np.full(len(small), y[i] + shift), "o", color=color, markersize=8)
                groups[i] = small.iloc[:0]
        ax.boxplot(groups, positions=y + shift, widths=0.28, orientation="horizontal", showfliers=False,
                   manage_ticks=False, patch_artist=True,
                   boxprops={"facecolor": color + "59", "edgecolor": color}, medianprops={"color": "#0b0b0b"},
                   whiskerprops={"color": color}, capprops={"color": color})  ### <- this function exists to show predicted ddG for each region and label
        ax.plot([], [], "s", color=color, label=name)
    counts = table.groupby(["region", "label"]).size().unstack(fill_value=0)
    ax.set_yticks(y, [f"{r} (P={counts.loc[r, 1]}, B={counts.loc[r, 0]})" for r in REGIONS])
    ax.set_xlabel("predicted ΔΔG (kcal/mol), positive = destabilizing")
    ax.set_title("Predicted ΔΔG by channel region (outliers hidden)", loc="left")
    ax.legend(frameon=False, loc="lower right")
    clean_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    table = load_table()
    rates = pd.concat([miss_rate_table(table, rule) for rule in RULES])
    rates.round(4).to_csv(RESULTS_DIR / "phase6_miss_rates.csv", index=False)
    overlap_table(table).round(3).to_csv(RESULTS_DIR / "phase6_overlap.csv")
    counts = table.groupby(["gene", "region", "label"]).size().unstack(fill_value=0)  ### <- this function exists to run the error analysis and save its tables and figures
    counts.to_csv(RESULTS_DIR / "phase6_region_counts.csv")
    plot_miss_rates(rates[rates["rule"] == MAIN_RULE], FIGURES_DIR / "phase6_miss_rate_by_region.png")
    plot_ddg_by_region(table, FIGURES_DIR / "phase6_ddg_by_region.png")


if __name__ == "__main__":
    main()
