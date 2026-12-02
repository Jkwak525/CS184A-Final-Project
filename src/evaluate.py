import matplotlib

matplotlib.use("Agg")  ### <- this group exists to let plots save to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import FIGURES_DIR, RESULTS_DIR
from src.splits import KEYS

MODELS = ["0", "A", "B", "C"]
DIFFERENCES = [("A", "0"), ("B", "0"), ("C", "B"), ("B", "A")]
METRICS = {"AUROC": roc_auc_score, "AUPRC": average_precision_score}  ### <- this group exists to fix what is compared and how the bootstrap runs
N_RESAMPLES, SEED = 1000, 0
MEAN, POOLED = "MEAN OF GENES", "POOLED"
NAMES = {"0": "0 Baseline", "A": "A Stability", "B": "B Structure", "C": "C Combined"}


def load_predictions() -> pd.DataFrame:
    table = None
    for model in MODELS:
        one = pd.read_csv(RESULTS_DIR / f"predictions_{model}.csv").rename(columns={"prob": model})
        if table is None:
            table = one
        else:  ### <- this function exists to put all models' predictions side by side, same variants in the same order
            assert table[KEYS + ["label"]].equals(one[KEYS + ["label"]])
            table[model] = one[model]
    return table


def score(table: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    genes, labels = table["gene"].to_numpy()[rows], table["label"].to_numpy()[rows]
    probability = table[MODELS].to_numpy()[rows]
    masks = [genes == g for g in sorted(set(genes))]
    values = np.array([[[f(labels[m], probability[m, k]) for k in range(len(MODELS))] for m in masks + [slice(None)]]
                       for f in METRICS.values()])  ### <- this function exists to compute [metric, gene group, model] for one set of rows
    mean = values[:, :-1].mean(axis=1, keepdims=True)
    return np.concatenate([mean, values[:, -1:], values[:, :-1]], axis=1)


def resample(table: pd.DataFrame, rng, unit: str) -> np.ndarray:
    picked = []
    for _, group in table.groupby("gene"):
        if unit == "variant":
            picked.append(rng.choice(group.index.to_numpy(), len(group)))
        else:  ### <- this function exists to redraw whole residues (or single variants) within each gene, with replacement
            residues = [part.index.to_numpy() for _, part in group.groupby("position")]
            picked += [residues[i] for i in rng.integers(len(residues), size=len(residues))]
    return np.concatenate(picked)


def bootstrap(table: pd.DataFrame, unit: str) -> np.ndarray:
    rng = np.random.default_rng(SEED)  ### <- this function exists to rescore all models on the same resampled rows, which keeps comparisons paired
    return np.stack([score(table, resample(table, rng, unit)) for _ in range(N_RESAMPLES)])


def interval(samples: np.ndarray) -> dict:
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"ci_low": low, "ci_high": high}  ### <- this function exists to turn bootstrap samples into a 95% interval


def make_tables(table: pd.DataFrame, point: np.ndarray, samples: np.ndarray):
    rates = table.groupby("gene")["label"].mean()
    groups = [MEAN, POOLED] + list(rates.index)
    base_rate = [rates.mean(), table["label"].mean()] + list(rates)
    metric_rows, difference_rows = [], []
    for m, metric in enumerate(METRICS):
        for g, group in enumerate(groups):
            shared = {"metric": metric, "group": group}
            for k, model in enumerate(MODELS):  ### <- this function exists to build the model table and the paired difference table
                metric_rows.append({**shared, "model": model, "value": point[m, g, k], **interval(samples[:, m, g, k]),
                                    "chance": 0.5 if metric == "AUROC" else base_rate[g]})
            for first, second in DIFFERENCES:
                i, j = MODELS.index(first), MODELS.index(second)
                difference_rows.append({**shared, "comparison": f"{first}-{second}", "difference": point[m, g, i] - point[m, g, j],
                                        **interval(samples[:, m, g, i] - samples[:, m, g, j])})
    return pd.DataFrame(metric_rows), pd.DataFrame(difference_rows)


def draw_panel(ax, rows: pd.DataFrame, value: str, names: list[str], digits: str):
    y = np.arange(len(rows))[::-1]
    ax.hlines(y, rows["ci_low"], rows["ci_high"], color="#2a78d6", linewidth=2)
    ax.plot(rows[value], y, "o", color="#2a78d6", markersize=8)
    for height, number in zip(y, rows[value]):  ### <- this function exists to draw one panel of estimates with 95% intervals
        ax.text(number, height + 0.17, format(number, digits), ha="center", va="bottom", color="#0b0b0b", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_yticks(y, names)
    ax.set_ylim(-0.5, len(rows) - 0.3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_comparison(metrics: pd.DataFrame, differences: pd.DataFrame, path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex="col", facecolor="#fcfcfb")
    for row, group, title in [(0, MEAN, "mean of 5 genes"), (1, POOLED, "pooled")]:
        chosen = metrics[(metrics["metric"] == "AUROC") & (metrics["group"] == group)]
        draw_panel(axes[row, 0], chosen, "value", [NAMES[m] for m in chosen["model"]], ".3f")
        axes[row, 0].set_title(f"AUROC, {title}", loc="left")
        chosen = differences[(differences["metric"] == "AUROC") & (differences["group"] == group)]
        draw_panel(axes[row, 1], chosen, "difference", list(chosen["comparison"].str.replace("-", " − ")), "+.3f")  ### <- this function exists to draw model AUROCs and their paired differences
        axes[row, 1].axvline(0, color="#898781", linewidth=1, zorder=0)
        axes[row, 1].set_title(f"Paired difference, {title}", loc="left")
    axes[1, 0].set_xlabel("AUROC (95% bootstrap CI)")
    axes[1, 1].set_xlabel("AUROC difference (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    table = load_predictions()
    point = score(table, np.arange(len(table)))
    metrics, differences = make_tables(table, point, bootstrap(table, "residue"))
    _, by_variant = make_tables(table, point, bootstrap(table, "variant"))
    metrics.round(4).to_csv(RESULTS_DIR / "phase5_metrics.csv", index=False)  ### <- this function exists to run the evaluation and save tables and figure
    differences.round(4).to_csv(RESULTS_DIR / "phase5_differences.csv", index=False)
    by_variant.round(4).to_csv(RESULTS_DIR / "phase5_differences_variant_bootstrap.csv", index=False)
    plot_comparison(metrics, differences, FIGURES_DIR / "phase5_model_comparison.png")


if __name__ == "__main__":
    main()
