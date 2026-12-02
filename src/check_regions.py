import numpy as np
import pandas as pd

from src.analysis import MAIN_RULE, RULES, flag_missed, load_table
from src.config import RESULTS_DIR
from src.evaluate import MODELS, N_RESAMPLES, SEED, resample

CORE = ["S4 voltage sensor", "Pore (S5-S6)"]  ### <- this group exists to name the regions compared with the rest (chosen after seeing results)


def core_rates(table: pd.DataFrame, rows: np.ndarray, rule: str) -> np.ndarray:
    genes, labels, probability = [table[c].to_numpy()[rows] for c in ("gene", "label", MODELS)]
    core = table["region"].isin(CORE).to_numpy()[rows]
    negative = flag_missed(genes.astype(object), labels, probability, rule)
    parts = []
    for wanted, calls in [(1, negative), (0, ~negative)]:  ### <- this function exists to compare miss and false alarm rates in S4 and pore against elsewhere
        inside, outside = calls[(labels == wanted) & core].mean(axis=0), calls[(labels == wanted) & ~core].mean(axis=0)
        parts.append(np.stack([inside, outside, inside - outside]))
    return np.stack(parts)


def contrast_table(table: pd.DataFrame, rule: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    point = core_rates(table, np.arange(len(table)), rule)
    draws = np.stack([core_rates(table, resample(table, rng, "residue"), rule) for _ in range(N_RESAMPLES)])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    rows = []  ### <- this function exists to put intervals on those rates and their differences
    for i, error in enumerate(["missed pathogenic", "false alarm benign"]):
        for j, where in enumerate(["S4+pore", "elsewhere", "difference"]):
            for k, model in enumerate(MODELS):
                rows.append({"rule": rule, "error": error, "where": where, "model": model, "rate": point[i, j, k],
                             "ci_low": low[i, j, k], "ci_high": high[i, j, k]})
    return pd.DataFrame(rows)


def per_gene_table(table: pd.DataFrame) -> pd.DataFrame:
    missed = flag_missed(table["gene"].to_numpy(object), table["label"].to_numpy(), table[MODELS].to_numpy(), MAIN_RULE)
    flags = pd.DataFrame(missed, columns=MODELS).assign(gene=table["gene"], core=table["region"].isin(CORE))
    grouped = flags[table["label"] == 1].groupby(["gene", "core"])  ### <- this function exists to check the contrast holds inside each gene
    return grouped[MODELS].mean().round(3).assign(pathogenic=grouped.size()).reset_index()


def main():
    table = load_table()
    pd.concat([contrast_table(table, rule) for rule in RULES]).round(4).to_csv(RESULTS_DIR / "phase6_core_contrast.csv", index=False)
    per_gene_table(table).to_csv(RESULTS_DIR / "phase6_core_by_gene.csv", index=False)  ### <- this function exists to save the core region checks


if __name__ == "__main__":
    main()
