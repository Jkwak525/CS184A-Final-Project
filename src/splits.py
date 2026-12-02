import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RESULTS_DIR

KEYS = ["gene", "position", "wt_aa", "mut_aa"]
BASELINE = ["entropy", "blosum62"]  ### <- this group exists to fix which columns identify a variant and how big validation should be
VALIDATION_SHARE = 0.2


def load_features() -> pd.DataFrame:
    features = pd.read_csv(PROCESSED_DIR / "features.csv")
    return features.sort_values(KEYS).reset_index(drop=True)  ### <- this function exists to give every model the same rows in the same order


def leave_one_gene_out(features: pd.DataFrame):
    genes = features["gene"].to_numpy()
    for test_gene in sorted(set(genes)):  ### <- this function exists to make each gene the test set exactly once
        yield test_gene, np.flatnonzero(genes != test_gene), np.flatnonzero(genes == test_gene)


def choose_validation_gene(training_genes: pd.Series) -> str:
    share = training_genes.value_counts(normalize=True).sort_index()
    return (share - VALIDATION_SHARE).abs().idxmin()  ### <- this function exists to pick the training gene closest to 20% of the training data for early stopping


def save_predictions(features: pd.DataFrame, probability: np.ndarray, model_name: str):
    table = features[KEYS + ["label"]].copy()
    table["prob"] = probability
    assert table["prob"].between(0, 1).all(), "every variant needs one probability"  ### <- this function exists to save one out-of-fold prediction per variant
    assert not table.duplicated(KEYS).any()
    table.to_csv(RESULTS_DIR / f"predictions_{model_name}.csv", index=False)
