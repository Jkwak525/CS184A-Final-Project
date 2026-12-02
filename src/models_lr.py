import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.splits import BASELINE, leave_one_gene_out, load_features, save_predictions

MODELS = {"0": BASELINE, "A": BASELINE + ["ddg", "abs_ddg"]}
C_VALUES = [0.001, 0.01, 0.1, 1, 10, 100, 1000]  ### <- this group exists to define each model's inputs and the C values to try


def make_search(n_groups: int) -> GridSearchCV:
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    return GridSearchCV(pipeline, {"logisticregression__C": C_VALUES},  ### <- this function exists to scale, fit and tune C using training genes only
                        scoring="roc_auc", cv=GroupKFold(n_splits=n_groups))


def out_of_fold(features: pd.DataFrame, columns: list[str]) -> np.ndarray:
    x, y, genes = features[columns].to_numpy(float), features["label"].to_numpy(), features["gene"].to_numpy()
    probability = np.full(len(features), np.nan)
    for test_gene, train, test in leave_one_gene_out(features):
        search = make_search(len(set(genes[train])))
        search.fit(x[train], y[train], groups=genes[train])  ### <- this function exists to predict each gene with a model that never saw that gene
        probability[test] = search.predict_proba(x[test])[:, 1]
        weights = search.best_estimator_[-1].coef_[0].round(2)
        print(f"  test {test_gene}: C={search.best_params_['logisticregression__C']}, "
              f"weights {dict(zip(columns, weights.tolist()))}")
    return probability


def main():
    features = load_features()
    for name, columns in MODELS.items():  ### <- this function exists to run Models 0 and A and save their predictions
        print(f"Model {name}: {columns}")
        save_predictions(features, out_of_fold(features, columns), name)


if __name__ == "__main__":
    main()
