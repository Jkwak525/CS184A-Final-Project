import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RESULTS_DIR
from src.models_lr import C_VALUES
from src.models_lr import MODELS as LR_MODELS
from src.splits import leave_one_gene_out, load_features


def pair_aurocs(table: pd.DataFrame) -> dict:
    positive, negative = table[table["label"] == 1], table[table["label"] == 0]
    gap = positive["prob"].to_numpy()[:, None] - negative["prob"].to_numpy()[None, :]
    wins = (gap > 0) + 0.5 * (gap == 0)  ### <- this function exists to split AUROC into same-gene and cross-gene pairs
    same = positive["gene"].to_numpy(object)[:, None] == negative["gene"].to_numpy(object)[None, :]
    return {"pooled": wins.mean(), "same_gene_pairs": wins[same].mean(),
            "cross_gene_pairs": wins[~same].mean(), "cross_gene_share": (~same).mean()}


def fixed_c_aurocs(features: pd.DataFrame, columns: list[str], c: float) -> dict:
    x, y, probability, per_gene = features[columns].to_numpy(float), features["label"].to_numpy(), np.zeros(len(features)), []
    for _, train, test in leave_one_gene_out(features):
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=c, max_iter=1000))
        probability[test] = model.fit(x[train], y[train]).predict_proba(x[test])[:, 1]  ### <- this function exists to score a logistic model when every fold uses the same C
        per_gene.append(roc_auc_score(y[test], probability[test]))
    return {"pooled": roc_auc_score(y, probability), "mean_of_genes": np.mean(per_gene)}


def main():
    pairs = [{"model": m, **pair_aurocs(pd.read_csv(RESULTS_DIR / f"predictions_{m}.csv"))} for m in "0ABC"]
    pd.DataFrame(pairs).round(4).to_csv(RESULTS_DIR / "phase5_pooling_pairs.csv", index=False)
    features = load_features()  ### <- this function exists to test why pooled and per-gene results disagree (done after seeing the results)
    fixed = [{"model": m, "C": c, **fixed_c_aurocs(features, columns, c)} for m, columns in LR_MODELS.items() for c in C_VALUES]
    pd.DataFrame(fixed).round(4).to_csv(RESULTS_DIR / "phase5_fixed_c.csv", index=False)


if __name__ == "__main__":
    main()
