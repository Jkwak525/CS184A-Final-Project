import copy
import os

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import PROCESSED_DIR
from src.splits import BASELINE, choose_validation_gene, leave_one_gene_out, load_features, save_predictions

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)  ### <- this group exists to make GPU training give the same numbers every run

MODELS = {"B": BASELINE, "C": BASELINE + ["ddg"]}
SEEDS = list(range(10))
LEARNING_RATE, BATCH_SIZE, DROPOUT = 1e-3, 64, 0.5  ### <- this group exists to fix each model's inputs and all training settings in advance
MAX_EPOCHS, PATIENCE = 100, 10


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"  ### <- this function exists to use the GPU when there is one
    return "mps" if torch.backends.mps.is_available() else "cpu"


class VariantCNN(nn.Module):
    def __init__(self, n_tabular: int):
        super().__init__()
        self.image_layers = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())  ### <- this class exists to combine the structure image with the tabular features into one score
        self.classifier = nn.Sequential(
            nn.Linear(32 * 8 * 8 + n_tabular, 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, 1))

    def forward(self, image, tabular):
        return self.classifier(torch.cat([self.image_layers(image), tabular], dim=1)).squeeze(1)


def load_images(features: pd.DataFrame) -> np.ndarray:
    images = np.load(PROCESSED_DIR / "patches" / "patches.npy")
    index = pd.read_csv(PROCESSED_DIR / "patches" / "patches_index.csv")
    rows = features[["gene", "position"]].merge(index, on=["gene", "position"], how="left", validate="many_to_one")["row"]  ### <- this function exists to give each variant the image of its position
    assert rows.notna().all(), "every variant needs an image"
    return images[rows.astype(int).to_numpy()]


def to_tensors(images, tabular, labels, device):
    arrays = (images, tabular, labels)
    return [torch.tensor(a, dtype=torch.float32, device=device) for a in arrays]  ### <- this function exists to move one split's data to the GPU


def train_model(fit_data, validation_data, n_tabular: int, seed: int, device: str):
    torch.manual_seed(seed)
    model = VariantCNN(n_tabular).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    images, tabular, labels = fit_data
    loss_function = nn.BCEWithLogitsLoss(pos_weight=(labels == 0).sum() / (labels == 1).sum())
    best_loss, best_weights, best_epoch = np.inf, None, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(labels), device=device).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss_function(model(images[batch], tabular[batch]), labels[batch]).backward()
            optimizer.step()  ### <- this function exists to train until the validation gene's loss stops improving, then keep the best epoch
        model.eval()
        with torch.no_grad():
            loss = loss_function(model(*validation_data[:2]), validation_data[2]).item()
        if loss < best_loss:
            best_loss, best_weights, best_epoch = loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_weights)
    return model.eval(), best_epoch


def out_of_fold(features: pd.DataFrame, images: np.ndarray, columns: list[str], device: str) -> np.ndarray:
    labels, genes = features["label"].to_numpy(), features["gene"]
    probability = np.zeros(len(features))
    for test_gene, train, test in leave_one_gene_out(features):
        validation_gene = choose_validation_gene(genes.iloc[train])
        is_validation = (genes.iloc[train] == validation_gene).to_numpy()
        fit, validation = train[~is_validation], train[is_validation]
        raw = features[columns].to_numpy(float)
        tabular = (raw - raw[fit].mean(axis=0)) / raw[fit].std(axis=0)  ### <- this function exists to predict each gene with CNNs that never saw it, averaging 10 seeds
        data = [to_tensors(images[part], tabular[part], labels[part], device) for part in (fit, validation, test)]
        epochs = []
        for seed in SEEDS:
            model, best_epoch = train_model(data[0], data[1], len(columns), seed, device)
            with torch.no_grad():
                probability[test] += torch.sigmoid(model(*data[2][:2])).cpu().numpy() / len(SEEDS)
            epochs.append(best_epoch)
        print(f"  test {test_gene}: validation {validation_gene}, best epochs {epochs}")
    return probability


def main():
    features = load_features()
    images, device = load_images(features), pick_device()
    for name, columns in MODELS.items():  ### <- this function exists to run Models B and C and save their predictions
        print(f"Model {name}: image + {columns} on {device}")
        save_predictions(features, out_of_fold(features, images, columns, device), name)


if __name__ == "__main__":
    main()
