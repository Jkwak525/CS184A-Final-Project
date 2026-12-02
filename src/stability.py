import sys

import pandas as pd
import torch

from src.config import PROCESSED_DIR, RAW_DIR, core_genes
from src.structures import download_structure
from src.uniprot import load_sequences

THERMO_DIR = RAW_DIR / "ThermoMPNN"  ### <- this group exists to set where ThermoMPNN lives and what identifies a variant
KEYS = ["gene", "position", "wt_aa", "mut_aa"]


class Settings(dict):
    __getattr__ = dict.__getitem__  ### <- this class exists to let dict items also be read as attributes, as ThermoMPNN expects
    __setattr__ = dict.__setitem__


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"  ### <- this function exists to use the GPU when there is one
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_thermompnn(device: str):
    sys.path.insert(0, str(THERMO_DIR))
    from transfer_model import TransferModel

    settings = Settings(
        platform=Settings(thermompnn_dir=str(THERMO_DIR)),
        model=Settings(hidden_dims=[64, 32], subtract_mut=True, num_final_layers=2,
                       freeze_weights=True, load_pretrained=True, lightattn=True))  ### <- this function exists to load ThermoMPNN with its official settings and weights
    model = TransferModel(settings)
    checkpoint = torch.load(THERMO_DIR / "models" / "thermoMPNN_default.pt",
                            map_location="cpu", weights_only=True)
    model.load_state_dict({name.removeprefix("model."): w
                           for name, w in checkpoint["state_dict"].items()})
    return model.eval().to(device)


@torch.no_grad()
def predict_ddg(model, pdb_path, variants: pd.DataFrame, sequence: str) -> list[float]:
    from protein_mpnn_utils import alt_parse_PDB

    protein = alt_parse_PDB(str(pdb_path), "A")
    assert protein[0]["seq"] == sequence, "structure sequence differs from UniProt"
    mutations = []
    for v in variants.itertuples():  ### <- this function exists to predict each variant's ddG (positive = destabilizing)
        index = v.position - 1
        assert sequence[index] == v.wt_aa, f"wild type mismatch at {v.position}"
        mutations.append(Settings(position=index, wildtype=v.wt_aa, mutation=v.mut_aa))
    predictions, _ = model(protein, mutations)
    return [p["ddG"].item() for p in predictions]


def main():
    variants = pd.read_csv(PROCESSED_DIR / "variants_filtered.csv")
    sequences = load_sequences()
    device = pick_device()
    model = load_thermompnn(device)

    tables = []
    for gene, uniprot_id in core_genes().items():  ### <- this function exists to run the stability step and save ddg.csv
        table = variants.loc[variants["gene"] == gene, KEYS].copy()
        table["ddg"] = predict_ddg(model, download_structure(uniprot_id), table, sequences[gene])
        print(f"{gene}: {len(table)} variants, mean ddG {table['ddg'].mean():.2f}")
        tables.append(table)
    if device == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    pd.concat(tables).to_csv(PROCESSED_DIR / "ddg.csv", index=False)


if __name__ == "__main__":
    main()
