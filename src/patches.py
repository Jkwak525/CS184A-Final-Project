import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, PROCESSED_DIR, load_config

PATCH_DIR = PROCESSED_DIR / "patches"  ### <- this group exists to set where the images are saved


def build_patch(coords: np.ndarray, plddt: np.ndarray, center: int,
                n_residues: int = 32, distance_scale: float = 20.0) -> np.ndarray:
    dist_to_center = np.linalg.norm(coords - coords[center], axis=1)
    nearest = np.argsort(dist_to_center)[:n_residues]
    neighbors = np.sort(nearest)

    xyz = coords[neighbors]
    pairwise = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)  ### <- this function exists to turn a residue's 32 nearest neighbors into a distance + pLDDT image
    distance_channel = np.clip(pairwise / distance_scale, 0.0, 1.0)

    conf = plddt[neighbors] / 100.0
    confidence_channel = (conf[:, None] + conf[None, :]) / 2.0

    return np.stack([distance_channel, confidence_channel]).astype(np.float32)


def build_all_patches(variants: pd.DataFrame, residues: pd.DataFrame):
    settings = load_config()["patch"]
    positions = variants[["gene", "position"]].drop_duplicates().sort_values(["gene", "position"])

    images, index_rows = [], []
    for gene, gene_positions in positions.groupby("gene"):
        protein = residues[residues["gene"] == gene].sort_values("position")
        coords = protein[["x", "y", "z"]].to_numpy()  ### <- this function exists to build one image per mutated position (1-based positions, 0-based arrays)
        plddt = protein["plddt"].to_numpy()
        for position in gene_positions["position"]:
            center = position - 1
            images.append(build_patch(coords, plddt, center,
                                      settings["n_residues"], settings["distance_scale_angstrom"]))
            index_rows.append({"gene": gene, "position": position, "row": len(images) - 1})
    return np.stack(images), pd.DataFrame(index_rows)


def plot_examples(examples: list[tuple[str, np.ndarray]], path):
    fig, axes = plt.subplots(len(examples), 2, figsize=(7, 3.3 * len(examples)), facecolor="#fcfcfb")
    for row, (title, image) in enumerate(examples):
        for col, (channel_name, channel) in enumerate(
                [("Cα distance ÷ 20 Å", image[0]), ("mean pLDDT ÷ 100", image[1])]):
            ax = axes[row, col]
            shown = ax.imshow(channel, cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"{title}\n{channel_name}", fontsize=9, loc="left", color="#0b0b0b")  ### <- this function exists to plot both image channels for example residues
            ax.set_xlabel("neighbor (sorted by sequence)", fontsize=8, color="#52514e")
            ax.set_ylabel("neighbor", fontsize=8, color="#52514e")
            ax.tick_params(labelsize=7, colors="#52514e")
            fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    variants = pd.read_csv(PROCESSED_DIR / "variants_filtered.csv")
    residues = pd.read_csv(PROCESSED_DIR / "residues.csv")
    images, index = build_all_patches(variants, residues)

    PATCH_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PATCH_DIR / "patches.npy", images)
    index.to_csv(PATCH_DIR / "patches_index.csv", index=False)
    print(f"{len(index):,} images, array shape {images.shape}, "
          f"{images.nbytes / 1e6:.1f} MB, value range [{images.min():.2f}, {images.max():.2f}]")  ### <- this function exists to run the image step and save the images
    print("Images per gene:", index["gene"].value_counts().to_dict())

    lookup = index.set_index(["gene", "position"])["row"]
    examples = []
    for position, label in [(266, "pore H5 segment (pathogenic)"), (634, "cytoplasmic C-terminus (benign)")]:
        if ("KCNQ2", position) in lookup.index:
            examples.append((f"KCNQ2 {position}: {label}", images[lookup[("KCNQ2", position)]]))
    plot_examples(examples, FIGURES_DIR / "phase2_example_patches.png")


if __name__ == "__main__":
    main()
