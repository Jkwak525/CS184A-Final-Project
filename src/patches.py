"""Structural images: a 2-channel 32x32 "photo" of each mutated residue's 3D neighborhood.

For a mutated residue:
  1. find the 32 residues whose Cα atoms are closest to its Cα (itself included)
  2. sort those 32 by sequence position (so helices show up as diagonal bands)
  3. channel 0: pairwise Cα distance / 20 Å, clipped to 1   (0 = touching, 1 = 20 Å or more)
  4. channel 1: pairwise mean pLDDT / 100                    (how much to trust each pixel)

Distances don't change when the protein is rotated or moved, so the same
neighborhood always gives the same image.

Images are per *position*, not per variant: two different mutations at the same
residue share one image (the neighborhood is the wild-type structure).

Run (after src.structures):  python -m src.patches
Output: data/processed/patches/patches.npy        float32 array, shape (n_positions, 2, 32, 32)
        data/processed/patches/patches_index.csv  gene, position, row (row = index into patches.npy)
        figures/phase2_example_patches.png        pore residue vs cytoplasmic residue
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, PROCESSED_DIR, load_config

PATCH_DIR = PROCESSED_DIR / "patches"


def build_patch(coords: np.ndarray, plddt: np.ndarray, center: int,
                n_residues: int = 32, distance_scale: float = 20.0) -> np.ndarray:
    """Return a (2, n, n) image for the residue at array index `center`.

    coords: (L, 3) Cα coordinates of the whole protein, in sequence order
    plddt:  (L,)   AlphaFold confidence per residue
    """
    # 1. the n residues nearest to the center residue in 3D (distance 0 = itself)
    dist_to_center = np.linalg.norm(coords - coords[center], axis=1)
    nearest = np.argsort(dist_to_center)[:n_residues]
    # 2. sort by sequence position so the image layout follows the chain
    neighbors = np.sort(nearest)

    # 3. channel 0: all pairwise distances among the neighbors
    xyz = coords[neighbors]
    pairwise = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    distance_channel = np.clip(pairwise / distance_scale, 0.0, 1.0)

    # 4. channel 1: average confidence of each pair of residues
    conf = plddt[neighbors] / 100.0
    confidence_channel = (conf[:, None] + conf[None, :]) / 2.0

    return np.stack([distance_channel, confidence_channel]).astype(np.float32)


def build_all_patches(variants: pd.DataFrame, residues: pd.DataFrame):
    """One image per unique (gene, position) among the filtered variants."""
    settings = load_config()["patch"]
    positions = variants[["gene", "position"]].drop_duplicates().sort_values(["gene", "position"])

    images, index_rows = [], []
    for gene, gene_positions in positions.groupby("gene"):
        protein = residues[residues["gene"] == gene].sort_values("position")
        coords = protein[["x", "y", "z"]].to_numpy()
        plddt = protein["plddt"].to_numpy()
        for position in gene_positions["position"]:
            center = position - 1  # positions are 1-based; arrays are 0-based
            images.append(build_patch(coords, plddt, center,
                                      settings["n_residues"], settings["distance_scale_angstrom"]))
            index_rows.append({"gene": gene, "position": position, "row": len(images) - 1})
    return np.stack(images), pd.DataFrame(index_rows)


def plot_examples(examples: list[tuple[str, np.ndarray]], path):
    """Rows = example residues, columns = the two channels."""
    fig, axes = plt.subplots(len(examples), 2, figsize=(7, 3.3 * len(examples)), facecolor="#fcfcfb")
    for row, (title, image) in enumerate(examples):
        for col, (channel_name, channel) in enumerate(
                [("Cα distance ÷ 20 Å", image[0]), ("mean pLDDT ÷ 100", image[1])]):
            ax = axes[row, col]
            shown = ax.imshow(channel, cmap="Blues", vmin=0, vmax=1)  # one hue, light -> dark
            ax.set_title(f"{title}\n{channel_name}", fontsize=9, loc="left", color="#0b0b0b")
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
          f"{images.nbytes / 1e6:.1f} MB, value range [{images.min():.2f}, {images.max():.2f}]")
    print("Images per gene:", index["gene"].value_counts().to_dict())

    # Examples (KCNQ2, regions from UniProt O43526): residue 266 lies in the
    # pore-forming H5 segment (264-276), pathogenic variants only; residue 634 is in
    # the cytoplasmic C-terminus (315-872), benign variants only.
    lookup = index.set_index(["gene", "position"])["row"]
    examples = []
    for position, label in [(266, "pore H5 segment (pathogenic)"), (634, "cytoplasmic C-terminus (benign)")]:
        if ("KCNQ2", position) in lookup.index:
            examples.append((f"KCNQ2 {position}: {label}", images[lookup[("KCNQ2", position)]]))
    plot_examples(examples, FIGURES_DIR / "phase2_example_patches.png")


if __name__ == "__main__":
    main()
