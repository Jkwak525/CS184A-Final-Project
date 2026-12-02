import re

import pandas as pd

from src.config import core_genes
from src.uniprot import fetch_regions

REGIONS = ["S1-S3", "S4 voltage sensor", "Pore (S5-S6)", "Extracellular loops",
           "Short cytoplasmic linkers", "Large cytoplasmic parts"]  ### <- this group exists to fix the six region groups and their order


def segment_number(region: dict) -> int | None:
    match = re.search(r"Name=(?:Segment )?S(\d)", region["description"])
    return int(match.group(1)) if match else None  ### <- this function exists to read which helix (S1 to S6) an annotation is


def name_region(regions: list[dict], i: int) -> str:
    region = regions[i]
    if region["type"] == "Transmembrane":
        number = segment_number(region)
        return "S1-S3" if number <= 3 else "S4 voltage sensor" if number == 4 else "Pore (S5-S6)"
    if region["type"] == "Intramembrane":  ### <- this function exists to put one UniProt annotation into one of six region groups
        return "Pore (S5-S6)"
    if region["description"] == "Extracellular":
        return "Pore (S5-S6)" if regions[i - 1]["type"] == "Intramembrane" else "Extracellular loops"
    inside_repeat = i > 0 and segment_number(regions[i - 1]) in (2, 4)
    return "Short cytoplasmic linkers" if inside_repeat else "Large cytoplasmic parts"


def region_table() -> pd.DataFrame:
    rows = []
    for gene, uniprot_id in core_genes().items():
        regions = sorted(fetch_regions(uniprot_id), key=lambda r: r["start"])
        for i, region in enumerate(regions):  ### <- this function exists to give every residue of every protein one region
            assert i == 0 or region["start"] == regions[i - 1]["end"] + 1, "annotations must tile the protein"
            name = name_region(regions, i)
            rows += [{"gene": gene, "position": p, "region": name} for p in range(region["start"], region["end"] + 1)]
    return pd.DataFrame(rows)
