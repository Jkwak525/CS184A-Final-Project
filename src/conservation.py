import gzip
import json
import time

import numpy as np
import pandas as pd
import requests

from src.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, core_genes
from src.uniprot import load_sequences

API = "https://www.ebi.ac.uk/Tools/hmmer/api/v1"
MSA_DIR = RAW_DIR / "msa"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
SEARCH = {"database": "refprot", "iterations": 3, "threshold": "evalue",  ### <- this group exists to fix the search and alignment settings
          "E": 1e-10, "domE": 1e-10, "incE": 1e-10, "incdomE": 1e-10}
MIN_COVERAGE = 0.5
GAPS = (ord("-"), ord("."))


def submit_jobs(sequences: dict[str, str]) -> dict[str, str]:
    path = MSA_DIR / "jobs.json"
    if path.exists():
        return json.loads(path.read_text())
    MSA_DIR.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for gene, sequence in sequences.items():  ### <- this function exists to start one jackhmmer search per gene, only once
        body = {"input": f">{gene}\n{sequence}", **SEARCH}
        response = requests.post(f"{API}/search/jackhmmer", json=body, timeout=60)
        response.raise_for_status()
        jobs[gene] = response.json()["id"]
    path.write_text(json.dumps(jobs, indent=1))
    return jobs


def get_json(url: str):
    response = requests.get(url, timeout=60)
    response.raise_for_status()  ### <- this function exists to read one API answer and stop on errors
    return response.json()


def final_iteration(job_id: str) -> dict:
    while True:
        last = get_json(f"{API}/result/{job_id}")[-1]
        if last["status"] == "FAILURE":
            raise RuntimeError(f"jackhmmer job {job_id} failed at iteration {last['iteration']}")
        stats = last["convergence_stats"] or {}  ### <- this function exists to wait until the search converges or reaches its last iteration
        converged = stats.get("gained") == 0 and stats.get("lost") == 0
        if last["status"] == "SUCCESS" and (converged or last["iteration"] >= SEARCH["iterations"]):
            return last
        time.sleep(30)


def download_alignment(gene: str, job_id: str):
    path = MSA_DIR / f"{gene}.sto.gz"
    if path.exists():
        return path
    last = final_iteration(job_id)
    print(f"{gene}: iteration {last['iteration']}, {last['convergence_stats']}")
    requests.post(f"{API}/download/{last['id']}/stockholm", timeout=60).raise_for_status()
    url = None
    while not url:  ### <- this function exists to have EBI build the final alignment file and download it once
        time.sleep(10)
        files = get_json(f"{API}/download/{last['id']}")
        url = next(f["url"] for f in files if f["format"] == "stockholm")
    response = requests.get(url, timeout=600)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def read_blocks(path):
    names, rows = [], []
    with gzip.open(path, "rb") as f:
        for line in f:
            if line.strip() and not line.startswith((b"#", b"//")):
                name, letters = line.split()
                names.append(name)  ### <- this function exists to read the big alignment file one block at a time to save memory
                rows.append(letters)
            elif rows and not line.startswith(b"#"):
                yield names, np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(rows), -1)
                names, rows = [], []


def find_query_row(names: list[bytes], uniprot_id: str) -> tuple[int, int, int]:
    rows = [i for i, name in enumerate(names) if name.startswith(f"{uniprot_id}/".encode())]
    assert len(rows) == 1, "our protein must appear exactly once"  ### <- this function exists to find our protein's row and which residues (start to end) it covers
    start, end = names[rows[0]].split(b"/")[1].split(b"-")
    return rows[0], int(start), int(end)


def read_alignment(path, uniprot_id: str, sequence: str) -> np.ndarray:
    first_names, pieces = None, []
    for names, letters in read_blocks(path):
        first_names = first_names or names
        assert names == first_names, "rows must be in the same order in every block"
        query_row, start, end = find_query_row(names, uniprot_id)
        pieces.append(letters[:, ~np.isin(letters[query_row], GAPS)])
    covered = np.concatenate(pieces, axis=1)  ### <- this function exists to keep only our protein's columns, numbered exactly like UniProt
    assert covered[query_row].tobytes().decode().upper() == sequence[start - 1:end]
    alignment = np.full((len(covered), len(sequence)), ord("-"), dtype=np.uint8)
    alignment[:, start - 1:end] = covered
    return alignment


def filter_rows(alignment: np.ndarray) -> np.ndarray:
    is_residue = np.isin(alignment, np.frombuffer(AMINO_ACIDS.encode(), dtype=np.uint8))
    covered = alignment[is_residue.mean(axis=1) >= MIN_COVERAGE]  ### <- this function exists to drop partial matches and exact duplicate rows
    return np.unique(covered, axis=0)


def column_entropy(alignment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.stack([(alignment == ord(aa)).sum(axis=0) for aa in AMINO_ACIDS])
    depth = counts.sum(axis=0)
    frequency = counts / np.maximum(depth, 1)  ### <- this function exists to compute Shannon entropy in bits (0 = fully conserved), ignoring gaps
    log_frequency = np.log2(frequency, out=np.zeros_like(frequency), where=frequency > 0)
    entropy = -(frequency * log_frequency).sum(axis=0)
    return np.where(depth > 0, entropy, np.nan), depth


def main():
    sequences = load_sequences()
    jobs = submit_jobs(sequences)
    tables, summary = [], []
    for gene, uniprot_id in core_genes().items():
        alignment = read_alignment(download_alignment(gene, jobs[gene]), uniprot_id, sequences[gene])
        kept = filter_rows(alignment)
        entropy, depth = column_entropy(kept)  ### <- this function exists to run the conservation step and save entropy.csv
        tables.append(pd.DataFrame({"gene": gene, "position": range(1, len(entropy) + 1),
                                    "entropy": entropy, "depth": depth}))
        summary.append({"gene": gene, "rows_downloaded": len(alignment), "rows_kept": len(kept),
                        "median_depth": int(np.median(depth)), "min_depth": int(depth.min())})
        print(summary[-1])
    pd.concat(tables).to_csv(PROCESSED_DIR / "entropy.csv", index=False)
    pd.DataFrame(summary).to_csv(RESULTS_DIR / "phase3_msa_depth.csv", index=False)


if __name__ == "__main__":
    main()
