"""MassSpecGym loading, filtering and MGF export.

The TSV on Hugging Face (roman-bushuiev/MassSpecGym) has one row per spectrum, with
peaks stored as comma-separated strings in ``mzs`` / ``intensities`` and the official
split in ``fold`` (train / val / test). Folds are defined by molecule (MCES-based), so
the same molecule never appears in two folds; never re-split.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HF_REPO = "roman-bushuiev/MassSpecGym"
FOLDS = ("train", "val", "test")
META_COLS = [
    "identifier", "smiles", "inchikey", "formula", "precursor_mz", "adduct",
    "instrument_type", "collision_energy", "fold",
]


def download_massspecgym(raw_dir: Path, filename: str = "MassSpecGym.tsv") -> Path:
    """Download one file from data/ in the HF dataset repo (about 260 MB for the TSV)."""
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(repo_id=HF_REPO, filename=f"data/{filename}", repo_type="dataset", local_dir=raw_dir)
    )


def load_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    missing = {"mzs", "intensities", "fold", "smiles", "precursor_mz"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing expected columns: {missing}")
    return df


def filter_spectra(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Apply the filters in cfg['data'] and an optional per-fold subsample (for smoke runs)."""
    d = cfg["data"]
    out = df
    if d.get("adducts"):
        out = out[out["adduct"].isin(d["adducts"])]
    if d.get("instrument_types"):
        out = out[out["instrument_type"].isin(d["instrument_types"])]
    n = d.get("max_spectra_per_fold")
    if n:
        out = pd.concat(
            [g.sample(n=min(n, len(g)), random_state=cfg["seed"]) for _, g in out.groupby("fold")]
        )
    return out.reset_index(drop=True)


def _parse_peaks(mzs: str, intens: str) -> tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(str(mzs).split(","), dtype=float)
    it = np.asarray(str(intens).split(","), dtype=float)
    order = np.argsort(mz)
    return mz[order], it[order]


def write_mgf(df: pd.DataFrame, path: Path) -> None:
    """One MGF per fold. TITLE carries the MassSpecGym identifier so rows can be re-aligned."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in df.itertuples(index=False):
            mz, it = _parse_peaks(row.mzs, row.intensities)
            f.write("BEGIN IONS\n")
            f.write(f"TITLE={row.identifier}\n")
            f.write(f"PEPMASS={row.precursor_mz:.6f}\n")
            f.write("CHARGE=1+\n")
            f.write(f"SPECTRUM_ID={row.identifier}\n")
            for m, i in zip(mz, it):
                f.write(f"{m:.6f} {i:.6g}\n")
            f.write("END IONS\n\n")


def processed_paths(processed_dir: Path, fold: str) -> dict[str, Path]:
    return {
        "mgf": processed_dir / f"{fold}.mgf",
        "meta": processed_dir / f"{fold}_meta.parquet",
        "emb": processed_dir / f"{fold}_dreams.npy",
        "concepts": processed_dir / f"{fold}_concepts.parquet",
    }
