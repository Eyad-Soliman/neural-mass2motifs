"""Download MassSpecGym, filter, write one MGF + metadata + concept table per official fold.

    python scripts/01_prepare_data.py --config configs/smoke.yaml
"""
import pandas as pd

from nmm.config import cli, data_dir, processed_dir, save_config
from nmm.concepts import spectrum_concepts
from nmm.data import FOLDS, META_COLS, download_massspecgym, filter_spectra, load_tsv, processed_paths, write_mgf

cfg, _ = cli(__doc__)
raw = data_dir(cfg) / "raw"
tsv = raw / "data" / cfg["data"]["tsv"]
if not tsv.exists():
    tsv = download_massspecgym(raw, cfg["data"]["tsv"])
df = filter_spectra(load_tsv(tsv), cfg)
out = processed_dir(cfg)
print(df["fold"].value_counts().to_string())

for fold in FOLDS:
    sub = df[df["fold"] == fold].reset_index(drop=True)
    p = processed_paths(out, fold)
    write_mgf(sub, p["mgf"])
    sub[[c for c in META_COLS if c in sub.columns]].to_parquet(p["meta"], index=False)
    spectrum_concepts(sub, cfg).to_parquet(p["concepts"], index=False)
    print(f"{fold}: {len(sub):,} spectra, {sub['smiles'].nunique():,} molecules -> {p['mgf'].name}")

# Leakage check: the official folds should not share molecules
keys = {f: set(df.loc[df["fold"] == f, "inchikey"].str[:14]) for f in FOLDS}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    print(f"shared 2D InChIKeys {a}/{b}: {len(keys[a] & keys[b])}")
save_config(cfg, out, "prepare_config.yaml")
