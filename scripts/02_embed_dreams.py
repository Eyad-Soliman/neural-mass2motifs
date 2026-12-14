"""Embed each fold's spectra with frozen DreaMS -> data/processed/<tag>/<fold>_dreams.npy

    python scripts/02_embed_dreams.py --config configs/smoke.yaml
"""
import numpy as np
import pandas as pd

from nmm.config import cli, processed_dir
from nmm.data import FOLDS, processed_paths
from nmm.embed import embed_mgf

cfg, _ = cli(__doc__)
out = processed_dir(cfg)
for fold in FOLDS:
    p = processed_paths(out, fold)
    embs = embed_mgf(p["mgf"], cfg["dreams"]["checkpoint"], cfg["dreams"]["batch_size"])
    n_meta = len(pd.read_parquet(p["meta"], columns=["identifier"]))
    if len(embs) != n_meta:
        raise RuntimeError(f"{fold}: {len(embs)} embeddings but {n_meta} spectra; DreaMS dropped some. Re-align by TITLE.")
    np.save(p["emb"], embs)
    print(f"{fold}: {embs.shape} -> {p['emb'].name}")
