"""Fit the PCA, NMF and precursor-mass controls; write codes_{val,test}.npz per control.

    python scripts/03b_fit_controls.py --config configs/smoke.yaml --only pca mass_probe
"""
import numpy as np
import pandas as pd
from scipy import sparse

from nmm import baselines as B
from nmm.config import cli, processed_dir, resolve_path, save_config
from nmm.data import processed_paths
from nmm.sae import Normalizer

cfg, args = cli(__doc__, lambda ap: ap.add_argument("--only", nargs="*", default=["pca", "nmf", "mass_probe"]))
src = processed_dir(cfg)
c, seed = cfg["controls"], cfg["seed"]
x = {f: np.load(processed_paths(src, f)["emb"]) for f in ("train", "val", "test")}
norm = Normalizer.fit(x["train"])
x = {f: norm(v) for f, v in x.items()}
mz = {f: pd.read_parquet(processed_paths(src, f)["meta"])["precursor_mz"].to_numpy() for f in x}


def save(name, codes):
    out = resolve_path(cfg["paths"]["outputs_dir"]) / f"{name}_{cfg['data'].get('tag', 'full')}"
    out.mkdir(parents=True, exist_ok=True)
    save_config({**cfg, "run_name": out.name, "control": name}, out)
    for f, z in codes.items():
        sparse.save_npz(out / f"codes_{f}.npz", sparse.csr_matrix(z))
    print(f"{name}: {codes['val'].shape[1]} units -> {out}")


if "pca" in args.only:
    pca = B.fit_pca(x["train"], c["pca_components"], seed)
    save("pca", {f: B.pca_codes(pca, x[f]) for f in ("val", "test")})
if "nmf" in args.only:
    nmf = B.fit_nmf(x["train"], c["nmf_components"], seed, subsample=c["nmf_subsample"])
    save("nmf", {f: B.nmf_codes(nmf, x[f]) for f in ("val", "test")})
if "mass_probe" in args.only:
    edges = B.mass_bin_edges(mz["train"], c["mass_bins"])
    save("mass_probe", {f: B.mass_probe_codes(mz[f], edges) for f in ("val", "test")})
