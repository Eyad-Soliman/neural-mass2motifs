"""Train the TopK SAE on train-fold embeddings; save model, history and sparse codes for val/test.

    python scripts/03_train_sae.py --config configs/smoke.yaml
    python scripts/03_train_sae.py --config configs/random_sae.yaml     # untrained control
"""
import json

import numpy as np
import torch
from scipy import sparse

from nmm.config import cli, processed_dir, run_dir, save_config
from nmm.data import processed_paths
from nmm.sae import Normalizer, encode_dataset, save_sae, train_sae

cfg, _ = cli(__doc__)
device = "cuda" if torch.cuda.is_available() else "cpu"
src, out = processed_dir(cfg), run_dir(cfg)
save_config(cfg, out)

x = {f: np.load(processed_paths(src, f)["emb"]) for f in ("train", "val", "test")}
norm = Normalizer.fit(x["train"])
x = {f: norm(v) for f, v in x.items()}

model, history = train_sae(x["train"], x["val"], cfg, device)
save_sae(model, norm, out)
(out / "history.json").write_text(json.dumps(history, indent=1))

for f in ("val", "test"):
    codes = encode_dataset(model, x[f], device)
    sparse.save_npz(out / f"codes_{f}.npz", codes)
    fired = np.asarray((codes > 0).sum(0)).ravel()
    print(f"{f}: codes {codes.shape}, units never active: {(fired == 0).mean():.1%}")
print(f"Saved to {out}")
