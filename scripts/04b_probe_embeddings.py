"""Linear probe on the raw DreaMS embeddings: an upper bound and a label-alignment check.

Trains one logistic-regression output per concept (a single linear layer, multi-label)
on the train fold, early-stops on val, and reports per-concept AUROC on test. If the
embeddings and concept labels are correctly aligned, many substructures should be
predictable well above 0.5. This says how much concept information is linearly present
in DreaMS at all, which bounds what any single unit can show.

    python scripts/04b_probe_embeddings.py --config configs/default.yaml
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from nmm.config import cli, processed_dir, resolve_path, save_config
from nmm.data import processed_paths
from nmm.sae import Normalizer
from nmm.scoring import select_concepts

cfg, _ = cli(__doc__)
device = "cuda" if torch.cuda.is_available() else "cpu"
src = processed_dir(cfg)
out = resolve_path(cfg["paths"]["outputs_dir"]) / f"probe_{cfg['data'].get('tag', 'full')}"
out.mkdir(parents=True, exist_ok=True)
save_config({**cfg, "run_name": out.name}, out)

s = cfg["scoring"]
conc = {f: pd.read_parquet(processed_paths(src, f)["concepts"]) for f in ("train", "val", "test")}
names, yv, yt, _, _ = select_concepts(conc["val"], conc["test"], s["min_positives"], s.get("min_negatives", 20), s.get("dedupe_jaccard", 1.0))
ytr = conc["train"][names].to_numpy()

x = {f: np.load(processed_paths(src, f)["emb"]) for f in ("train", "val", "test")}
norm = Normalizer.fit(x["train"])
x = {f: torch.from_numpy(norm(v)) for f, v in x.items()}
y = {"train": torch.from_numpy(ytr.astype(np.float32)), "val": torch.from_numpy(yv.astype(np.float32))}

model = nn.Linear(x["train"].shape[1], len(names)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
lossf = nn.BCEWithLogitsLoss()
g = torch.Generator().manual_seed(cfg["seed"])
best, best_state, bad = float("inf"), None, 0
for epoch in range(30):
    model.train()
    perm = torch.randperm(len(x["train"]), generator=g)
    for i in range(0, len(perm), 2048):
        idx = perm[i : i + 2048]
        loss = lossf(model(x["train"][idx].to(device)), y["train"][idx].to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        vl = lossf(model(x["val"].to(device)), y["val"].to(device)).item()
    print(f"epoch {epoch}: val BCE {vl:.4f}")
    if vl < best - 1e-4:
        best, bad, best_state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= 3:
            break
model.load_state_dict(best_state)
with torch.no_grad():
    pt = torch.sigmoid(model(x["test"].to(device))).cpu().numpy()

au = np.array([roc_auc_score(yt[:, j], pt[:, j]) for j in range(len(names))])
table = pd.DataFrame({"concept": names, "probe_auroc_test": au, "n_pos_test": yt.sum(0)}).sort_values("probe_auroc_test", ascending=False)
table.to_csv(out / "probe_auroc.csv", index=False)
summary = {
    "n_concepts": len(names),
    "mean_probe_auroc_test": float(au.mean()),
    "median_probe_auroc_test": float(np.median(au)),
    "concepts_auroc_ge_0.9": int((au >= 0.9).sum()),
}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
print(table.head(10).to_string(index=False))
