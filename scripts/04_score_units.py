"""Score any run's units against the concepts: label on val, confirm on test.

Works for every method because each one writes outputs/<run>/codes_{val,test}.npz.

    python scripts/04_score_units.py --config configs/smoke.yaml --run smoke
    python scripts/04_score_units.py --config configs/smoke.yaml --run pca_smoke
"""
import json

import pandas as pd
from scipy import sparse

from nmm.config import cli, processed_dir, resolve_path
from nmm.data import processed_paths
from nmm.scoring import f1_label_and_confirm, label_and_confirm

cfg, args = cli(__doc__, lambda ap: ap.add_argument("--run", required=True, help="folder name under outputs/"))
src = processed_dir(cfg)
run = resolve_path(cfg["paths"]["outputs_dir"]) / args.run
codes = {f: sparse.load_npz(run / f"codes_{f}.npz").tocsc() for f in ("val", "test")}
conc = {f: pd.read_parquet(processed_paths(src, f)["concepts"]) for f in ("val", "test")}
s = cfg["scoring"]
kw = dict(min_positives=s["min_positives"], min_negatives=s.get("min_negatives", 20), dedupe_jaccard=s.get("dedupe_jaccard", 1.0))

# Primary: InterPLM-style F1 (suits sparse units)
f1_table, f1_summary = f1_label_and_confirm(codes["val"], codes["test"], conc["val"], conc["test"],
                                            f1_threshold=s.get("f1_threshold", 0.5),
                                            mcc_threshold=s.get("mcc_threshold", 0.5), **kw)
f1_table.to_csv(run / "unit_concept_f1.csv", index=False)

# Secondary: AUROC (kept for comparison; near 0.5 for sparse units by construction)
au_table, au_summary = label_and_confirm(codes["val"], codes["test"], conc["val"], conc["test"],
                                         threshold=s["threshold"], **kw)
au_table.to_csv(run / "unit_concept_matches.csv", index=False)

summary = {"run": args.run, "f1": f1_summary, "auroc": au_summary}
(run / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
print(f1_table.head(15).to_string(index=False))
