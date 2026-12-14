"""MS2LDA 2.0 baseline on the same spectra. Run this in the separate `ms2lda` env.

    conda activate ms2lda
    python scripts/05_run_ms2lda.py --config configs/smoke.yaml

LDA is fit on the train-fold MGF with K = SAE width. Still TODO: turn MS2LDA's per-spectrum
motif proportions for val/test into outputs/ms2lda_<tag>/codes_{val,test}.npz so that
04_score_units.py can score them. Check MS2LDA's output files after the first smoke run,
then fill in `to_codes` below. MS2LDA's first run needs `ms2lda --only-download`
(Spec2Vec models, fingerprint JARs, MotifDB), which is a large download: ask before running it.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # nmm is not installed in this env
from nmm.config import cli, processed_dir, resolve_path, save_config  # noqa: E402

cfg, _ = cli(__doc__)
m = cfg["ms2lda"]
tag = cfg["data"].get("tag", "full")
out = resolve_path(cfg["paths"]["outputs_dir"]) / f"ms2lda_{tag}"
out.mkdir(parents=True, exist_ok=True)
save_config({**cfg, "run_name": out.name}, out)

ms2lda_cfg = {
    "dataset_parameters": {"charge": 1, "name": f"ms2lda_{tag}", "output_folder": str(out)},
    "model_parameters": {"seed": cfg["seed"]},
    "motif_parameter": m["n_motifs"],
}
cfg_path = out / "ms2lda_config.json"
cfg_path.write_text(json.dumps(ms2lda_cfg, indent=1))

cmd = [
    "ms2lda", "--dataset", str(processed_dir(cfg) / "train.mgf"),
    "--n-motifs", str(m["n_motifs"]), "--n-iterations", str(m["n_iterations"]),
    "--output-folder", str(out), "--config", str(cfg_path),
]
print(" ".join(cmd))
subprocess.run(cmd, check=True)


def to_codes(ms2lda_out: Path):
    """TODO after first run: load the fitted model, infer motif proportions for val/test spectra,
    save as codes_{val,test}.npz (rows aligned with data/processed/<tag>/{val,test}_meta.parquet)."""
    raise NotImplementedError
