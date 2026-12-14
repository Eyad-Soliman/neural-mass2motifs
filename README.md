# Neural Mass2Motifs

CS166 final project (Tufts, Fall 2026). Can a sparse autoencoder trained on frozen
DreaMS embeddings of MS/MS spectra find units that match real chemical substructures
more specifically, and cover more of them, than the same number of MS2LDA motifs?

Pipeline: MassSpecGym spectra -> frozen DreaMS (1024-d) -> TopK SAE (4,096 units, k = 32)
-> each unit scored by AUROC against RDKit concepts (MACCS keys, functional groups,
optional classes), labelled on the val fold and confirmed on the test fold.
Baseline: MS2LDA 2.0 with K = 4,096. Controls: PCA, NMF, random-init SAE, precursor-mass probe.

## Layout

```
configs/            YAML configs; default.yaml = main run, smoke.yaml = tiny laptop run
src/nmm/            the package (pip install -e .)
  config.py         config loading, --set overrides, seeding, run folders
  data.py           MassSpecGym download, filtering, MGF export
  embed.py          DreaMS embeddings via dreams.api
  sae.py            TopK SAE + training loop
  concepts.py       RDKit concept labels per spectrum
  scoring.py        unit-concept scoring: F1/MCC (InterPLM-style) and AUROC, label on val / confirm on test
  baselines.py      PCA, NMF, mass probe controls
scripts/            numbered pipeline steps (each takes --config and --set)
  slurm/            sbatch files for the Tufts HPC
notebooks/          for looking at results only
tests/              fast CPU tests: pytest -q
data/  outputs/  external/   (gitignored: datasets, run outputs, cloned repos)
```

## Setup (Windows laptop or HPC)

Two conda environments, because DreaMS pins numpy 1.25 and MS2LDA pins numpy 1.26.

```bash
# Main env (DreaMS + everything except MS2LDA)
conda env create -f environment.yml
conda activate nmm
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121   # CUDA build first
git clone https://github.com/pluskal-lab/DreaMS.git external/DreaMS
pip install -e external/DreaMS          # pulls DreaMS's pinned deps incl. rdkit, sklearn
pip install -e ".[dev]"
python -m pytest tests                  # fast CPU tests

# Baseline env (only for scripts/05_run_ms2lda.py)
conda env create -f environment-ms2lda.yml
```

## Running

```bash
python scripts/01_prepare_data.py   --config configs/smoke.yaml   # downloads MassSpecGym.tsv (~260 MB) once
python scripts/02_embed_dreams.py   --config configs/smoke.yaml   # downloads DreaMS weights once
python scripts/03_train_sae.py      --config configs/smoke.yaml
python scripts/03b_fit_controls.py  --config configs/smoke.yaml
python scripts/04_score_units.py    --config configs/smoke.yaml --run smoke
python scripts/04_score_units.py    --config configs/smoke.yaml --run pca_smoke
python scripts/04b_probe_embeddings.py --config configs/smoke.yaml        # linear-probe upper bound
```

Scoring writes, per run, `unit_concept_f1.csv` (primary: precision, recall, F1 and MCC
of each concept's best unit, picked on val and measured on test), `unit_concept_matches.csv`
(AUROC, kept for comparison) and `summary.json`. AUROC is near 0.5 for sparse units by
construction, so it is not the main criterion; MCC > 0.5 on val and test is.

For the full run use `configs/default.yaml`. On an RTX 4050 Laptop GPU (6 GB) DreaMS embedding
of all ~195k spectra took about 3 hours and SAE training a few minutes. Heavy steps can also
go to the cluster:
`sbatch scripts/slurm/embed.sbatch`, `sbatch scripts/slurm/train_sae.sbatch`,
`sbatch scripts/slurm/sae_sweep_array.sbatch`, `sbatch scripts/slurm/ms2lda.sbatch`.

## Reproducibility convention

- One `seed` per config drives Python, NumPy and PyTorch (`nmm.config.set_seed`).
- Override from the CLI instead of editing files: `--set sae.k=64 seed=1 run_name=k64_s1`.
- Each run writes to `outputs/<run_name>/` with its resolved `config.yaml` (and git commit),
  `history.json`, `codes_{val,test}.npz`, `summary.json` and `unit_concept_matches.csv`.
- Only MassSpecGym's official folds are used. They are split by molecule;
  `01_prepare_data.py` prints a check that no InChIKey is shared across folds.

## Known caveats

- The public DreaMS weights saw MoNA spectra that overlap MassSpecGym's test fold. Final
  numbers should use the data-safe checkpoint (set `dreams.checkpoint`), still to locate.
- The scoring criterion changed after the first full run: the proposal's AUROC >= 0.9 cannot
  be reached by sparse units, so units are now judged by F1 and MCC (see `src/nmm/scoring.py`).
- `05_run_ms2lda.py` launches MS2LDA but the step that converts its output to
  `codes_{val,test}.npz` is a TODO until the first run shows MS2LDA's output format.
- SLURM module and partition names are placeholders (`TODO` in `scripts/slurm/`).
