Notebooks are for looking at results, not for producing them. Anything that makes a
number in the report should live in `scripts/` with a config, so it can be re-run.

Suggested notebooks:
- `01_inspect_data.ipynb`: fold sizes, adducts, instruments, concept prevalence.
- `02_unit_gallery.ipynb`: for a matched unit, its top-activating spectra and molecules
  (`nmm.scoring.top_spectra`), drawn with RDKit.
- `03_compare_methods.ipynb`: read every `outputs/*/summary.json` into one table.
