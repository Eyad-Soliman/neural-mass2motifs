"""Binary chemical "concepts" per molecule, used as ground truth for unit interpretation.

- MACCS keys: 166 predefined substructure keys (e.g. "contains a ring with N", "has C=O").
- RDKit fragment counts (fr_*): ~85 named functional groups (phenol, ester, amide, ...),
  turned into present / absent.
- Chemical classes (optional): a CSV keyed by InChIKey with one 0/1 column per class,
  e.g. NPClassifier pathway or ClassyFire superclass. Not computed here because those
  tools run as external services; add the file and point cfg['concepts']['class_csv'] at it.

Concepts are computed once per unique molecule, then broadcast to its spectra.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _maccs(mol) -> np.ndarray:
    from rdkit.Chem import MACCSkeys

    fp = MACCSkeys.GenMACCSKeys(mol)
    return np.array([fp.GetBit(i) for i in range(1, 167)], dtype=np.uint8)  # bit 0 is unused


def _fragments(mol) -> dict[str, int]:
    from rdkit.Chem import Descriptors

    return {name: int(fn(mol) > 0) for name, fn in Descriptors.descList if name.startswith("fr_")}


def molecule_concepts(smiles: pd.Series, use_maccs: bool = True, use_fragments: bool = True) -> pd.DataFrame:
    """One row per unique SMILES, one 0/1 column per concept."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    rows = {}
    for smi in pd.unique(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        rec = {}
        if use_maccs:
            rec.update({f"MACCS_{i}": int(b) for i, b in enumerate(_maccs(mol), start=1)})
        if use_fragments:
            rec.update(_fragments(mol))
        rows[smi] = rec
    return pd.DataFrame.from_dict(rows, orient="index").astype(np.uint8)


def spectrum_concepts(meta: pd.DataFrame, cfg: dict, cache: dict | None = None) -> pd.DataFrame:
    """Concept matrix aligned row-for-row with ``meta`` (one row per spectrum)."""
    c = cfg["concepts"]
    mol = molecule_concepts(meta["smiles"], c.get("maccs", True), c.get("rdkit_fragments", True))
    out = mol.reindex(meta["smiles"].values).fillna(0).astype(np.uint8).reset_index(drop=True)
    if c.get("class_csv"):
        classes = pd.read_csv(c["class_csv"]).set_index("inchikey")
        cls = classes.reindex(meta["inchikey"].values).fillna(0).astype(np.uint8).reset_index(drop=True)
        out = pd.concat([out, cls.add_prefix("CLASS_")], axis=1)
    return out
