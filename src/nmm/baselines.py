"""Controls that answer "is the SAE doing anything a simpler method wouldn't?".

Every control returns a code matrix (n_spectra, n_units) that goes through the same
scoring as the SAE, so all numbers are comparable.

- pca:        top components of the embeddings, each split into a +side and a -side unit
              (so units are non-negative like SAE units and the sign isn't a free choice).
- nmf:        non-negative matrix factorization on [relu(x), relu(-x)].
- random_sae: the same TopK SAE architecture with random weights, never trained.
              Separates "training found structure" from "top-k on any projection works".
- mass_probe: precursor m/z alone, plus one-hot quantile bins of it. If this matches many
              concepts, a unit may be tracking molecule size rather than a substructure.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def _split_sign(z: np.ndarray) -> np.ndarray:
    return np.concatenate([np.maximum(z, 0), np.maximum(-z, 0)], axis=1).astype(np.float32)


def fit_pca(x_train: np.ndarray, n_components: int, seed: int):
    from sklearn.decomposition import PCA

    return PCA(n_components=min(n_components, x_train.shape[1]), random_state=seed).fit(x_train)


def pca_codes(pca, x: np.ndarray) -> np.ndarray:
    return _split_sign(pca.transform(x))


def fit_nmf(x_train: np.ndarray, n_components: int, seed: int, max_iter: int = 300, subsample: int | None = None):
    from sklearn.decomposition import NMF

    rng = np.random.default_rng(seed)
    if subsample and len(x_train) > subsample:
        x_train = x_train[rng.choice(len(x_train), subsample, replace=False)]
    return NMF(n_components=n_components, init="nndsvda", max_iter=max_iter, random_state=seed).fit(_split_sign(x_train))


def nmf_codes(nmf, x: np.ndarray) -> np.ndarray:
    return nmf.transform(_split_sign(x)).astype(np.float32)


def mass_probe_codes(precursor_mz: np.ndarray, bin_edges: np.ndarray) -> sparse.csr_matrix:
    """Column 0 = precursor m/z; columns 1.. = one-hot mass bins (edges fit on train)."""
    b = np.clip(np.searchsorted(bin_edges, precursor_mz, side="right") - 1, 0, len(bin_edges) - 2)
    onehot = sparse.csr_matrix((np.ones(len(b)), (np.arange(len(b)), b)), shape=(len(b), len(bin_edges) - 1))
    return sparse.hstack([sparse.csr_matrix(precursor_mz[:, None]), onehot]).tocsr()


def mass_bin_edges(precursor_mz_train: np.ndarray, n_bins: int) -> np.ndarray:
    return np.unique(np.quantile(precursor_mz_train, np.linspace(0, 1, n_bins + 1)))
