"""Frozen DreaMS embeddings (1024-d per spectrum) via the official dreams.api."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def embed_mgf(mgf_path: Path, checkpoint: str | None = None, batch_size: int = 64) -> np.ndarray:
    """Embed every spectrum in an MGF file, in file order.

    checkpoint=None uses the public DreaMS embedding weights, which dreams.api downloads
    on first use. Those weights saw MoNA spectra that overlap MassSpecGym's test fold,
    so for final numbers point ``checkpoint`` at the data-safe MassSpecGym v1.5 checkpoint
    once it is located (open question in STATUS.md).
    """
    from dreams.api import PreTrainedModel, dreams_embeddings
    from dreams.models.heads.heads import ContrastiveHead

    if checkpoint:
        model = PreTrainedModel.from_ckpt(Path(checkpoint), ContrastiveHead, n_highest_peaks=100)
        embs = dreams_embeddings(str(mgf_path), model_pth=model, batch_size=batch_size)
    else:
        embs = dreams_embeddings(str(mgf_path), batch_size=batch_size)
    return np.asarray(embs, dtype=np.float32)
