"""TopK sparse autoencoder (Gao et al. 2024, "Scaling and evaluating sparse autoencoders").

Each spectrum's embedding x (1024-d) is encoded into n_units non-negative activations,
of which exactly k are non-zero; the decoder rebuilds x from those k units. Sparsity is
enforced by the top-k operation itself, so there is no L1 penalty to tune. An auxiliary
top-k loss on "dead" units (AuxK) keeps units from never firing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, n_units: int, k: int, k_aux: int = 256):
        super().__init__()
        self.d_in, self.n_units, self.k, self.k_aux = d_in, n_units, k, k_aux
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, n_units)
        self.decoder = nn.Linear(n_units, d_in, bias=False)
        # Tied init, unit-norm decoder columns (Gao et al.)
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.T)
            self.normalize_decoder()
            self.encoder.bias.zero_()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        w = self.decoder.weight  # (d_in, n_units): one column per unit
        w.div_(w.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x - self.b_pre)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.pre_acts(x)
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, F.relu(vals))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z) + self.b_pre

    def forward(self, x: torch.Tensor):
        pre = self.pre_acts(x)
        vals, idx = pre.topk(self.k, dim=-1)
        z = torch.zeros_like(pre).scatter_(-1, idx, F.relu(vals))
        return self.decode(z), z, pre


def fvu(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """Fraction of variance unexplained (0 = perfect reconstruction, 1 = predicts the mean)."""
    return ((x - x_hat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()


class Normalizer:
    """Center and scale embeddings so the mean squared norm per sample equals d_in.
    Fitted on the train fold only and saved with the model."""

    def __init__(self, mean: np.ndarray, scale: float):
        self.mean, self.scale = mean.astype(np.float32), float(scale)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Normalizer":
        mean = x.mean(0)
        scale = math.sqrt(x.shape[1] / ((x - mean) ** 2).sum(1).mean())
        return cls(mean, scale)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) * self.scale).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "scale": self.scale}


def train_sae(x_train: np.ndarray, x_val: np.ndarray, cfg: dict, device: str, log=print):
    """Train a TopK SAE on normalized embeddings. Returns (model, history)."""
    s = cfg["sae"]
    g = torch.Generator().manual_seed(cfg["seed"])
    model = TopKSAE(x_train.shape[1], s["n_units"], s["k"], s.get("k_aux", 256)).to(device)
    with torch.no_grad():  # init the pre-encoder bias at the data mean (~0 after normalization)
        model.b_pre.copy_(torch.from_numpy(x_train.mean(0)))
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"], betas=(0.9, 0.999), eps=6.25e-10)

    xt = torch.from_numpy(x_train)
    xv = torch.from_numpy(x_val).to(device)
    n, bs = len(xt), s["batch_size"]
    steps_since_fired = torch.zeros(s["n_units"], device=device)
    dead_after = s.get("dead_after_samples", 50_000)
    history, best_val, best_state, bad_epochs = [], float("inf"), None, 0

    for epoch in range(s["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot = {"loss": 0.0, "fvu": 0.0, "aux": 0.0}
        nb = 0
        for i in range(0, n, bs):
            xb = xt[perm[i : i + bs]].to(device, non_blocking=True)
            x_hat, z, pre = model(xb)
            loss_rec = F.mse_loss(x_hat, xb, reduction="sum") / ((xb - xb.mean(0)) ** 2).sum()

            # Dead-unit bookkeeping and AuxK loss
            fired = (z > 0).any(0)
            steps_since_fired += len(xb)
            steps_since_fired[fired] = 0
            dead = steps_since_fired > dead_after
            loss_aux = torch.zeros((), device=device)
            if dead.any() and s.get("aux_coef", 0) > 0:
                k_aux = min(model.k_aux, int(dead.sum()))
                pre_dead = pre.masked_fill(~dead, float("-inf"))
                vals, idx = pre_dead.topk(k_aux, dim=-1)
                z_aux = torch.zeros_like(pre).scatter_(-1, idx, F.relu(vals))
                resid = (xb - x_hat).detach()
                recon_aux = model.decoder(z_aux)
                loss_aux = F.mse_loss(recon_aux, resid, reduction="sum") / ((resid - resid.mean(0)) ** 2).sum().clamp_min(1e-8)
                loss_aux = torch.nan_to_num(loss_aux)

            loss = loss_rec + s.get("aux_coef", 0) * loss_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.normalize_decoder()

            tot["loss"] += loss.item(); tot["fvu"] += loss_rec.item(); tot["aux"] += loss_aux.item(); nb += 1

        model.eval()
        with torch.no_grad():
            val_fvu = float(np.mean([fvu(xv[j : j + 8192], model(xv[j : j + 8192])[0]).item() for j in range(0, len(xv), 8192)]))
        rec = {
            "epoch": epoch, "train_loss": tot["loss"] / nb, "train_fvu": tot["fvu"] / nb,
            "aux_loss": tot["aux"] / nb, "val_fvu": val_fvu, "frac_dead": float(dead.float().mean()),
        }
        history.append(rec)
        log(json.dumps(rec))
        if val_fvu < best_val - 1e-5:
            best_val, bad_epochs = val_fvu, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= s.get("patience", 5):
                log(f"Early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def encode_dataset(model: TopKSAE, x: np.ndarray, device: str, batch_size: int = 8192) -> sparse.csr_matrix:
    """Unit activations for every spectrum, stored sparse (only k non-zeros per row)."""
    model.eval()
    rows = []
    for i in range(0, len(x), batch_size):
        z = model.encode(torch.from_numpy(x[i : i + batch_size]).to(device)).cpu().numpy()
        rows.append(sparse.csr_matrix(z))
    return sparse.vstack(rows).tocsr()


def save_sae(model: TopKSAE, norm: Normalizer, out_dir: Path) -> None:
    torch.save(
        {"state_dict": model.state_dict(), "d_in": model.d_in, "n_units": model.n_units, "k": model.k,
         "k_aux": model.k_aux, "normalizer": norm.to_dict()},
        out_dir / "sae.pt",
    )


def load_sae(path: Path, device: str = "cpu") -> tuple[TopKSAE, Normalizer]:
    ck = torch.load(path, map_location=device)
    model = TopKSAE(ck["d_in"], ck["n_units"], ck["k"], ck["k_aux"]).to(device)
    model.load_state_dict(ck["state_dict"])
    norm = Normalizer(np.asarray(ck["normalizer"]["mean"]), ck["normalizer"]["scale"])
    return model, norm
