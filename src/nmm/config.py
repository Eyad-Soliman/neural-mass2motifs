"""Config convention.

Every script takes ``--config <yaml>`` plus optional ``--set key.sub=value`` overrides.
A YAML file can inherit from another with a top-level ``base: other.yaml`` key.

Each run:
  1. calls ``set_seed(cfg["seed"])`` before anything random happens,
  2. writes into ``outputs/<run_name>/``,
  3. saves the fully resolved config there as ``config.yaml`` (plus the git commit if any),
so any number in the report can be traced to the exact config and seed that made it.
"""
from __future__ import annotations

import argparse
import copy
import os
import random
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        parent = (path.parent / cfg.pop("base")).resolve()
        cfg = _deep_merge(_load_yaml(parent), cfg)
    return cfg


def _apply_override(cfg: dict, item: str) -> None:
    key, _, raw = item.partition("=")
    if not _:
        raise ValueError(f"Override must look like key.sub=value, got {item!r}")
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(raw)  # "64" -> 64, "true" -> True, "null" -> None


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = (Path.cwd() / path) if (Path.cwd() / path).exists() else PROJECT_ROOT / path
    cfg = _load_yaml(path)
    for item in overrides or []:
        _apply_override(cfg, item)
    cfg.setdefault("seed", 0)
    cfg.setdefault("run_name", path.stem)
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Relative paths in configs are relative to the project root."""
    p = Path(os.path.expandvars(str(p)))
    return p if p.is_absolute() else PROJECT_ROOT / p


def data_dir(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["data_dir"])


def run_dir(cfg: dict, create: bool = True) -> Path:
    d = resolve_path(cfg["paths"]["outputs_dir"]) / cfg["run_name"]
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def save_config(cfg: dict, out_dir: Path, name: str = "config.yaml") -> Path:
    meta = {"_saved_at": datetime.now().isoformat(timespec="seconds"), "_git_commit": _git_commit()}
    out = out_dir / name
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, **meta}, f, sort_keys=False)
    return out


def cli(description: str, extra_args=None) -> tuple[dict, argparse.Namespace]:
    """Standard argument parsing for every script in scripts/."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    if extra_args:
        extra_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    return cfg, args


def processed_dir(cfg: dict) -> Path:
    d = data_dir(cfg) / "processed" / cfg["data"].get("tag", "full")
    d.mkdir(parents=True, exist_ok=True)
    return d
