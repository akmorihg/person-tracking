"""Config loading: configs/methods/*.yaml extends configs/base.yaml."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path: str | Path) -> dict:
    """Load a method config, resolving its `extends:` chain (one level is enough here)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop("extends", None)
    if parent:
        p = Path(parent)
        if not p.is_absolute():
            cand = [Path.cwd() / p, path.parent / p, Path.cwd() / p.name]
            p = next((c for c in cand if c.exists()), p)
        base = load(p)
        cfg = _deep_merge(base, cfg)
    cfg["_method_path"] = str(path)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Resolve a dotted path key (e.g. 'paths.det_cache') against the repo root."""
    node: object = cfg
    for part in key.split("."):
        node = node[part]  # type: ignore[index]
    if not isinstance(node, (str, Path)):
        raise TypeError(f"{key} is not a path: {node!r}")
    p = Path(node)
    return p if p.is_absolute() else Path(cfg["paths"]["root"]) / p


def method_name(cfg: dict) -> str:
    return Path(cfg["_method_path"]).stem


#: Trackers whose association consumes appearance embeddings. Deep OC-SORT always does (its
#: embedder is mandatory); ours can be switched off with `tracker.app: off`. Every caller that
#: decides whether to load the encoder goes through this — the rule used to be copied in three
#: places and only one of them learned about Deep OC-SORT.
EMBEDDING_TRACKERS = ("raocsort", "deepocsort", "boosttrack")


def needs_embeddings(cfg: dict) -> bool:
    tracker = cfg["tracker"]
    name = tracker["name"]
    if name not in EMBEDDING_TRACKERS:
        return False
    if name in ("deepocsort", "boosttrack"):
        return True
    app = tracker.get("app", "off")
    return ("off" if app is False else str(app)) != "off"
