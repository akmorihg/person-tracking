"""Derive the component-isolation configs from one reference configuration.

Reviewer point: V1-V4 were each tuned separately, so they differ in weights *and* thresholds,
which means a difference between them is a difference between tuned configurations, not evidence
about a component. These configs hold everything fixed and change exactly one thing:

    component_motion   lam = 0            (no appearance weight at all)
    component_conf     reliability=conf   (r_j = s_j instead of s_j * (1 - max IoU))
    component_full     the reference      (overlap reliability + selective memory)
    component_always   update=always      (memory updated even when r_j < tau)

Generated from configs/frozen/v3_full_shared.yaml so they cannot drift from what was frozen.

    python tools/make_component_configs.py [--reference configs/frozen/v3_full_shared.yaml]
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

CHANGES = {
    "component_motion": {"lam": 0.0},
    "component_conf": {"reliability": "conf"},
    "component_full": {},
    "component_always": {"update": "always"},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="configs/frozen/v3_full_shared.yaml")
    ap.add_argument("--out", default="configs/component")
    args = ap.parse_args()

    ref_path = Path(args.reference)
    ref = yaml.safe_load(ref_path.read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for name, change in CHANGES.items():
        cfg = copy.deepcopy(ref)
        cfg["tracker"].update(change)
        header = (
            "# Component study: derived from " + str(ref_path) + " with "
            + (str(change) if change else "no change (reference)") + ".\n"
            + "# Every other setting, including lam/tau/alpha/gates, is identical across "
            + "these four files.\n"
        )
        (out / f"{name}.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))

        # prove the files differ only where intended
        diff = {k: (ref["tracker"].get(k), v) for k, v in change.items()
                if ref["tracker"].get(k) != v}
        extra = {k for k in set(ref["tracker"]) | set(cfg["tracker"])
                 if ref["tracker"].get(k) != cfg["tracker"].get(k)} - set(change)
        if extra:
            raise SystemExit(f"{name}: unexpected extra differences {extra}")
        print(f"{name:18s} changed={list(change) or 'none'} diff={diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
