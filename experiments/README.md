# experiments/

One folder per run set, `experiments/<name>_v1/`, each with:

- `README.md` — protocol: split, detector id, encoder id, frozen config, what question it answers
- `config.yaml` — the exact config used (copy of `configs/methods/<method>.yaml` after freeze)
- `results.csv` — the table produced by `python -m pt.evaluate --out ...`
- `log.txt` — stdout of `pt.track` + `pt.evaluate`, plus `git rev-parse HEAD` and the
  checkpoint digests from `checkpoints/MANIFEST.sha256`

Naming: `mot17_baselines_v1`, `mot17_ablations_v1`, `mot20_transfer_v1`, `tuning_v1`.
A changed protocol starts a new version rather than editing the old folder, so the previous
table stays comparable.

Everything else (result txt files, caches, videos) stays out of git; only the four files
above are committed.
