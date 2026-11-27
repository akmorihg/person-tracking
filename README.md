# Occlusion-aware person detection and tracking

CSCI 585 project: adaptive motion–appearance association for online multi-object tracking,
evaluated on MOT17 and MOT20.

**Research question.** Can adapting the motion–appearance association to per-observation
reliability reduce identity switches during partial occlusion at a practical computational cost?

Design and protocol: [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md).
Proposal and slides: `proposal.pdf`, `project_presentation.pdf`.

---

## Status

| Piece | State |
|---|---|
| Repo scaffold, configs, splits | written |
| `pt.reliability` (reliability, fused cost, gated assignment, appearance memory) | **unit-tested** (32 tests) |
| `pt.trackers.RAOCSort` | **verified bit-identical to upstream OC-SORT** when appearance is off, and when `lam=0` with the gate open |
| `pt.evaluate` (TrackEval wrapper) | **verified on synthetic GT**: perfect tracker → HOTA 100 / DetA 100 / IDF1 100; id-shuffled tracker → DetA 99.5, AssA 10.2, IDF1 23.6 |
| `pt.occlusion_events` (visibility-event protocol) | **unit-tested** on synthetic sequences with scripted occlusions |
| `scripts/verify_data.py` (dataset audit) | **passes** on MOT17 (7/7) and MOT20 (4/4) sequences against published frame counts, resolutions and box counts |
| `pt.detect_yolox` | **ran**: dev detections cached with `yolo_x_mot20` at 800×1440, 88,730 boxes, visible-person recall 0.977 |
| `pt.embed_osnet` | **ran**: 512-D embeddings aligned row-for-row with the detections |
| Baselines B1/B2 + V1–V4 on dev | **ran** — [`experiments/mot17_baselines_v1/`](experiments/mot17_baselines_v1/README.md) |
| Equal-budget tuning + frozen configs | **done**, tag `frozen-v1`, `configs/frozen/` |
| Held-out MOT17 (10/11/13) and MOT20 arm | **done**, frozen configs, [`report/REPORT.md`](report/REPORT.md) |
| Occlusion events, runtime, report | **done** (dev + held-out tables, FPS, 5 figures, 4 clips) |
| B3/B3' Deep OC-SORT | **not implemented** — the closest prior work is not measured here |

### Results (frozen configs, lifecycle pinned to OC-SORT's for V1–V4)

Held-out MOT17-10/11/13:

| method | HOTA | AssA | DetA | IDF1 | IDSW |
|---|---|---|---|---|---|
| V3 full | **51.4** | **53.2** | 50.4 | **62.8** | 292 |
| ByteTrack | 50.7 | 51.0 | 51.3 | 62.7 | 216 |
| V4 conf-only | 50.4 | 51.3 | 50.3 | 61.5 | 335 |
| OC-SORT | 49.7 | 50.1 | 50.3 | 60.3 | 364 |
| V1 fixed λ | 49.3 | 48.7 | 50.5 | 59.9 | 296 |
| V2 adaptive+always | 48.6 | 47.5 | 50.5 | 59.1 | 353 |

MOT20 dense crowds: V3 59.8 HOTA / 2,794 IDSW vs OC-SORT 59.4 / 2,985; ByteTrack 60.7 / 2,046.

V3 beats OC-SORT on both arms and beats its own confidence-only ablation (V4) by ~1 HOTA point, with
DetA identical to within 0.002 across the controlled variants — the differences are in association.
The effect is small, the splits are three and four videos, and no significance claim is made.

### External trackers, on the same detections

| method | held-out HOTA | MOT20 HOTA | held-out IDSW | MOT20 IDSW |
|---|---|---|---|---|
| **BoostTrack** (shared encoder, ECC off) | **53.6** | **62.6** | **243** | **2,404** |
| Hybrid-SORT (training-free) | 51.6 | 58.0 | 336 | 3,521 |
| **V3 full (ours)** | 51.4 | 59.8 | 292 | 2,794 |
| Deep OC-SORT (shared encoder, CMC off) | 49.9 | 59.1 | 312 | 3,136 |
| OC-SORT | 49.7 | 59.4 | 364 | 2,985 |

BoostTrack wins on both splits: +2.2 HOTA on the three held-out videos, +2.8 on MOT20. On the dev
split it ties V3 exactly (58.7 vs 58.7) — V3's configuration was selected there, which is why the
dev ranking does not survive on unseen sequences. Everything above ran on our cached YOLOX detections
and our OSNet embeddings; BoostTrack and Deep OC-SORT had their MOT-trained ReID weights and their
camera-motion compensation swapped out, so both run below their published numbers (65.4 / 63.0).

**CATrack cannot be run on this task**: `aaxxron/CATrack` is MATLAB correlation-filter code for
single-object tracking in low-light Hawk-Eye footage with its own 41-sequence benchmark, and reports
no MOT17/MOT20 number. The archived MOTChallenge leaderboard tops out at MOT17 SPAM 67.54 and MOT20
TIFTrack 67.47 — private-detector test-server scores with no released code; the only top-five entry
with a repository is TrackTrack (67.13), and its `weights/` directories contain a placeholder named
`empty`, so running it means training, not inference. Snapshot and sha256 in
`report/data/leaderboard_*.json`.

### Component isolation (same configuration, one thing changed)

V1–V4 were each tuned separately, so a gap between them mixes the association rule with tuned
weights. These runs hold the frozen V3 configuration fixed and switch one component
(`tools/make_component_configs.py`):

| configuration | held-out HOTA | MOT20 HOTA | held-out IDSW | MOT20 IDSW |
|---|---|---|---|---|
| motion (λ=0) | 48.3 | 57.6 | 378 | 3,822 |
| conf (`r_j = s_j`) | 50.8 | 58.7 | 307 | 2,895 |
| **full** (overlap + selective) | **51.4** | **59.8** | 292 | 2,794 |
| always-update | 51.5 | 59.6 | 297 | 2,811 |

What this supports, and what it does not:

- **Appearance helps**: +3.1 HOTA (held-out) and +2.2 (MOT20) over the motion-only version of the
  same code path — the largest effect in the study.
- **The overlap term adds information beyond confidence**: +0.6 held-out, +1.1 MOT20, with fewer
  ID switches on both (307→292, 2,895→2,794). Small but consistent in sign.
- **Selective memory is not supported by this data**: full vs always-update is +0.1 held-out and
  −0.2 MOT20 on HOTA, i.e. a wash, and IDSW moves in both directions across splits. The selective
  rule should be reported as untested-by-this-data, not as a contribution.

Run `make test` and `make harness-check` to reproduce the three verified rows above.

---

## Detector protocol (decision A₁)

The slides named `bytetrack_x_mot17.pth.tar`, which was trained on *CrowdHuman, MOT17,
Cityperson, ETHZ* — it has seen MOT17 train, including the held-out videos 10/11/13. So the
two arms swap detectors instead:

| Arm | Detector | Its training data | Exposure |
|---|---|---|---|
| MOT17 (dev 02/04/05/09, held-out 10/11/13) | `yolo_x_mot20.pth.tar` | CrowdHuman + MOT20 train | none on MOT17 |
| MOT20 (labeled 01/02/03/05) | `yolo_x_mot17.pth.tar` | CrowdHuman + MOT17 + Cityperson + ETHZ | none on MOT20 |

Every tracker inside an arm consumes the *same* cached detections, so the association
comparison is controlled. Absolute DetA/HOTA numbers are not comparable with published
MOTChallenge results, which used different checkpoints; they are local evaluations.

The shared appearance encoder is `osnet_ain_x1_0` with the MSMT17 (+Duke/CUHK) weights
Deep-OC-SORT ships (`osnet_ain_ms_d_c.pth.tar`): no MOT data. Deep-OC-SORT's *own* released
ReID models (`mot17_sbs_S50.pth`, `mot20_sbs_S50.pth`) were trained on the MOT sequences they
are evaluated on, which is why B3 (as released) is reported separately from B3' (shared encoder).

---

## Quickstart

```bash
# 0. environment (no GPU packages) and pinned third-party code
./scripts/setup_env.sh              # add --torch for detection/embedding
make test                           # 32 tests, no dataset needed
make harness-check                  # proves TrackEval scoring on synthetic GT

# 1. data (~11 GB download, ~8 GB after extracting one MOT17 variant)
./scripts/download_data.sh
.venv/bin/python scripts/verify_data.py --root data

# 2. weights (gitignored; the script records their SHA-256)
./scripts/download_weights.sh

# 3. cache detections and embeddings once, then reuse for every tracker
.venv/bin/python -m pt.detect_yolox --split mot17_dev \
    --weights checkpoints/yolo_x_mot20.pth.tar --out data/cache/dets/yolo_x_mot20
.venv/bin/python -m pt.embed_osnet --split mot17_dev \
    --dets data/cache/dets/yolo_x_mot20 --weights checkpoints/osnet_ain_ms_d_c.pth.tar \
    --out data/cache/emb/osnet_ain_ms_d_c

# 4. run a method and score it
.venv/bin/python -m pt.track --method configs/methods/b2_ocsort.yaml --split mot17_dev
.venv/bin/python -m pt.evaluate --method b2_ocsort --split mot17_dev   # (Stage 3 CLI)
```

---

## Layout

```
configs/base.yaml            defaults; paths, detector ids, tracker knobs
configs/methods/*.yaml       B1, B2, B3, B3', V1..V4 (each extends base.yaml)
splits/                      mot17_dev, mot17_heldout, mot20_train
scripts/                     setup_env, fetch_third_party, download_data, download_weights, verify_data
src/pt/
  reliability.py             r_j, fused cost, gated Hungarian, appearance memory
  trackers/raocsort.py       proposed tracker (subclass of OC-SORT, first stage replaced)
  trackers/_ocsort_ref.py    single import point for the pinned upstream code
  trackers/bytetrack.py      B1 adapter
  io_mot.py                  seqinfo, GT, detection/embedding cache, result files
  evaluate.py                TrackEval wrapper (symlinked tree, in-process metrics)
  occlusion_events.py        visibility-event protocol
  track.py, detect_yolox.py, embed_osnet.py
  live.py                    no-cache path for one video (decode → detect → embed → track → draw)
  telegram_bot.py            the demo bot (long polling, 20 MB limit, progress edits)
  synthetic.py               MOT17-shaped fixtures for tests only
tests/                       32 tests; no dataset required
tools/harness_selfcheck.py   end-to-end TrackEval check on synthetic GT
```

### What is not in git, and how to regenerate it

| Path | Why not | Regenerate with |
|---|---|---|
| `data/` | 11 GB download | `scripts/download_data.sh` (verifies sizes, records `data/raw/MANIFEST.sha256`) |
| `third_party/` | pinned clones, 300 MB | `scripts/fetch_third_party.sh` (SHAs in `scripts/pins.env`) |
| `checkpoints/` | model weights | `scripts/download_weights.sh` (records `checkpoints/MANIFEST.sha256`) |
| `results/`, `data/cache/` | regenerable outputs | the commands above |

The scripts are the record of provenance: pinned SHAs, download sizes and digests, detector
and encoder metadata sidecars next to every `.npy`, and `run.json` per tracker run.

---

## Method under test

For detection *j* in a frame: `r_j = s_j · (1 − max_{k≠j} IoU(b_j, b_k))`, zero when it is
alone. The first (high-score) association cost is
`c = (1 − λ r_j) c_mot + λ r_j c_app`, with `c_mot = 1 − (IoU + OCM)/(1 + inertia)` and
`c_app = ½(1 − cos)`; motion-gated Hungarian on that cost; appearance memory updated by a
normalised EMA only when `r_j ≥ τ`. The BYTE low-score stage and the OCR recovery stage stay
unchanged and do not touch memory.

Variants (see `configs/methods/`): V1 fixed λ, V2 adaptive + always-update, V3 full
(selective updates), V4 confidence-only reliability.

---

## Live demo bot (Telegram)

`@cv_person_track_bot` takes a video and returns it with tracked person boxes and persistent ids,
using the frozen V3 configuration and the same tracker the report measures — only detections and
embeddings are computed on the fly instead of read from a cache.

```bash
cp .env.example .env                       # BotFather token in .env (gitignored)
sudo ./scripts/setup_docker.sh             # once: docker group + NVIDIA container toolkit
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose logs -f
```

`docker compose up -d --build` alone runs it on CPU (works anywhere, ~1–2 FPS); the GPU override
adds the NVIDIA device reservation and sets `BOT_DEVICE=cuda`. `third_party/` and `checkpoints/`
are mounted read-only — the image stays small and the pins and weights stay on the host. The
entrypoint refuses to start, with a message naming the missing mount, if either is absent.

**One poller at a time.** Telegram allows a single `getUpdates` consumer; if the venv version
(`python -m pt.telegram_bot`) is still running while the container starts, both see
`409 Conflict`. Stop the host process before bringing the container up.

**Verifying an image without sending a video** — `make bot-selftest` runs the tracker on a synthetic
clip inside the container and prints the resolved paths, the device and the throughput. It exists
because the first image failed after deploy: the package installs into site-packages, so the old
`Path(__file__).parents[2]` pointed at `/usr/local/lib/python3.11` instead of `/app`, and
`import yolox` died with `ModuleNotFoundError`. Paths now resolve through `pt.paths.repo_root()`
(`$PT_ROOT` first, then the nearest ancestor holding `third_party/` and `configs/`), and the image
sets `PT_ROOT=/app`.

- **Limits**: Telegram lets a bot download at most 20 MB, so bigger files are refused with an
  explanation; `BOT_MAX_SECONDS` (default 30) cuts long clips and the reply says so.
- **Speed**: 1080p is resized to 1280 px on the long side, ~5–9 FPS end to end on the 4070 Ti, so a
  20 s clip answers in about 1–2 minutes. The bot posts progress and keeps the chat "uploading".
- **Config**: `BOT_METHOD`, `BOT_MAX_SECONDS`, `BOT_MAX_SIDE`, weights paths — all overridable in `.env`.
- **Tests**: `tests/test_live.py` (video in → video out with a stubbed detector) and
  `tests/test_telegram_bot.py` (message handling against a fake API); no network needed.

The token is read from `TELEGRAM_BOT_TOKEN` only, injected through `env_file: .env`; it is not baked
into the image (`.dockerignore` excludes `.env` and the build context never sees it). `.env` is
gitignored — the token is never in git, never printed, and never included in an error message. If
this token has been shared anywhere else, revoke it with BotFather and write the new one to `.env`.

## Known limitations

- MOTChallenge submissions are closed (static site, archived leaderboard): all numbers here are
  local evaluations on labeled train sequences.
- Dev is four videos (3,012 frames), held-out three (2,304 frames). No significance claims;
  paired per-video differences only.
- 5-frame recovery windows mean different durations per sequence (14–30 fps).
- The overlap term is a heuristic, not a visibility estimate; an undetected occluder is
  invisible to it, and it penalises the front person as much as the occluded one.

## Final report

`paper/main.pdf` — the CSCI 585 report (source `paper/main.tex`, tables and figures regenerated from
the result CSVs by `paper/build.sh`). `paper/project_pipeline.ipynb` documents the pipeline stage by
stage with third-party code marked.
