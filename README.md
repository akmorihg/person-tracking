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
| Baselines B1/B2 + V1–V4 on dev | **ran** — see [`experiments/mot17_baselines_v1/`](experiments/mot17_baselines_v1/README.md) |
| B3/B3' (Deep OC-SORT), tuning, held-out, MOT20 arm | Stage 3 |

First real numbers on the dev split (untuned defaults, online, no interpolation):

| method | HOTA | AssA | DetA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| ByteTrack (B1) | 0.581 | 0.613 | 0.554 | 0.669 | 0.752 | 172 |
| OC-SORT (B2) | 0.557 | 0.599 | 0.522 | 0.647 | 0.735 | 158 |
| V1 fixed λ | 0.562 | 0.608 | 0.523 | 0.647 | 0.739 | 149 |
| V3 full | 0.556 | 0.595 | 0.522 | 0.647 | 0.729 | 155 |

Fixed-λ appearance helps OC-SORT slightly; the reliability-scaled variants do not beat it yet at
default hyperparameters. Nothing is tuned, nothing is held out, and four videos cannot support a
significance claim — the next stage is the tuning protocol in `IMPLEMENTATION_PLAN.md` §5.2.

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

## Known limitations

- MOTChallenge submissions are closed (static site, archived leaderboard): all numbers here are
  local evaluations on labeled train sequences.
- Dev is four videos (3,012 frames), held-out three (2,304 frames). No significance claims;
  paired per-video differences only.
- 5-frame recovery windows mean different durations per sequence (14–30 fps).
- The overlap term is a heuristic, not a visibility estimate; an undetected occluder is
  invisible to it, and it penalises the front person as much as the occluded one.
