# Implementation Plan — Occlusion-Aware Person Detection and Tracking

Sources: `proposal.pdf` (2 pp.) and `project_presentation.pdf` (6 slides), CSCI 585, Kalabayev / Suleimenova / Sakenov.
This plan turns the four presentation stages (Reproduce → Implement → Compare → Report) into tasks with exit criteria.
Items marked **[verify]** come from memory, not from the two PDFs or a checked source.

---

## 0. Progress (as of 2026-11-17)

Legend: **[x]** done and verified by a run or a test · **[~]** done in part · **[ ]** not started.
Evidence lives in the repo, not in this document: `README.md` (status table),
`experiments/mot17_baselines_v1/` (protocol + numbers), `data/reports/data_audit.md`.

| Stage | State | What proves it |
|---|---|---|
| §1 detector / leakage | **decided: A₁** | both checkpoints fetched, sha256 recorded, arms swapped |
| 3.1 environment + data | **[x]** | 5 repos pinned, torch 2.5.1+cu121 on the 4070 Ti; 11/11 sequences pass the audit |
| 3.2 detection cache | **[~]** | dev cached (88,730 boxes); MOT20 arm not yet run |
| 3.3 evaluation harness | **[x]** | synthetic self-check: oracle HOTA 100, shuffled DetA 99.5 / AssA 10.2 |
| 3.4 baselines | **[~]** | B1 and B2 run on dev; Deep OC-SORT equivalence not done |
| 4.1 appearance pipeline | **[x]** | 3,012 chained crops → 512-D, row-aligned, norms = 1 |
| 4.2/4.3 method + memory | **[x]** | 32 tests; parity with OC-SORT verified; variants V1–V4 run |
| 4.4 implementation route | **[x]** | `app=off` is bit-identical to upstream OC-SORT |
| 5.2 tuning | **[ ]** | nothing tuned; every number below uses `configs/base.yaml` defaults |
| 5.3 held-out / MOT20 | **[ ]** | not run; no config frozen yet |
| 5.4 occlusion events | **[~]** | protocol implemented and run on dev (numbers in §5.4) |
| 5.5 runtime, §6 report | **[ ]** | not started |

**First real numbers** (dev 02/04/05/09 = 3,012 frames, A₁ detector at 800×1440, online, no
interpolation, untuned defaults; full table in `experiments/mot17_baselines_v1/README.md`):

| method | HOTA | AssA | DetA | IDF1 | IDSW |
|---|---|---|---|---|---|
| B1 ByteTrack | 0.581 | 0.613 | 0.554 | 0.752 | 172 |
| B2 OC-SORT | 0.557 | 0.599 | 0.522 | 0.735 | 158 |
| V1 fixed λ | 0.562 | 0.608 | 0.523 | 0.739 | 149 |
| V2 adaptive, always | 0.554 | 0.592 | 0.522 | 0.727 | 158 |
| V3 full | 0.556 | 0.595 | 0.522 | 0.729 | 155 |
| V4 conf-only | 0.554 | 0.592 | 0.523 | 0.728 | 160 |

Read it as a description of four videos, not a test: fixed-λ appearance is slightly ahead of
OC-SORT, the reliability-scaled variants are not, and nothing is tuned yet.

---

## 0.1 Scope

| Item | Value (from proposal/slides) |
|---|---|
| Task | Online single-camera person MOT: current and past frames only |
| Output | Person boxes plus persistent anonymous IDs; annotated video with trajectories |
| Detector | YOLOX-X, input `(1, 3, 800, 1440)`, cached once and shared by every tracker |
| Base tracker | OC-SORT (`github.com/noahcao/OC_SORT`), **offline interpolation disabled** |
| Appearance | OSNet x1.0, frozen, MSMT17 weights, 256×128 crops, 512-D |
| Data | MOT17 train (dev 02/04/05/09, held-out 10/11/13); MOT20 labeled train for transfer |
| Primary metric | HOTA (TrackEval); also IDF1, IDSW, AssA, DetA, MOTA, end-to-end FPS |
| Claim | Overlap-aware reliability plus selective memory updates vs. confidence-only adaptation. Adaptive association itself is not claimed as new. |

---

## 1. Blocking issue: the detector checkpoint has seen the held-out videos

> **Resolved 2026-11-17: option A₁ taken.** `yolo_x_mot20.pth.tar` (sha256 `021d7bc4…de64`) is
> the MOT17 arm, `yolo_x_mot17.pth.tar` (sha256 `e3945f35…cfba`) the MOT20 arm; input size fixed
> at 800×1440 for both. The tables below are kept as the record of why.

The slides name `bytetrack_x_mot17.pth.tar`. The ByteTrack README (checked 2026-11-17) says:

- `bytetrack_x_mot17`: *"Train on CrowdHuman, MOT17, Cityperson and ETHZ"*. It saw all of MOT17 train, **including 10, 11 and 13**.
- `bytetrack_ablation`: *"Train on CrowdHuman and MOT17 half train"*. It saw the first half of **every** sequence, including 10, 11 and 13.
- `bytetrack_x_mot20`: *"Train on CrowdHuman and MOT20"*. **No MOT17 exposure.**
- `yolox_x_ch.py` + `tools/convert_crowdhuman_to_coco.py` exist in the repo: a CrowdHuman-only training recipe (trains on `ch_all`, validates on MOT17 half-val).

So `bytetrack_x_mot17` leaks into all held-out videos of the MOT17 arm. Options:

| Option | Detector | Leakage | Compute on one 4070 Ti | What you can claim |
|---|---|---|---|---|
| **A₁ (recommended)** | MOT17 arm: `bytetrack_x_mot20` (CrowdHuman + MOT20 train). MOT20 arm: `bytetrack_x_mot17` (CrowdHuman + MOT17 + Cityperson + ETHZ) | **Zero in both arms** — each arm's detector never saw that arm's videos | Downloads only | Clean held-out results, no training |
| A₂ | Fine-tune COCO YOLOX-X on CrowdHuman only (`yolox_x_ch.py`) | Zero | ~15–40 h GPU to reach a 30-epoch equivalent; the shipped recipe is 80 epochs at batch 48 on 8 GPUs | Clean, one detector everywhere |
| B | COCO-pretrained YOLOX-X, person class | Zero | Inference only | Clean; weakest detections, so most missed detections where the method must act |
| C | `bytetrack_ablation` with the half-video split used in the literature | Same videos in tune and test | Inference only | Comparable with the literature; not a sequence-level hold-out |
| D | `bytetrack_x_mot17` as planned | Full leakage into 10/11/13 | Inference only | Association comparison only; detections optimistic, so label it "detector trained on eval videos" |

Why not A as written (train on CrowdHuman + the four dev videos): the dev videos carry 3,012 frames / 78,380 boxes, and CrowdHuman is ~15k dense-crowd images, so the MOT frames barely move the mixture. You would pay 40–80 GPU-hours for the 80-epoch recipe — YOLOX-X runs ~793 GFLOPs/image forward at 800×1440, which on 11.4 GiB of usable VRAM allows batch 2–4, and 8 vCPU / 15 GiB RAM bottleneck the mosaic dataloader — to buy "one detector instead of two". A₁ buys the same zero leakage for a download.

None of these checkpoints was trained on MOT20 except `bytetrack_x_mot20`, which is why the arms swap detectors. Run the same audit on Deep OC-SORT's ReID weights if you use them; they may come from MOT17/MOT20 train **[verify]**. The controlled comparison in §5 avoids this by giving every appearance-based tracker the same OSNet-MSMT17 encoder.

### 1.1 Hardware (measured on this host, 2026-11-17)

| Resource | Value | Consequence |
|---|---|---|
| GPU | 1× RTX 4070 Ti, compute capability 8.9, driver 595.99 | FP16/BF16 fine, no FP8 |
| VRAM | 11,876 MiB total, 11,673 MiB allocatable (verified by CUDA allocation probe) | YOLOX-X batch 2–4 at 800×1440, est. |
| CPU / RAM | 8 vCPU / 15 GiB | Mosaic dataloader will be the bottleneck; use ≤6 workers |
| Disk | 32 GB free | MOT17 + MOT20 ≈ 10.5 GB compressed, ~14 GB extracted; delete archives, keep one variant per video |
| Software | no torch, no CUDA toolkit, no Docker | Environment build is task 3.1 |

### 1.2 Benchmark access

The MOTChallenge site states the submission application is closed ("static replacement… submission and evaluation closed", archived leaderboard). All numbers in this project are local evaluations on labeled train videos; there is no official test score to obtain.


---

## 2. Repository layout

```
person-tracking/
├── README.md                  # setup, commands, protocol summary
├── IMPLEMENTATION_PLAN.md
├── env/                       # environment.yml / requirements.lock, CUDA + torch versions
├── third_party/               # git submodules, pinned commits
│   ├── OC_SORT/
│   ├── ByteTrack/
│   ├── Deep-OC-SORT/
│   ├── deep-person-reid/      # torchreid, OSNet
│   └── TrackEval/
├── data/                      # not committed
│   ├── MOT17/  MOT20/
│   └── cache/
│       ├── dets/<detector_id>/<seq>.npy        # [frame, x1, y1, x2, y2, score]
│       └── emb/<detector_id>/<encoder_id>/<seq>.npy   # 512-D, row-aligned with dets
├── src/pt/
│   ├── detect.py              # YOLOX → cached dets
│   ├── embed.py               # crops → OSNet → cached embeddings
│   ├── trackers/
│   │   ├── base.py            # common interface: update(dets, embs, frame) -> tracks
│   │   ├── bytetrack.py       # thin adapter over third_party
│   │   ├── ocsort.py          # thin adapter over third_party
│   │   ├── deepocsort.py      # thin adapter over third_party
│   │   └── raocsort.py        # proposed method (subclass/patch of OC-SORT)
│   ├── reliability.py         # r_j, cost fusion, memory update + self-test
│   ├── run_tracker.py         # cached dets/embs → MOTChallenge txt
│   ├── evaluate.py            # TrackEval wrapper, seqmaps, per-sequence CSV
│   ├── occlusion_events.py    # visibility-event protocol (§6.3)
│   ├── tune.py                # equal-budget search on dev only
│   ├── benchmark_fps.py       # end-to-end timing
│   └── visualize.py           # annotated videos, side-by-side clips
├── configs/                   # one YAML per tracker/variant; frozen configs in configs/frozen/
├── splits/                    # seqmaps: mot17_dev.txt, mot17_heldout.txt, mot20_train.txt
├── experiments/<name>_v1/     # README (protocol), config, results.csv, logs, git SHA
└── tests/
```

Rules:
- All trackers read the same `dets/` and `emb/` files and are scored by the same `evaluate.py`. The only thing that differs between trackers is the association logic.
- Every experiment folder records the git SHA of the repo and each submodule, the checkpoint SHA-256, the config, and the hardware.

---

## 3. Stage 1 — Reproduce (baselines + infrastructure)

### 3.1 Environment and data — **[x]**
- [x] Pin Python, torch, CUDA, and YOLOX versions. Add the submodules at fixed commits.
  → `scripts/pins.env` (5 repos at exact SHAs), Python 3.11.18, torch 2.5.1+cu121, numpy 2.2.6.
- [x] Download MOT17 (5.5 GB) and MOT20 (5.0 GB). Check file sizes and frame counts against `seqinfo.ini`.
  → sizes verified byte-exact against the server's Content-Length; `data/raw/MANIFEST.sha256` records the digests.
- [x] MOT17 ships each video three times (DPM/FRCNN/SDP). Keep **one** image folder per video.
  → DPM only, 5,337 files / 0.83 GiB for all seven videos. The cross-variant `gt.txt` hash check is
  implemented in `verify_data.py` but never exercised, because the other variants were never extracted.
- [x] Write the seqmaps: `splits/mot17_dev.txt` (02/04/05/09), `splits/mot17_heldout.txt`
  (10/11/13), `splits/mot20_train.txt` (01/02/03/05). MOT20 test labels are not public — confirmed
  by the four labeled sequences in the archive.
- [x] Record per-sequence fps, resolution, and camera motion. `io_mot.EXPECTED` holds length/
  resolution/fps for all 11 sequences, and the audit checks them against `seqinfo.ini`.
  Camera motion: **dev is not static** — MOT17-05 is "street scene from a moving platform"
  (14 fps), so the tuning/evaluation shift is smaller than assumed. 10/11/13 are 30/30/25 fps.

### 3.2 Detection cache — **[~]**
- [x] Resolve §1 and fix `detector_id` → `yolo_x_mot20` for the MOT17 arm.
- [x] Run YOLOX once per frame at the fixed input size with a low score floor.
  → 88,730 boxes on dev (17,933 / 55,804 / 7,365 / 7,628), score floor 0.1, NMS 0.7, 307 s total.
  Each `.npy` has a sidecar with the weights' sha256, exp file, input size and torch version.
- [ ] MOT20 settings: the exp file `yolox_x_mix_mot20_ch.py` ships 896×1600, so `--input-size 800 1440`
  is forced for both arms. The MOT20 arm itself has **not been run** (~45–60 min for 8,931 4K frames).
- [x] Timings: 39 s / 77 s / 143 s / 47 s for 02/04/05/09 — i.e. 2.5 min per 1,000 frames, with
  MOT17-05 dominating because 640×480 is upscaled to the model input.

### 3.3 Evaluation harness — **[x]**
- [x] TrackEval with custom seqmaps, MOTChallenge ignore handling, HOTA + CLEAR + Identity, per-sequence
  CSV plus a COMBINED row. `pt.evaluate` calls the API in-process and builds the folder tree with
  symlinks instead of copying 10 GB. HOTA-family metrics are vectors over 19 α; the mean is reported
  as `HOTA` and α = 0.5 as `HOTA_50`.
- [x] Sanity test (`tools/harness_selfcheck.py`, also `tests/test_harness.py`): oracle → HOTA 100,
  AssA 100, DetA 100, IDF1 100, 0 IDSW; per-frame id shuffling → DetA 99.5, **AssA 10.2**,
  IDF1 23.6, IDSW 287. DetA is unchanged, which is what the check is for.

### 3.4 Baselines on the cached detections — **[~]**
- [~] Adapters behind one call contract (`update(dets, img_info, img_size, embs=None)`): ByteTrack ✅,
  OC-SORT ✅, Deep OC-SORT ❌ (not wired; `pt.track` raises rather than pretending).
- [ ] **Pipeline correctness check** against `bytetrack_ablation` on half-val: **not done.** The
  harness was instead validated against known answers (3.3) and against a synthetic end-to-end run
  (`tools/smoke_pipeline.py`). This check would still catch a scaling or preprocessing error that
  the synthetic test cannot, so it stays open.
- [ ] Deep OC-SORT all-components-off equivalence: **not done** (same reason — B3 is not wired).
  The equivalent check for our own tracker is done (§4.4).
- [x] ByteTrack and OC-SORT (online, no interpolation) on dev: HOTA 0.581 / 0.557, IDSW 172 / 158.
- [x] Annotated demo clips: `results/_demos/{b2,v3}_mot17-05.mp4` (300 frames, 14 fps source).

**Exit criteria:** cached detections for all target videos, a validated TrackEval harness, baseline dev metrics, a demo clip, and a written detector/leakage decision.

---

## 4. Stage 2 — Implement the proposed tracker

### 4.1 Appearance pipeline — **[x]**
- [x] `pt.embed_osnet`: crop each cached box clipped to the image, resize to 256×128, ImageNet
  normalization, `osnet_ain_x1_0` with the MSMT17 (+Duke/CUHK) weights, L2-normalize, cache
  row-aligned. → 17,933 / 55,804 / 7,365 / 7,628 embeddings, 512-D.
- [~] Alignment is enforced in code (`io_mot.check_alignment` raises on any mismatch, and `pt.track`
  calls it before tracking); non-unit norms are excluded by the final normalisation. The
  "identical across two runs" half was **not** tested. Note the checkpoint stores
  `module.`-prefixed keys (DataParallel) — the loader strips them and refuses a checkpoint whose
  non-classifier keys do not match.

### 4.2 Reliability and cost (Eq. 1 of the proposal) — **[x]**, decisions recorded below

For detections $j$ in the current frame (score $s_j\in[0,1]$, box $b_j$):

$$
r_j = s_j\Bigl(1-\max_{k\ne j}\mathrm{IoU}(b_j,b_k)\Bigr),\qquad \max\varnothing = 0
$$

$$
c_{ij} = (1-\lambda r_j)\,c^{\text{mot}}_{ij} + \lambda r_j\,c^{\text{app}}_{ij},\qquad
c^{\text{app}}_{ij} = \tfrac12\bigl(1-\langle \hat e_i,\hat f_j\rangle\bigr)
$$

Numeric self-test, run on 2026-11-17 in scratch; reproduce it in `tests/test_reliability.py`:
- One isolated detection with $s=0.9$ gives $r=0.9$.
- Boxes `[0,0,10,20]` and `[5,0,15,20]` (IoU = 1/3) with $s=0.9, 0.6$ give $r=0.6, 0.4$. A distant box with $s=0.8$ gives $r=0.8$.
- $c\in[0,1]$ at every corner of $(c^{mot},c^{app},r,\lambda)\in\{0,1\}^4$.
- $r=0$ or $\lambda=0$ gives the pure motion cost. $r=\lambda=1$ gives the pure appearance cost.
- $c^{app}$ is 0 for identical embeddings, 0.5 for orthogonal ones, and 1 for opposite ones.

**Choices the proposal leaves open — decisions taken 2026-11-17:**
Implemented in `src/pt/reliability.py` and `src/pt/trackers/raocsort.py`; the reasoning is in the
docstrings there. Items 1, 2, 4 and 5 are settled; item 3 is implemented but its thresholds are not tuned.

1. **$c^{mot}$ normalization — decided.** $c^{mot}=1-(\mathrm{IoU}+\phi_{ocm})/(1+\text{inertia})$, clipped
   to $[0,1]$, where $\phi_{ocm}$ is OC-SORT's velocity-direction term already multiplied by inertia and
   the detection score. Tested: $\lambda=0$ with an open gate reproduces stock OC-SORT's ids exactly, so the
   affine map does not reorder anything. Best case ($\mathrm{IoU}=1$ plus the full angle bonus) is exactly 0.
2. **Which stage gets appearance — decided: the first high-score stage only.** BYTE low-score and OCR
   recovery stay motion-only, and do not touch appearance memory. New tracks initialise their template
   from the creating detection when $r_j\ge\tau$.
3. **Motion gate — implemented, untuned.** Pairs with $\mathrm{IoU}<\tau_{gate}$ (0.2) and matches with
   fused cost $>\tau_{match}$ (0.9) are rejected; both are search spaces in §5.2. A strict gate limits what
   appearance can recover, which is why $\tau_{gate}$ is on the tuning list.
4. **Tracks without a template — decided:** that column keeps $c^{mot}$, and the appearance weight is
   zeroed per column rather than per row (`fuse(..., has_appearance)`).
5. **Overlap set — decided: every detection above the score floor** (0.1), not just the high-score set.
   An occluder is often a low-score box, and it still overlaps the others. Measured effect: mean
   $r_j$ over matched detections is 0.617–0.683, versus 0.810–0.854 under confidence-only reliability.

### 4.3 Selective appearance memory — **[x]**
After an accepted match $(i,j)$:
```
if r_j >= tau:
    e_i = f_j                                  if e_i is None
    e_i = normalize(alpha*e_i + (1-alpha)*f_j) otherwise
else:
    keep e_i unchanged (stays None if never initialized)
```
- [x] Ablation (ii) = `update: always` → `configs/methods/v2_adaptive_always.yaml`.
- [x] Ablation (iv) = `reliability: conf` → `configs/methods/v4_conf_reliability.yaml`.
- [x] Logging: every run writes `r_mean`, `r_p10`, `frac_below_tau`, `n_init/n_update/n_skipped`
  into `results/<method>/<split>/run.json`. First dev measurement: mean $r$ is 0.62–0.68 with overlap
  reliability, so at $\tau=0.5$ most updates get through — the concern about dense crowds pushing
  everything below $\tau$ is not happening on MOT17 dev and still has to be checked on MOT20.

### 4.4 Implementation route — **[x]**
- Subclass or patch OC-SORT's association step (`associate()` / first-stage cost) in `raocsort.py`. Reuse its Kalman filter, OCM, OCR, and lifecycle code unchanged.
- One flag set drives all variants: `--app {off,fixed,adaptive}`, `--rel {overlap,conf}`, `--update {selective,always}`.
- [x] Unit tests (`tests/test_tracker_equivalence.py`): `app=off` delegates to upstream `update`, so the
  baseline cannot drift; with λ=0 and an open gate the fused path returns identical ids to stock OC-SORT
  on a 40-frame synthetic sequence. Caveat recorded in the test: `app=off` is structural identity, the
  λ=0 case is numerical.

**Exit criteria:** the modified tracker runs on cached detections and embeddings, all unit and equivalence tests pass, and the logs show the reliability statistics.

---

## 5. Stage 3 — Compare (tuning, ablations, runtime)

### 5.1 Methods

| ID | Method | Appearance | Reliability | Memory update |
|---|---|---|---|---|
| B1 | ByteTrack | — | — | — |
| B2 | OC-SORT (online) | — | — | — |
| B3 | Deep OC-SORT, as released (its own ReID, CMC on, interpolation off) | own | conf-based | conf-based EMA |
| B3' | Deep OC-SORT with the shared OSNet-MSMT17 encoder | shared | conf-based | conf-based EMA |
| V1 | OC-SORT + fixed λ | shared | — | always |
| V2 | adaptive, overlap reliability | shared | overlap | always |
| V3 | **full method** | shared | overlap | selective (τ) |
| V4 | full method, confidence-only | shared | $s_j$ | selective (τ) |

**Status 2026-11-17:** B1, B2, V1, V2, V3 and V4 are implemented and have been run on dev
(`experiments/mot17_baselines_v1/`). B3 and B3' are **not wired** — `pt.track` raises for
`name: deepocsort` rather than silently substituting something else.

- B3' is the controlled comparison against the closest prior work. B3 shows what the released system does.
- **Checked 2026-11-17:** Deep-OC-SORT's released ReID files are `mot17_sbs_S50.pth` and `mot20_sbs_S50.pth`, i.e. trained on the MOT17/MOT20 train sequences themselves, so B3 has the same detector-and-encoder leak as the original checkpoint choice. Its shared encoder is `osnet_ain_x1_0` with `osnet_ain_ms_d_c.pth.tar` (MSMT17 + Duke + CUHK, no MOT data) — that is the encoder this repo uses, so B3' and V1–V4 differ only in the association rule. Report B3 with that caveat attached, or drop it and keep B3'.
- Document every component difference (CMC, new KF, AW, grid search). Camera motion compensation matters on the moving-camera held-out videos. Either add CMC to V1–V4 or report B3 with CMC off as well.

### 5.2 Tuning protocol (dev videos only)
- [ ] Use the same budget for every method that has free parameters, e.g. N = 50 random or grid configurations, objective HOTA on `mot17_dev`, with a fixed seed recorded in the config.
- [ ] Search spaces: λ, α, τ, τ_gate, τ_match, and the track-lifecycle parameters (shared across V1–V4). For the baselines, tune their own thresholds within the same budget.
- [ ] **Freeze** the configs in `configs/frozen/` and commit them with a tag *before* any held-out or MOT20 run.

### 5.3 Held-out evaluation
- [ ] Run all methods on `mot17_heldout` and `mot20_train` with the frozen configs. No changes after this point; any later change starts a new `_v2` experiment and is reported as such.
- [ ] Tables: combined and per-sequence HOTA, IDF1, IDSW, AssA, DetA, MOTA.
- [ ] Paired per-video differences for V3−V1, V3−V2, V3−V4, and V3−B3'.
- [ ] With 3 + 4 videos, make no significance claims. If more labeled videos are added, bootstrap whole sequences, never frames.

### 5.4 Occlusion-event analysis (`occlusion_events.py`) — **[~] protocol implemented, first run done**
`python -m pt.occlusion_events --methods b2_ocsort v1_fixed_lambda v3_full --split mot17_dev`
→ 587 events, 213 scored (166 censored: the identity never returns), 208 ineligible. Same-ID recovery
0.784 (B2), 0.794 (V1), 0.784 (V3); lost rate 0.216 / 0.206 / 0.216. Unit-tested on synthetic
sequences with scripted occlusions (`tests/test_occlusion_events.py`). Not yet frozen against a
held-out run — the code is fixed, the numbers above are dev only.

Freeze this protocol before evaluation:
1. GT boxes for pedestrian-class targets come with a visibility column. An **event** is visibility < 0.5 for ≥ 3 consecutive annotated frames of one GT ID.
2. Eligible: the GT ID was matched to a predicted ID (IoU ≥ 0.5, Hungarian per frame) in the last frame before the event.
3. Outcome, within 5 frames after visibility returns to ≥ 0.5: **same-ID**, **changed-ID**, or **failed recovery** (no match).
4. Report event counts and outcome rates per method and per sequence. Note that 5 frames are different durations at different frame rates (e.g. MOT17-05 runs at a lower fps than the others **[verify in seqinfo]**).

### 5.5 Runtime
- [ ] `benchmark_fps.py` measures end-to-end time without caches: decode → YOLOX → crops → OSNet → association → write. Use the documented GPU/CPU, input size, batch size 1, warm-up frames excluded.
- [ ] Report per-stage latency (mean and p95) and total FPS for each method.
- [ ] Accuracy–speed plot: HOTA against FPS.

**Exit criteria:** frozen configs tagged; held-out MOT17 and MOT20 tables; occlusion-event table; runtime table and plot; failure-case clips.

---

## 6. Stage 4 — Report

- [ ] Related-work delta table comparing this method with Deep OC-SORT and OA-SORT on four questions: what sets the appearance weight, what gates memory updates, whether occlusion is modelled explicitly, and what is learned. If the overlap with OA-SORT turns out to be substantial, frame the work as a controlled empirical study, as the proposal itself says. (OA-SORT, CVPR 2026: obtain and read the paper first; it was not checked for this plan.)
- [ ] Figures: annotated videos, side-by-side occlusion clips (B2 vs V1 vs V3), ablation bar chart, accuracy–speed plot, and a histogram of $r_j$ for MOT17 vs MOT20.
- [ ] Failure analysis: similar clothing, long occlusions (beyond the Kalman horizon), camera motion, missed detections, and unreliable overlap. The overlap failure has two causes: occluders that were not detected, and IoU penalizing the front person as much as the occluded one.
- [ ] Label every number "local evaluation on MOT17/MOT20 train sequences, not official test-server scores". Published OC-SORT/ByteTrack test numbers from slide 3 appear only as context, marked as not measured here.
- [ ] Reproducibility appendix: commits, checkpoint hashes, configs, hardware, and the commands that regenerate every table.

Optional, only if time permits: RT-DETR as a second detector, with the same caching and frozen tracker configs.

---

## 7. Task order and dependencies

```
§1 detector decision ─┬─> 3.2 det cache ─> 4.1 emb cache ─> 4.2–4.4 tracker ─> 5.2 tune ─> FREEZE ─> 5.3/5.4 eval ─> 6 report
3.1 data + seqmaps ───┤                                                        │
3.3 TrackEval harness ┴─> 3.4 baselines ───────────────────────────────────────┘
5.4 occlusion protocol (write + freeze early, run late)
5.5 FPS benchmark (independent once all components exist)
```

A possible three-person split:
- Person 1: detector, caches, FPS.
- Person 2: tracker implementation, unit tests, tuning.
- Person 3: TrackEval harness, occlusion protocol, visualization, report figures.

No deadline appears in either document, so stage dates are left to the team.

---

## 8. Open decisions

1. ~~**Detector checkpoint (§1)**~~ — **resolved: A₁.** Visible-person recall on dev is 0.977, so the
   fallback to B (COCO) is not needed; A₂ (CrowdHuman fine-tune) stays unnecessary unless the MOT20 arm
   shows the MOT20-trained detector is weak on 4K crowds.
2. ~~$c^{mot}$ normalization and which OC-SORT stage gets appearance~~ — **resolved**, see §4.2 items 1–2.
3. ~~CMC~~ — still open, and now concrete: V1–V4 have no camera-motion compensation while Deep OC-SORT
   ships it; MOT17-05 and the held-out 10/11/13 have moving cameras. Decide before B3 is wired.
4. Hardware for FPS: RTX 4070 Ti 12 GB, 8 vCPU, 15 GiB RAM. Detection alone runs at ~2.5 min/1,000 frames
   at 800×1440; MOT17-05's upscaling from 640×480 will dominate end-to-end latency.
5. **New:** the tuning budget (§5.2) — how many configurations per method, and whether the
   track-lifecycle parameters are shared across V1–V4 or tuned per variant. This is the next decision.
