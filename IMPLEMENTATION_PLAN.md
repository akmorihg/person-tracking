# Implementation Plan — Occlusion-Aware Person Detection and Tracking

Sources: `proposal.pdf` (2 pp.) and `project_presentation.pdf` (6 slides), CSCI 585, Kalabayev / Suleimenova / Sakenov.
This plan turns the four presentation stages (Reproduce → Implement → Compare → Report) into tasks with exit criteria.
Items marked **[verify]** come from memory, not from the two PDFs or a checked source.

---

## 0. Scope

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

### 3.1 Environment and data
- [ ] Pin Python, torch, CUDA, and YOLOX versions. Add the submodules at fixed commits.
- [ ] Download MOT17 (5.5 GB) and MOT20 (5.0 GB). Check file sizes and frame counts against `seqinfo.ini`.
- [ ] MOT17 ships each video three times (DPM/FRCNN/SDP). Keep **one** image folder per video. The `gt.txt` files are identical across the copies; assert this with a hash.
- [ ] Write the seqmaps:
  - `mot17_dev`: 02, 04, 05, 09
  - `mot17_heldout`: 10, 11, 13
  - `mot20_train`: 01, 02, 03, 05. MOT20 test labels are not public **[verify]**.
- [ ] Record per-sequence fps, resolution, and camera motion. Dev is mostly static-camera (02/04/09), while 10/11/13 are moving-camera **[verify]**. This is a distribution shift between tuning and evaluation, so state it in the report.

### 3.2 Detection cache
- [ ] Resolve §1 and fix `detector_id`.
- [ ] Run YOLOX once per frame at the fixed input size with a low score floor (e.g. 0.1, so that BYTE-style low-score association still works). Save the raw detections.
- [ ] Use the same detector settings (input size, NMS, score floor) for MOT20. Do not switch to ByteTrack's larger MOT20 input, because the proposal forbids MOT20-specific tuning.
- [ ] Store `detect.py` timings for the FPS budget.

### 3.3 Evaluation harness
- [ ] `evaluate.py`: TrackEval `run_mot_challenge.py` with custom seqmaps, MOTChallenge distractor/ignore handling, and HOTA + CLEAR + Identity metrics. Output a per-sequence CSV and a combined row.
- [ ] Sanity test: GT fed in as a tracker gives HOTA ≈ 100. GT with randomly swapped IDs gives lower AssA and the same DetA.

### 3.4 Baselines on the cached detections
- [ ] Adapters for ByteTrack, OC-SORT, and Deep OC-SORT behind `trackers/base.py`.
- [ ] **Pipeline correctness check:** run OC-SORT with `bytetrack_ablation` on MOT17 half-val with the repo's own settings. Match the repo's reported half-val numbers within a small tolerance (look them up in the repo docs). This checks the harness, not the method.
- [ ] Equivalence check: Deep OC-SORT with all components off (`--emb_off --cmc_off --aw_off --new_kf_off --grid_off`, interpolation off) should give the same IDs as `ocsort.py` on dev. If not, find out why before building on either.
- [ ] Run ByteTrack and OC-SORT (online, no interpolation) on the dev videos and save the results.
- [ ] Produce one annotated demo clip.

**Exit criteria:** cached detections for all target videos, a validated TrackEval harness, baseline dev metrics, a demo clip, and a written detector/leakage decision.

---

## 4. Stage 2 — Implement the proposed tracker

### 4.1 Appearance pipeline
- [ ] `embed.py`: crop each cached box, clipped to the image. Resize to 256×128, apply ImageNet normalization, run OSNet x1.0 (MSMT17 weights), and L2-normalize. Cache the embeddings row-aligned with the detections.
- [ ] Unit test: embedding row count equals detection row count, all norms are 1, and the cache is identical across two runs.

### 4.2 Reliability and cost (Eq. 1 of the proposal)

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

**Choices the proposal leaves open (decide and write down before tuning):**

1. **$c^{mot}$ normalization.** OC-SORT's first-stage score is IoU plus a weighted, score-scaled velocity-direction (OCM) term, and it is not in $[0,1]$. Proposed definition: $c^{mot}=\mathrm{clip}\bigl(1-\tfrac{\mathrm{IoU}+w\,\phi_{ocm}}{1+w},0,1\bigr)$, with $\phi_{ocm}$ rescaled to $[0,1]$. Check that with $\lambda=0$ the assignments match stock OC-SORT on dev.
2. **Which OC-SORT stage gets appearance.** Recommended: only the first high-score stage. OCR (last-observation recovery) and the BYTE low-score stage stay motion-only, as in Deep OC-SORT **[verify]**. Low-score boxes then need no embeddings.
3. **Motion gate.** Before Hungarian assignment, set the cost to ∞ where IoU(pred, det) < $\tau_{gate}$. After assignment, reject matches whose cost is above $\tau_{match}$. Note that a strict IoU gate limits what appearance can recover; tune $\tau_{gate}$ on dev.
4. **Tracks without a template.** Use $c_{ij}=c^{mot}_{ij}$ for that row.
5. **Overlap set.** The max is taken over all detections above the score floor, or only over the high-score set. Recommended: the same set that enters association.

### 4.3 Selective appearance memory
After an accepted match $(i,j)$:
```
if r_j >= tau:
    e_i = f_j                                  if e_i is None
    e_i = normalize(alpha*e_i + (1-alpha)*f_j) otherwise
else:
    keep e_i unchanged (stays None if never initialized)
```
- [ ] Ablation (ii) replaces the `if` with an unconditional update.
- [ ] Ablation (iv) uses $r_j=s_j$, with everything else identical.
- [ ] Log per sequence: the fraction of matches with $r_j\ge\tau$, the fraction of tracks that never get a template, and the mean $r_j$. In dense MOT20 crowds the overlap term may push most $r_j$ below $\tau$. The tracker would then fall back to motion-only exactly where appearance was meant to help, so report this rather than hide it.

### 4.4 Implementation route
- Subclass or patch OC-SORT's association step (`associate()` / first-stage cost) in `raocsort.py`. Reuse its Kalman filter, OCM, OCR, and lifecycle code unchanged.
- One flag set drives all variants: `--app {off,fixed,adaptive}`, `--rel {overlap,conf}`, `--update {selective,always}`.
- [ ] Unit tests: with `app=off` the output equals OC-SORT bit for bit on dev. With `app=fixed, λ=0` it also equals OC-SORT.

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

### 5.4 Occlusion-event analysis (`occlusion_events.py`)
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

1. **Detector checkpoint (§1)**: this decides whether held-out results are clean. Recommended: **A₁** (swap the two released checkpoints between arms). Take **B** only if A₁'s MOT17-arm recall on dev is clearly worse than COCO's; take **A₂** (fine-tune on CrowdHuman) only if you need one detector across both arms and can spend 15–40 GPU-hours.
2. $c^{mot}$ normalization and which OC-SORT stage gets appearance (§4.2, items 1–2).
3. CMC: add it to the proposed variants or remove it from Deep OC-SORT (§5.1).
4. Hardware used for the FPS numbers.
