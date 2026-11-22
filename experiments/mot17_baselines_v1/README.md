# mot17_baselines_v1

> **Superseded.** These are the untuned first-run numbers from 2026-11-17, kept as the record of
> the harness bring-up. Tuning, frozen configs, held-out and MOT20 results, and the component study
> are in [`report/REPORT.md`](../../report/REPORT.md).

**Question.** Do the harness, the detector swap (A1) and the four proposed variants run end to
end on real data, and where do the untuned defaults land relative to the baselines?

**Protocol.**
- split: `splits/mot17_dev.txt` (MOT17-02/04/05/09, 3,012 frames, 78,380 labelled pedestrian boxes)
- detector: `data/cache/dets/yolo_x_mot20` — `yolo_x_mot20.pth.tar`
  (sha256 `021d7bc47fe20ae690007454cd2192df6237c2f4446ae92737a79523de89de64`), trained on
  CrowdHuman + MOT20 train, **no MOT17 exposure**, input 800x1440 for every arm, score floor
  0.1, NMS 0.7
- encoder: `data/cache/emb/osnet_ain_ms_d_c` — `osnet_ain_x1_0` with MSMT17 (+Duke/CUHK)
  weights, frozen, 256x128 crops, L2-normalised 512-D
- hyperparameters: **untuned defaults** from `configs/base.yaml` (lam=0.75, tau=0.5, alpha=0.9,
  tau_gate=0.2, tau_match=0.9, det_thresh=0.6, min_hits=3, max_age=30). No tuning has been run.
- interpolation: off; every tracker is online.

**Detector quality on dev** (`tools/detector_recall.py`): recall at IoU 0.5 = 0.830 over all
labelled boxes, **0.977 over boxes with visibility >= 0.5**, detection precision proxy 0.71.
A low DetA below is therefore an output/tracker effect, not a detector miss.

**Result (COMBINED, dev).**

| method | HOTA | AssA | DetA | MOTA | IDF1 | IDSW | MT | ML |
|---|---|---|---|---|---|---|---|---|
| b1_bytetrack | 0.581 | 0.613 | 0.554 | 0.669 | 0.752 | 172 | 128 | 43 |
| b2_ocsort | 0.557 | 0.599 | 0.522 | 0.647 | 0.735 | 158 | 93 | 75 |
| v1_fixed_lambda | 0.562 | 0.608 | 0.523 | 0.647 | 0.739 | 149 | 96 | 74 |
| v2_adaptive_always | 0.554 | 0.592 | 0.522 | 0.647 | 0.727 | 158 | 93 | 74 |
| v3_full | 0.556 | 0.595 | 0.522 | 0.647 | 0.729 | 155 | 92 | 73 |
| v4_conf_reliability | 0.554 | 0.592 | 0.523 | 0.647 | 0.728 | 160 | 96 | 74 |

Per-sequence HOTA:

| sequence | b1_bytetrack | b2_ocsort | v1_fixed_lambda | v2_adaptive_always | v3_full | v4_conf_reliability |
|---|---|---|---|---|---|---|
| MOT17-02-DPM | 0.396 | 0.359 | 0.375 | 0.358 | 0.374 | 0.359 |
| MOT17-04-DPM | 0.640 | 0.620 | 0.624 | 0.618 | 0.618 | 0.618 |
| MOT17-05-DPM | 0.526 | 0.496 | 0.476 | 0.467 | 0.464 | 0.467 |
| MOT17-09-DPM | 0.589 | 0.574 | 0.585 | 0.577 | 0.566 | 0.577 |

**Occlusion events** (visibility < 0.5 for >= 3 frames; outcome within 5 frames of return):

| method | events | scored | same-id | changed | failed | same-id rate | lost rate |
|---|---|---|---|---|---|---|---|
| b2_ocsort | 587 | 213 | 167 | 32 | 14 | 0.784 | 0.216 |
| v1_fixed_lambda | 587 | 214 | 170 | 30 | 14 | 0.794 | 0.206 |
| v3_full | 587 | 213 | 167 | 31 | 15 | 0.784 | 0.216 |

**What this says.** With untuned defaults, adding appearance (V1, fixed lambda) buys +0.005 HOTA,
+0.004 IDF1 and 9 fewer ID switches than OC-SORT (158 -> 149); the reliability-scaled variants
(V2/V3/V4) do not beat fixed weighting yet: they sit within 0.002 HOTA of OC-SORT and move IDSW by
-3..+2. ByteTrack is the strongest baseline on this detector (HOTA 0.581) because it emits far
more boxes (DetA 0.554 vs 0.522). Four videos: every difference here is a description, not a test.
The tuning stage decides whether the reliability term earns its place; if it does not, that is a
result worth reporting.

**Command.**
```bash
python -m pt.detect_yolox --split mot17_dev --weights checkpoints/yolo_x_mot20.pth.tar \
    --out data/cache/dets/yolo_x_mot20 --input-size 800 1440
python -m pt.embed_osnet --split mot17_dev --dets data/cache/dets/yolo_x_mot20 \
    --weights checkpoints/osnet_ain_ms_d_c.pth.tar --out data/cache/emb/osnet_ain_ms_d_c
for m in b1_bytetrack b2_ocsort v1_fixed_lambda v2_adaptive_always v3_full v4_conf_reliability; do
  python -m pt.track --method configs/methods/$m.yaml --split mot17_dev --emb-id osnet_ain_ms_d_c
done
python -m pt.evaluate --methods b1_bytetrack b2_ocsort v1_fixed_lambda v2_adaptive_always \
    v3_full v4_conf_reliability --split mot17_dev
python -m pt.occlusion_events --methods b2_ocsort v1_fixed_lambda v3_full --split mot17_dev
```

**Artifacts.** `results.csv` (all metrics, per sequence and COMBINED), `occlusion_events.json`,
and `run.json` per method under `results/<method>/mot17_dev/` with the frozen config and git SHA.
