"""Reliability-aware OC-SORT.

Only the *first* (high-score) association stage is changed: the motion cost is
fused with an appearance cost whose weight is lam * r_j, and per-track appearance
templates are updated only when r_j >= tau. The BYTE low-score stage and the OCR
recovery stage are copied unchanged from upstream OC-SORT.

With app='off' the class delegates straight to upstream `OCSort.update`, so the
baseline path cannot drift.
"""
from __future__ import annotations

import numpy as np

from .. import reliability as rel
from ._ocsort_ref import load as load_ocsort

_ref, _assoc = load_ocsort()
OCSortBase = _ref.OCSort
KalmanBoxTracker = _ref.KalmanBoxTracker
speed_direction_batch = _assoc.speed_direction_batch
iou_batch = _assoc.iou_batch
k_previous_obs = _ref.k_previous_obs


class RAOCSort(OCSortBase):
    def __init__(self, det_thresh, max_age=30, min_hits=3, iou_threshold=0.3, delta_t=3,
                 asso_func="iou", inertia=0.2, use_byte=False, *,
                 app="adaptive", reliability="overlap", update="selective",
                 lam=0.75, tau=0.5, alpha=0.9, tau_gate=0.2, tau_match=0.9, emb_dim=None):
        super().__init__(det_thresh=det_thresh, max_age=max_age, min_hits=min_hits,
                         iou_threshold=iou_threshold, delta_t=delta_t, asso_func=asso_func,
                         inertia=inertia, use_byte=use_byte)
        if app not in ("off", "fixed", "adaptive"):
            raise ValueError(f"unknown app mode: {app}")
        self.app = app
        self.reliability_mode = reliability
        self.memory = rel.AppearanceMemory(alpha=alpha, tau=tau, mode=update, dim=emb_dim)
        self.lam = float(lam)
        self.tau_gate = float(tau_gate)
        self.tau_match = float(tau_match)

    # ------------------------------------------------------------------ update
    def update(self, output_results, img_info, img_size, embs=None):
        """Same contract as OCSort.update, plus row-aligned appearance embeddings."""
        if self.app == "off" or embs is None:
            return super().update(output_results, img_info, img_size)
        if output_results is None:
            return np.empty((0, 5))

        output_results = np.asarray(output_results, dtype=np.float64)
        embs = np.asarray(embs, dtype=np.float32)
        if output_results.shape[1] != 5:
            raise ValueError(f"expected (N,5) detections, got {output_results.shape}")
        if len(embs) != len(output_results):
            raise ValueError(f"detections {len(output_results)} vs embeddings {len(embs)}")

        self.frame_count += 1
        scores = output_results[:, 4]
        bboxes = output_results[:, :4]
        img_h, img_w = img_info[0], img_info[1]
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        bboxes = bboxes / scale
        dets = np.concatenate((bboxes, np.expand_dims(scores, axis=-1)), axis=1)

        # Reliability uses every detection of the frame, including low-score ones:
        # an occluder is often a low-score box, and it still overlaps the others.
        r_all = rel.reliability(scores, bboxes, self.reliability_mode)

        inds_second = np.logical_and(scores > 0.1, scores < self.det_thresh)
        dets_second = dets[inds_second]
        remain_inds = scores > self.det_thresh
        dets = dets[remain_inds]
        embs_high = embs[remain_inds]
        r_high = r_all[remain_inds]

        # predictions, identical to upstream
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)
        alive_ids = {trk.id for trk in self.trackers}
        for tid in [t for t in list(self.memory._templates) if t not in alive_ids]:
            self.memory.drop(tid)

        _zero_vel = np.array((0, 0))
        velocities = np.array(
            [trk.velocity if trk.velocity is not None else _zero_vel for trk in self.trackers])
        last_boxes = np.array([trk.last_observation for trk in self.trackers])
        k_observations = np.array(
            [k_previous_obs(trk.observations, trk.age, self.delta_t) for trk in self.trackers])

        # ---- first association: fused motion + weighted appearance ----------
        if len(dets) and len(trks):
            iou = np.asarray(iou_batch(dets, trks))
            angle = self._angle_cost(dets, k_observations, velocities)
            c_mot = rel.motion_cost(iou, angle, self.inertia)
            trk_ids = [trk.id for trk in self.trackers]
            dim = embs_high.shape[1] if embs_high.size else 0
            trk_emb, has_emb = self.memory.matrix(trk_ids, dim)
            c_app = rel.appearance_cost(embs_high, trk_emb) if dim else np.zeros_like(c_mot)
            # 'fixed' weights appearance at a constant lam; 'adaptive' scales it by r_j.
            r_used = r_high if self.app == "adaptive" else np.ones_like(r_high)
            cost = rel.fuse(c_mot, c_app, r_used, self.lam, has_emb)
            matched, unmatched_dets, unmatched_trks = rel.gated_assignment(
                cost, iou, self.tau_gate, self.tau_match, self.iou_threshold)
            for m in matched:
                di, ti = int(m[0]), int(m[1])
                self.trackers[ti].update(dets[di, :])
                self.memory.maybe_update(self.trackers[ti].id, embs_high[di], float(r_high[di]))
        else:
            unmatched_dets = np.arange(len(dets))
            unmatched_trks = np.arange(len(trks))

        # ---- BYTE low-score stage (unchanged) --------------------------------
        if self.use_byte and len(dets_second) > 0 and unmatched_trks.shape[0] > 0:
            u_trks = trks[unmatched_trks]
            iou_left = np.array(iou_batch(dets_second, u_trks))
            if iou_left.max() > self.iou_threshold:
                from scipy.optimize import linear_sum_assignment
                rows, cols = linear_sum_assignment(-iou_left)
                to_remove = []
                for r_i, c_i in zip(rows, cols):
                    if iou_left[r_i, c_i] < self.iou_threshold:
                        continue
                    self.trackers[unmatched_trks[c_i]].update(dets_second[r_i, :])
                    to_remove.append(unmatched_trks[c_i])
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove))

        # ---- OCR stage (unchanged) -------------------------------------------
        if unmatched_dets.shape[0] > 0 and unmatched_trks.shape[0] > 0:
            left_dets = dets[unmatched_dets]
            left_trks = last_boxes[unmatched_trks]
            iou_left = np.array(iou_batch(left_dets, left_trks))
            if iou_left.max() > self.iou_threshold:
                from scipy.optimize import linear_sum_assignment
                rows, cols = linear_sum_assignment(-iou_left)
                rem_d, rem_t = [], []
                for r_i, c_i in zip(rows, cols):
                    if iou_left[r_i, c_i] < self.iou_threshold:
                        continue
                    self.trackers[unmatched_trks[c_i]].update(dets[unmatched_dets[r_i], :])
                    rem_d.append(unmatched_dets[r_i])
                    rem_t.append(unmatched_trks[c_i])
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(rem_d))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(rem_t))

        for m in unmatched_trks:
            self.trackers[m].update(None)

        # ---- new tracks (unchanged, plus memory initialisation) --------------
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, :], delta_t=self.delta_t)
            self.trackers.append(trk)
            if embs_high.size:
                self.memory.maybe_init(trk.id, embs_high[i], float(r_high[i]))

        # ---- output (unchanged) ---------------------------------------------
        ret = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            if trk.last_observation.sum() < 0:
                d = trk.get_state()[0]
            else:
                d = trk.last_observation[:4]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or
                                               self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))

    # ----------------------------------------------------------------- helpers
    def _angle_cost(self, dets: np.ndarray, k_observations: np.ndarray,
                    velocities: np.ndarray) -> np.ndarray:
        """OC-SORT's velocity-direction term, shape (n_det, n_trk), already weighted by
        the inertia coefficient and the detection score. Copied from upstream `associate`."""
        Y, X = speed_direction_batch(dets, k_observations)
        inertia_Y, inertia_X = velocities[:, 0], velocities[:, 1]
        inertia_Y = inertia_Y[:, np.newaxis]
        inertia_X = inertia_X[:, np.newaxis]
        diff_angle_cos = inertia_X * X + inertia_Y * Y
        diff_angle_cos = np.clip(diff_angle_cos, a_min=-1, a_max=1)
        diff_angle = np.arccos(diff_angle_cos)
        diff_angle = (np.pi / 2.0 - np.abs(diff_angle)) / np.pi
        valid_mask = np.ones(k_observations.shape[0])
        valid_mask[k_observations[:, 4] < 0] = 0
        valid_mask = valid_mask[:, np.newaxis]
        angle = (valid_mask * diff_angle) * self.inertia
        angle = angle.T
        return angle * dets[:, -1][:, np.newaxis]
