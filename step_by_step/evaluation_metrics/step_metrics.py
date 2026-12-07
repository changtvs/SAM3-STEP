"""Joint implementation of STEP (STQ, AQ, IoU/SQ) and PAT (PAT, PQ, TQ) evaluation metrics.

References:
  - Weber et al., "STEP: Segmenting and Tracking Every Pixel", NeurIPS Datasets & Benchmarks, 2021.
  - Hurtado et al., "Learning Appearance and Motion Cues for Panoptic Tracking", IROS, 2025.
"""

from __future__ import annotations

import collections
from typing import Any, Dict, MutableMapping, Optional, Sequence

import numpy as np

_EPSILON = 1e-15


def _update_dict_stats(stat_dict: MutableMapping[int, float], id_array: np.ndarray) -> None:
    """Accumulate unique ID pixel counts into `stat_dict` (matching DeepLab2 STQ accounting)."""
    ids, counts = np.unique(id_array, return_counts=True)
    for idx, count in zip(ids, counts.astype(np.float32)):
        if idx in stat_dict:
            stat_dict[idx] += count
        else:
            stat_dict[idx] = count


class STQ_PAT:
    """Streaming accumulator computing sequence-level and global STQ and PAT metrics."""

    def __init__(
        self,
        num_classes: int,
        things_list: Sequence[int],
        ignore_label: int,
        label_bit_shift: int,
        offset: int,
    ) -> None:
        self._num_classes = num_classes
        self._ignore_label = ignore_label
        self._things_list = set(things_list)
        self._label_bit_shift = label_bit_shift
        self._bit_mask = (2**label_bit_shift) - 1
        self._offset = offset

        # STQ & PQ states
        self._iou_confusion_matrix_per_sequence: collections.OrderedDict[int, np.ndarray] = (
            collections.OrderedDict()
        )
        self._predictions: collections.OrderedDict[int, dict[int, float]] = collections.OrderedDict()
        self._ground_truth: collections.OrderedDict[int, dict[int, float]] = collections.OrderedDict()
        self._intersections: collections.OrderedDict[int, dict[int, float]] = collections.OrderedDict()
        self._sequence_length: collections.OrderedDict[int, int] = collections.OrderedDict()
        self._pq_stat_per_sequence: collections.OrderedDict[int, np.ndarray] = collections.OrderedDict()

        # PAT-specific tracking states
        self._frame_spatial_overlaps: collections.OrderedDict[
            int, dict[int, dict[tuple[int, int], float]]
        ] = collections.OrderedDict()
        self._gt_track_lifespans: collections.OrderedDict[int, dict[int, set[int]]] = (
            collections.OrderedDict()
        )

        self._initialize_indices()

    def _initialize_indices(self) -> None:
        if self._ignore_label >= self._num_classes:
            self._matrix_size = self._num_classes + 1
            self._include_indices = np.arange(self._num_classes)
        else:
            self._matrix_size = self._num_classes
            self._include_indices = np.array(
                [i for i in range(self._num_classes) if i != self._ignore_label]
            )

    def get_semantic(self, y: np.ndarray | int) -> np.ndarray | int:
        return y >> self._label_bit_shift

    def _get_or_update_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        confusion_matrix: np.ndarray,
    ) -> np.ndarray:
        idxs = (y_true.ravel() << self._label_bit_shift) + y_pred.ravel()
        unique_idxs, counts = np.unique(idxs, return_counts=True)
        confusion_matrix[self.get_semantic(unique_idxs), unique_idxs & self._bit_mask] += (
            counts.astype(np.float64)
        )
        return confusion_matrix

    def update_state(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sequence_id: int = 0,
        weights: Optional[np.ndarray] = None,
    ) -> None:
        """Accumulate statistics for a single `(y_true, y_pred)` frame in `sequence_id`."""
        del weights  # Unused; retained for API compatibility with DeepLab2 STQ
        y_true = y_true.astype(np.int64)
        y_pred = y_pred.astype(np.int64)

        semantic_label = self.get_semantic(y_true)
        semantic_prediction = self.get_semantic(y_pred)

        if self._ignore_label > self._num_classes:
            semantic_label = np.where(
                semantic_label != self._ignore_label, semantic_label, self._num_classes
            )
            semantic_prediction = np.where(
                semantic_prediction != self._ignore_label,
                semantic_prediction,
                self._num_classes,
            )

        if sequence_id not in self._sequence_length:
            self._iou_confusion_matrix_per_sequence[sequence_id] = np.zeros(
                (self._matrix_size, self._matrix_size), dtype=np.float64
            )
            self._predictions[sequence_id] = {}
            self._ground_truth[sequence_id] = {}
            self._intersections[sequence_id] = {}
            self._pq_stat_per_sequence[sequence_id] = np.zeros((self._num_classes, 4))
            self._frame_spatial_overlaps[sequence_id] = collections.defaultdict(dict)
            self._gt_track_lifespans[sequence_id] = collections.defaultdict(set)
            self._sequence_length[sequence_id] = 0

        frame_idx = self._sequence_length[sequence_id]
        self._sequence_length[sequence_id] += 1

        # 1. Update semantic confusion matrix for STQ Segmentation Quality (IoU)
        self._iou_confusion_matrix_per_sequence[sequence_id] = self._get_or_update_confusion_matrix(
            semantic_label,
            semantic_prediction,
            self._iou_confusion_matrix_per_sequence[sequence_id],
        )

        # 2. Accumulate tube areas for STQ Association Quality (AQ)
        instance_label = y_true & self._bit_mask
        label_mask = np.zeros_like(semantic_label, dtype=bool)
        prediction_mask = np.zeros_like(semantic_prediction, dtype=bool)

        for things_class_id in self._things_list:
            label_mask = np.logical_or(label_mask, semantic_label == things_class_id)
            prediction_mask = np.logical_or(prediction_mask, semantic_prediction == things_class_id)

        is_crowd = np.logical_and(instance_label == 0, label_mask)
        label_mask = np.logical_and(label_mask, np.logical_not(is_crowd))
        prediction_mask = np.logical_and(prediction_mask, np.logical_not(is_crowd))

        _update_dict_stats(self._predictions[sequence_id], y_pred[prediction_mask])
        _update_dict_stats(self._ground_truth[sequence_id], y_true[label_mask])

        non_crowd_intersection = np.logical_and(label_mask, prediction_mask)
        intersection_ids = (
            y_true[non_crowd_intersection] * self._offset + y_pred[non_crowd_intersection]
        )
        _update_dict_stats(self._intersections[sequence_id], intersection_ids)

        # 3. Accumulate frame-level overlaps and lifespans for PAT (PQ & TQ)
        u_gt_f, c_gt_f = np.unique(y_true, return_counts=True)
        u_pr_f, c_pr_f = np.unique(y_pred, return_counts=True)
        inter_id_f = y_true * self._offset + y_pred
        u_in_f, c_in_f = np.unique(inter_id_f, return_counts=True)

        gt_areas_f = dict(zip(u_gt_f, c_gt_f))
        pr_areas_f = dict(zip(u_pr_f, c_pr_f))
        in_areas_f = dict(zip(u_in_f, c_in_f))

        void_id = self._ignore_label << self._label_bit_shift
        matched_gts_this_frame = set()
        matched_prs_this_frame = set()

        for i_id, i_area in in_areas_f.items():
            g_id, p_id = int(i_id // self._offset), int(i_id % self._offset)
            gc, pc = int(self.get_semantic(g_id)), int(self.get_semantic(p_id))
            if gc != pc or pc == self._ignore_label or gc >= self._num_classes:
                continue

            v_overlap = in_areas_f.get(void_id * self._offset + p_id, 0)
            union = gt_areas_f[g_id] + pr_areas_f[p_id] - i_area - v_overlap
            iou = float(i_area / max(union, _EPSILON))

            if i_area > 0:
                self._frame_spatial_overlaps[sequence_id][frame_idx][(g_id, p_id)] = iou

            if iou > 0.5:
                self._pq_stat_per_sequence[sequence_id][gc, 0] += iou  # iou_sum
                self._pq_stat_per_sequence[sequence_id][gc, 1] += 1  # tp
                matched_gts_this_frame.add(g_id)
                matched_prs_this_frame.add(p_id)

        for g_id in u_gt_f:
            gc = int(self.get_semantic(int(g_id)))
            if gc in self._things_list and gc != self._ignore_label and gc < self._num_classes:
                self._gt_track_lifespans[sequence_id][int(g_id)].add(frame_idx)

        for g_id in u_gt_f:
            gc = int(self.get_semantic(int(g_id)))
            if (
                int(g_id) not in matched_gts_this_frame
                and gc != self._ignore_label
                and gc < self._num_classes
            ):
                self._pq_stat_per_sequence[sequence_id][gc, 2] += 1  # fn

        for p_id in u_pr_f:
            pc = int(self.get_semantic(int(p_id)))
            if (
                int(p_id) not in matched_prs_this_frame
                and pc != self._ignore_label
                and pc < self._num_classes
            ):
                v_overlap = in_areas_f.get(void_id * self._offset + int(p_id), 0)
                if (v_overlap / pr_areas_f[p_id]) <= 0.5:
                    self._pq_stat_per_sequence[sequence_id][pc, 3] += 1  # fp

    def result(self) -> Dict[str, Any]:
        """Compute per-sequence and micro-averaged global STQ and PAT summaries."""
        per_seq: Dict[str, Dict[str, float]] = {}
        total_pq_stats = np.zeros((self._num_classes, 4))
        global_confusion = np.zeros((self._matrix_size, self._matrix_size), dtype=np.float64)

        global_aq_sum = 0.0
        global_tubes = 0
        global_tq_sum = 0.0
        global_gt_tracks = 0

        for sid in self._sequence_length:
            seq_conf = self._iou_confusion_matrix_per_sequence[sid].copy()
            removal_matrix = np.zeros_like(seq_conf)
            removal_matrix[self._include_indices, :] = 1.0
            seq_conf *= removal_matrix
            global_confusion += seq_conf

            seq_iou = self._iou_math(seq_conf)
            seq_pq, seq_sq, seq_rq = self._pq_math(self._pq_stat_per_sequence[sid])
            total_pq_stats += self._pq_stat_per_sequence[sid]

            aq_s, n_tubes = self._aq_math(sid)
            global_aq_sum += aq_s
            global_tubes += n_tubes
            seq_aq = aq_s / max(n_tubes, _EPSILON)

            tq_s, n_tracks = self._tq_math(sid)
            global_tq_sum += tq_s
            global_gt_tracks += n_tracks
            seq_tq = tq_s / max(n_tracks, _EPSILON)

            per_seq[str(sid)] = {
                "STQ": float(np.sqrt(seq_aq * seq_iou)),
                "PAT": float((2 * seq_pq * seq_tq) / max(seq_pq + seq_tq, _EPSILON)),
                "AQ": float(seq_aq),
                "IoU": float(seq_iou),
                "TQ": float(seq_tq),
                "PQ": float(seq_pq),
                "SQ": float(seq_sq),
                "RQ": float(seq_rq),
            }

        global_pq, global_sq, global_rq = self._pq_math(total_pq_stats)
        global_iou = self._iou_math(global_confusion)
        global_aq = global_aq_sum / max(global_tubes, _EPSILON)
        global_tq = global_tq_sum / max(global_gt_tracks, _EPSILON)

        return {
            "summary": {
                "STQ": float(np.sqrt(global_aq * global_iou)),
                "PAT": float((2 * global_pq * global_tq) / max(global_pq + global_tq, _EPSILON)),
                "AQ": float(global_aq),
                "IoU": float(global_iou),
                "TQ": float(global_tq),
                "PQ": float(global_pq),
                "SQ": float(global_sq),
                "RQ": float(global_rq),
            },
            "per_sequence": per_seq,
        }

    def _tq_math(self, sid: int) -> tuple[float, int]:
        """Compute Tracking Quality `TQ` (Hurtado et al., 2025, Section IV-A, Eqs. 9-11)."""
        tq_sum = 0.0
        lifespans = self._gt_track_lifespans[sid]
        valid_gt_ids = [
            tid for tid in lifespans.keys() if self.get_semantic(tid) != self._ignore_label
        ]

        for tid in valid_gt_ids:
            frames = sorted(lifespans[tid])
            track_len = len(frames)
            if track_len == 0:
                continue

            candidate_p_ids = set()
            for f in frames:
                for (g_id, p_id), iou in self._frame_spatial_overlaps[sid][f].items():
                    if g_id == tid and iou > 0.5:
                        candidate_p_ids.add(p_id)

            as_g_accumulator = 0.0
            for p_id in candidate_p_ids:
                tpa = 0
                iou_sum = 0.0
                for f in frames:
                    iou_f = self._frame_spatial_overlaps[sid][f].get((tid, p_id), 0.0)
                    if iou_f > 0.5:
                        tpa += 1
                        iou_sum += iou_f

                if tpa > 0:
                    avg_iou_p = iou_sum / tpa
                    as_g_accumulator += tpa * avg_iou_p

            as_g = as_g_accumulator / track_len

            ids_count = 0
            for i in range(len(frames) - 1):
                f_curr, f_next = frames[i], frames[i + 1]

                m_curr = None
                max_iou_curr = 0.5
                for (g_id, p_id), iou in self._frame_spatial_overlaps[sid][f_curr].items():
                    if g_id == tid and iou > max_iou_curr:
                        max_iou_curr = iou
                        m_curr = p_id

                m_next = None
                max_iou_next = 0.5
                for (g_id, p_id), iou in self._frame_spatial_overlaps[sid][f_next].items():
                    if g_id == tid and iou > max_iou_next:
                        max_iou_next = iou
                        m_next = p_id

                if m_curr is None or m_next is None or m_curr != m_next:
                    ids_count += 1

            n_ids = max(track_len - 1, 1)
            tq_g = np.sqrt(max(0.0, 1.0 - (ids_count / n_ids)) * as_g)
            tq_sum += float(tq_g)

        return tq_sum, len(valid_gt_ids)

    def _pq_math(self, s: np.ndarray) -> tuple[float, float, float]:
        isum, tp, fn, fp = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        sq = np.divide(isum, tp, out=np.zeros_like(tp), where=tp > 0)
        rq = np.divide(
            tp, tp + 0.5 * fn + 0.5 * fp, out=np.zeros_like(tp), where=(tp + fn + fp) > 0
        )
        valid_classes = (tp + fn + fp) > 0
        if not valid_classes.any():
            return 0.0, 0.0, 0.0
        return (
            float(np.mean(sq[valid_classes] * rq[valid_classes])),
            float(np.mean(sq[valid_classes])),
            float(np.mean(rq[valid_classes])),
        )

    def _iou_math(self, conf: np.ndarray) -> float:
        intersections = conf.diagonal()
        fps = conf.sum(axis=0) - intersections
        fns = conf.sum(axis=1) - intersections
        unions = intersections + fps + fns
        valid_classes = unions > 0
        if not valid_classes.any():
            return 0.0
        ious = intersections[valid_classes] / np.maximum(unions[valid_classes], _EPSILON)
        return float(np.mean(ious))

    def _aq_math(self, sid: int) -> tuple[float, int]:
        outer_sum = 0.0
        predictions = self._predictions[sid]
        ground_truth = self._ground_truth[sid]
        intersections = self._intersections[sid]

        for gt_id, gt_size in ground_truth.items():
            inner_sum = 0.0
            for pr_id, pr_size in predictions.items():
                tpa_key = self._offset * gt_id + pr_id
                if tpa_key in intersections:
                    tpa = intersections[tpa_key]
                    fpa = pr_size - tpa
                    fna = gt_size - tpa
                    inner_sum += tpa * (tpa / (tpa + fpa + fna))
            outer_sum += 1.0 / gt_size * inner_sum
        return float(outer_sum), len(ground_truth)
