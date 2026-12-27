# vim: expandtab:ts=4:sw=4
from __future__ import absolute_import
import numpy as np
from . import kalman_filter
from . import linear_assignment
from . import iou_matching
from .track import Track


class Tracker:
    """AstroTracNet online multi-object tracker implementing Algorithm 1 (Section V).

    When `use_simple_stable=True` (default in AstroSort), runs:
      - AdaptiveMemoryKalmanFilter (Eqs. (21)-(28))
      - Three-tier Trajectory Stability-Based Hierarchical Matching (Section V-C, Algorithm 1)
      - Confidence-gated new tentative track initialization (c_z >= delta_init)
    When `use_simple_stable=False`, falls back to standard DeepSORT baseline mode.
    """

    def __init__(
        self,
        metric,
        max_iou_distance=0.7,
        max_age=30,
        n_init=3,
        use_simple_stable=True,
        # AdaptiveMemoryKalmanFilter parameters (Table IV defaults)
        alpha=0.7,
        rho_v=0.5,
        l_min=3,
        l_max=10,
        q_init=0.50,
        delta_q_pos=0.10,
        gamma=0.90,
        eta=0.15,
        beta_0=0.6,
        lambda_q=0.3,
        lambda_tau=0.05,
        hard_gate_multiplier=2.5,
        m_max=10,
        rho_a=0.3,
        t_base=30,
        t_q=30.0,
        t_s=20.0,
        s_thresh=0.6,
        # Stability-Based Hierarchical Matching parameters (Table IV defaults)
        theta_stab=0.70,
        theta_norm=0.60,
        theta_unst=0.40,
        h_stab=5,
        q_stab=0.7,
        tau_stab=3,
        q_norm=0.4,
        delta_init=0.5,
        # Legacy keyword aliases
        max_history_length=60,
        velocity_weight=None,
        appearance_weight=None,
        time_since_update_threshold=None,
    ):
        self.metric = metric
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.use_simple_stable = use_simple_stable

        self.theta_stab = float(theta_stab)
        self.theta_norm = float(theta_norm)
        self.theta_unst = float(theta_unst)
        self.h_stab = int(h_stab)
        self.q_stab = float(q_stab)
        self.tau_stab = int(tau_stab)
        self.q_norm = float(q_norm)
        self.delta_init = float(delta_init)
        self.q_init = float(q_init)

        if use_simple_stable:
            self.kf = kalman_filter.AdaptiveMemoryKalmanFilter(
                alpha=alpha,
                rho_v=rho_v,
                l_min=l_min,
                l_max=l_max,
                q_init=q_init,
                delta_q_pos=delta_q_pos,
                gamma=gamma,
                eta=eta,
                beta_0=beta_0,
                lambda_q=lambda_q,
                lambda_tau=lambda_tau,
                hard_gate_multiplier=hard_gate_multiplier,
                m_max=m_max,
                rho_a=rho_a,
                t_base=t_base,
                t_q=t_q,
                t_s=t_s,
                s_thresh=s_thresh,
                max_history_length=max_history_length,
                velocity_weight=velocity_weight,
                appearance_weight=appearance_weight,
                time_since_update_threshold=time_since_update_threshold,
            )
        else:
            self.kf = kalman_filter.KalmanFilter()

        self.tracks = []
        self._next_id = 1

    def predict(self):
        """Algorithm 1 lines 1-4: predict all active tracks, increment tau_i, update L_i^t."""
        for track in self.tracks:
            track.predict(self.kf)

    def increment_ages(self):
        for track in self.tracks:
            track.increment_age()
            track.mark_missed(self.kf if self.use_simple_stable else None)
        self._purge_deleted_tracks()

    def _purge_deleted_tracks(self):
        deleted_ids = [t.track_id for t in self.tracks if t.is_deleted()]
        self.tracks = [t for t in self.tracks if not t.is_deleted()]
        if self.use_simple_stable:
            for tid in deleted_ids:
                self.kf.clean_track_data(tid)

    def update(self, detections):
        """Algorithm 1 lines 5-22: hierarchical matching, matched update, unmatched decay/pruning,
        and confidence-gated tentative track initialization."""
        matches, unmatched_tracks, unmatched_detections = self._match(detections)

        # Algorithm 1 lines 13-16: update matched tracks
        for track_idx, detection_idx in matches:
            self.tracks[track_idx].update(self.kf, detections[detection_idx])

        # Algorithm 1 lines 17-20: decay Q_i^t and terminate tracks exceeding T_i
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed(self.kf if self.use_simple_stable else None)

        # Algorithm 1 line 21: initialize tentative tracks for remaining detections with c_z >= delta_init
        for detection_idx in unmatched_detections:
            det = detections[detection_idx]
            if (not self.use_simple_stable) or (det.confidence >= self.delta_init):
                self._initiate_track(det)

        self._purge_deleted_tracks()

        # Maintain compatibility with NN distance metric gallery for legacy mode
        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        features, targets = [], []
        for track in self.tracks:
            if not track.is_confirmed():
                continue
            features += track.features
            targets += [track.track_id for _ in track.features]
            track.features = []
        if features:
            self.metric.partial_fit(
                np.asarray(features), np.asarray(targets), active_targets
            )
        else:
            self.metric.partial_fit(
                np.empty((0, 0)), np.empty((0,), dtype=int), active_targets
            )

    def _match(self, detections):
        if self.use_simple_stable:
            def fused_cost_metric(tracks, dets, track_indices, detection_indices):
                measurements = np.asarray([dets[j].to_xyah() for j in detection_indices])
                appearance_features = [dets[j].feature for j in detection_indices]
                cost_matrix = np.empty((len(track_indices), len(detection_indices)), dtype=np.float64)
                for row, track_idx in enumerate(track_indices):
                    track = tracks[track_idx]
                    cost_matrix[row, :] = self.kf.compute_fused_cost(
                        track.mean,
                        track.covariance,
                        measurements,
                        appearance_features,
                        track_id=track.track_id,
                        time_since_update=track.time_since_update,
                        gated_cost=linear_assignment.INFTY_COST,
                    )
                return cost_matrix

            # Algorithm 1 lines 5-12: partition ALL active tracks into 3 tiers & match hierarchically
            return linear_assignment.stability_hierarchical_matching(
                fused_cost_metric,
                self.tracks,
                detections,
                track_indices=list(range(len(self.tracks))),
                detection_indices=list(range(len(detections))),
                kf=self.kf,
                theta_stab=self.theta_stab,
                theta_norm=self.theta_norm,
                theta_unst=self.theta_unst,
                h_stab=self.h_stab,
                q_stab=self.q_stab,
                tau_stab=self.tau_stab,
                q_norm=self.q_norm,
            )

        # Standard DeepSORT matching path (use_simple_stable=False)
        def gated_metric(tracks, dets, track_indices, detection_indices):
            features = np.array([dets[i].feature for i in detection_indices])
            targets = np.array([tracks[i].track_id for i in track_indices])
            cost_matrix = self.metric.distance(features, targets)
            cost_matrix = linear_assignment.gate_cost_matrix(
                self.kf, cost_matrix, tracks, dets, track_indices, detection_indices
            )
            return cost_matrix

        confirmed_tracks = [i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [i for i, t in enumerate(self.tracks) if not t.is_confirmed()]

        matches_a, unmatched_tracks_a, unmatched_detections = (
            linear_assignment.matching_cascade(
                gated_metric,
                self.metric.matching_threshold,
                self.max_age,
                self.tracks,
                detections,
                confirmed_tracks,
            )
        )

        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a if self.tracks[k].time_since_update == 1
        ]
        unmatched_tracks_a = [
            k for k in unmatched_tracks_a if self.tracks[k].time_since_update != 1
        ]
        matches_b, unmatched_tracks_b, unmatched_detections = (
            linear_assignment.min_cost_matching(
                iou_matching.iou_cost,
                self.max_iou_distance,
                self.tracks,
                detections,
                iou_track_candidates,
                unmatched_detections,
            )
        )

        matches = matches_a + matches_b
        unmatched_tracks = list(set(unmatched_tracks_a + unmatched_tracks_b))
        return matches, unmatched_tracks, unmatched_detections

    def _initiate_track(self, detection):
        mean, covariance = self.kf.initiate(detection.to_xyah())
        track_id = self._next_id
        track = Track(
            mean,
            covariance,
            track_id,
            self.n_init,
            self.max_age,
            detection.feature,
            q_init=self.q_init,
        )
        if self.use_simple_stable:
            self.kf.initiate_track_state(track_id, mean, appearance_feature=detection.feature)
        self.tracks.append(track)
        self._next_id += 1
