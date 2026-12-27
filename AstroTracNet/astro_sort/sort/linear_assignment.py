# vim: expandtab:ts=4:sw=4
from __future__ import absolute_import
import numpy as np
from scipy.optimize import linear_sum_assignment as linear_assignment
from . import kalman_filter


INFTY_COST = 1e+5


def min_cost_matching(
    distance_metric,
    max_distance,
    tracks,
    detections,
    track_indices=None,
    detection_indices=None,
):
    """Solve gated linear assignment problem via the Hungarian algorithm."""
    if track_indices is None:
        track_indices = list(range(len(tracks)))
    if detection_indices is None:
        detection_indices = list(range(len(detections)))

    if len(detection_indices) == 0 or len(track_indices) == 0:
        return [], list(track_indices), list(detection_indices)

    cost_matrix = distance_metric(
        tracks, detections, track_indices, detection_indices
    )
    cost_matrix[cost_matrix > max_distance] = max_distance + 1e-5

    row_indices, col_indices = linear_assignment(cost_matrix)

    matches, unmatched_tracks, unmatched_detections = [], [], []
    for col, detection_idx in enumerate(detection_indices):
        if col not in col_indices:
            unmatched_detections.append(detection_idx)
    for row, track_idx in enumerate(track_indices):
        if row not in row_indices:
            unmatched_tracks.append(track_idx)
    for row, col in zip(row_indices, col_indices):
        track_idx = track_indices[row]
        detection_idx = detection_indices[col]
        if cost_matrix[row, col] > max_distance:
            unmatched_tracks.append(track_idx)
            unmatched_detections.append(detection_idx)
        else:
            matches.append((track_idx, detection_idx))
    return matches, unmatched_tracks, unmatched_detections


def partition_tracks_by_stability(
    tracks,
    track_indices,
    kf=None,
    h_stab=5,
    q_stab=0.7,
    tau_stab=3,
    q_norm=0.4,
):
    """Partition active tracks into three mutually exclusive stability tiers (Section V-C, Table IV).

    - Tier 1 (Stable, G_stab): confirmed, hits >= h_stab, Q_i^t >= q_stab, tau_i <= tau_stab.
    - Tier 2 (Normal, G_norm): confirmed, not in Tier 1, Q_i^t >= q_norm.
    - Tier 3 (Unstable / Tentative, G_unst): tentative tracks or confirmed tracks with Q_i^t < q_norm.
    """
    g_stab, g_norm, g_unst = [], [], []
    for idx in track_indices:
        track = tracks[idx]
        if kf is not None and hasattr(kf, 'get_track_quality'):
            q = kf.get_track_quality(track.track_id)
        else:
            q = getattr(track, 'quality', 0.5)

        if (
            track.is_confirmed()
            and track.hits >= h_stab
            and q >= q_stab
            and track.time_since_update <= tau_stab
        ):
            g_stab.append(idx)
        elif track.is_confirmed() and q >= q_norm:
            g_norm.append(idx)
        else:
            g_unst.append(idx)

    return g_stab, g_norm, g_unst


def stability_hierarchical_matching(
    distance_metric,
    tracks,
    detections,
    track_indices=None,
    detection_indices=None,
    kf=None,
    theta_stab=0.70,
    theta_norm=0.60,
    theta_unst=0.40,
    h_stab=5,
    q_stab=0.7,
    tau_stab=3,
    q_norm=0.4,
):
    """Three-tier Trajectory Stability-Based Hierarchical Matching (Section V-C, Algorithm 1 lines 5-12).

    Matches Tier 1 (Stable, gate theta_stab) -> Tier 2 (Normal, gate theta_norm)
    -> Tier 3 (Unstable/Tentative, gate theta_unst) sequentially over the fused cost
    matrix d_C(i, z), sorting each tier by ascending miss counter tau_i and removing
    matched detections after every stage.
    """
    if track_indices is None:
        track_indices = list(range(len(tracks)))
    if detection_indices is None:
        detection_indices = list(range(len(detections)))

    g_stab, g_norm, g_unst = partition_tracks_by_stability(
        tracks,
        track_indices,
        kf=kf,
        h_stab=h_stab,
        q_stab=q_stab,
        tau_stab=tau_stab,
        q_norm=q_norm,
    )

    matches = []
    unmatched_detections = list(detection_indices)
    matched_track_indices = set()

    tiers = [
        (g_stab, theta_stab),
        (g_norm, theta_norm),
        (g_unst, theta_unst),
    ]

    for tier_tracks, gate_threshold in tiers:
        if not tier_tracks or not unmatched_detections:
            continue
        # Algorithm 1 line 8: sort tier tracks by ascending miss counter tau_i
        sorted_tier = sorted(tier_tracks, key=lambda idx: tracks[idx].time_since_update)
        matches_tier, _, unmatched_detections = min_cost_matching(
            distance_metric,
            gate_threshold,
            tracks,
            detections,
            sorted_tier,
            unmatched_detections,
        )
        matches.extend(matches_tier)
        matched_track_indices.update(t_idx for t_idx, _ in matches_tier)

    unmatched_tracks = [idx for idx in track_indices if idx not in matched_track_indices]
    return matches, unmatched_tracks, unmatched_detections


def matching_cascade(
    distance_metric,
    max_distance,
    cascade_depth,
    tracks,
    detections,
    track_indices=None,
    detection_indices=None,
):
    """Standard DeepSORT cascade matching (retained for baseline/legacy mode)."""
    if track_indices is None:
        track_indices = list(range(len(tracks)))
    if detection_indices is None:
        detection_indices = list(range(len(detections)))

    unmatched_detections = list(detection_indices)
    matches = []
    for level in range(cascade_depth):
        if len(unmatched_detections) == 0:
            break

        track_indices_l = [
            k for k in track_indices if tracks[k].time_since_update == 1 + level
        ]
        if len(track_indices_l) == 0:
            continue

        matches_l, _, unmatched_detections = min_cost_matching(
            distance_metric,
            max_distance,
            tracks,
            detections,
            track_indices_l,
            unmatched_detections,
        )
        matches += matches_l
    unmatched_tracks = list(set(track_indices) - set(k for k, _ in matches))
    return matches, unmatched_tracks, unmatched_detections


def gate_cost_matrix(
    kf,
    cost_matrix,
    tracks,
    detections,
    track_indices,
    detection_indices,
    gated_cost=INFTY_COST,
    only_position=False,
):
    """Invalidate infeasible associations based on Kalman Mahalanobis gating."""
    if hasattr(kf, 'compute_fused_cost') and not only_position:
        measurements = np.asarray([detections[i].to_xyah() for i in detection_indices])
        appearance_features = [detections[i].feature for i in detection_indices]
        for row, track_idx in enumerate(track_indices):
            track = tracks[track_idx]
            cost_matrix[row, :] = kf.compute_fused_cost(
                track.mean,
                track.covariance,
                measurements,
                appearance_features,
                track_id=track.track_id,
                time_since_update=track.time_since_update,
                gated_cost=gated_cost,
            )
        return cost_matrix

    gating_dim = 2 if only_position else 4
    gating_threshold = kalman_filter.chi2inv95[gating_dim]
    measurements = np.asarray([detections[i].to_xyah() for i in detection_indices])
    for row, track_idx in enumerate(track_indices):
        track = tracks[track_idx]
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position
        )
        cost_matrix[row, gating_distance > gating_threshold] = gated_cost
    return cost_matrix
