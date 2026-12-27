# vim: expandtab:ts=4:sw=4
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.linalg


"""
Table for the 0.95 quantile of the chi-square distribution with N degrees of
freedom (contains values for N=1, ..., 9). Taken from MATLAB/Octave's chi2inv
function and used as Mahalanobis gating threshold.
"""
chi2inv95 = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919,
}


class KalmanFilter(object):
    """Standard linear-Gaussian constant-velocity Kalman filter (Eqs. (15)-(20)).

    The 8-dimensional kinematic state space

        x_t = [x, y, a, h, vx, vy, va, vh]^T

    contains bounding-box center (x, y), aspect ratio a, height h, and their
    frame-to-frame rates of change.
    """

    def __init__(self):
        ndim, dt = 4, 1.0

        # Constant-velocity state transition matrix F_t (8x8) and observation matrix H_t (4x8)
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)

        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement):
        """Create track from unassociated measurement z = [x, y, a, h]."""
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean, covariance):
        """Run standard Kalman filter prediction step (Eqs. (16)-(17))."""
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3],
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = np.dot(self._motion_mat, mean)
        covariance = np.linalg.multi_dot((
            self._motion_mat, covariance, self._motion_mat.T
        )) + motion_cov
        return mean, covariance

    def project(self, mean, covariance):
        """Project state distribution to measurement space: H_t x, H_t P H_t^T + R_t."""
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))

        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot((
            self._update_mat, covariance, self._update_mat.T
        ))
        return mean, covariance + innovation_cov

    def update(self, mean, covariance, measurement):
        """Run standard Kalman filter measurement update step (Eqs. (18)-(20))."""
        projected_mean, projected_cov = self.project(mean, covariance)

        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False
        )
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            np.dot(covariance, self._update_mat.T).T,
            check_finite=False,
        ).T
        innovation = measurement - projected_mean

        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot((
            kalman_gain, projected_cov, kalman_gain.T
        ))
        return new_mean, new_covariance

    def gating_distance(self, mean, covariance, measurements, only_position=False):
        """Compute squared Mahalanobis distance d_M^2 between predicted state and measurements."""
        mean, covariance = self.project(mean, covariance)
        if only_position:
            mean, covariance = mean[:2], covariance[:2, :2]
            measurements = measurements[:, :2]

        cholesky_factor = np.linalg.cholesky(covariance)
        d = measurements - mean
        z = scipy.linalg.solve_triangular(
            cholesky_factor, d.T, lower=True, check_finite=False, overwrite_b=True
        )
        squared_maha = np.sum(z * z, axis=0)
        return squared_maha


class AdaptiveMemoryKalmanFilter(KalmanFilter):
    """Adaptive Memory Window Kalman Filter (Section V-B, Eqs. (21)-(28), Table IV).

    Extends the standard linear-Gaussian Kalman recursion with bounded-memory
    engineering mechanisms tailored to microgravity cabin tracking:
      - Dynamic trajectory quality Q_i^t (Eq. (21))
      - Adaptive historical memory window L_i^t in [L_min, L_max] (Eq. (22))
      - Exponentially weighted velocity smoothing over L_i^t (Eq. (23))
      - Temporally decayed cosine appearance similarity over circular gallery (Eqs. (24)-(25))
      - Quality- and time-adaptive distance fusion with chi-square normalization (Eqs. (26)-(27))
      - Adaptive track lifetime threshold T_i (Eq. (28))
    """

    def __init__(
        self,
        alpha: float = 0.7,
        rho_v: float = 0.5,
        l_min: int = 3,
        l_max: int = 10,
        q_init: float = 0.50,
        delta_q_pos: float = 0.10,
        gamma: float = 0.90,
        eta: float = 0.15,
        beta_0: float = 0.6,
        lambda_q: float = 0.3,
        lambda_tau: float = 0.05,
        tau_chi2: float = chi2inv95[4],
        hard_gate_multiplier: float = 2.5,
        m_max: int = 10,
        rho_a: float = 0.3,
        t_base: int = 30,
        t_q: float = 30.0,
        t_s: float = 20.0,
        s_thresh: float = 0.6,
        eps: float = 1e-8,
        max_history_length: int = 60,
        # Legacy keyword aliases kept for backward compatibility
        velocity_weight: Optional[float] = None,
        appearance_weight: Optional[float] = None,
        time_since_update_threshold: Optional[int] = None,
    ):
        super().__init__()

        # Core Table IV hyperparameters
        self.alpha = float(velocity_weight) if velocity_weight is not None else float(alpha)
        self.rho_v = float(rho_v)
        self.l_min = int(l_min)
        self.l_max = int(l_max)

        self.q_init = float(q_init)
        self.delta_q_pos = float(delta_q_pos)
        self.gamma = float(gamma)
        self.eta = float(eta)

        self.beta_0 = float(appearance_weight) if appearance_weight is not None else float(beta_0)
        self.lambda_q = float(lambda_q)
        self.lambda_tau = float(lambda_tau)
        self.tau_chi2 = float(tau_chi2)
        self.hard_gate_multiplier = float(hard_gate_multiplier)

        self.m_max = int(m_max)
        self.rho_a = float(rho_a)
        self.eps = float(eps)

        self.t_base = int(time_since_update_threshold) if time_since_update_threshold is not None else int(t_base)
        self.t_q = float(t_q)
        self.t_s = float(t_s)
        self.s_thresh = float(s_thresh)

        self.max_history_length = int(max(max_history_length, self.l_max))

        # Per-track bounded-memory state stores
        self.history: Dict[int, List[np.ndarray]] = {}
        self.velocities: Dict[int, List[np.ndarray]] = {}
        self.appearances: Dict[int, List[np.ndarray]] = {}
        self.track_quality: Dict[int, float] = {}
        self.best_similarity: Dict[int, float] = {}
        self.memory_windows: Dict[int, int] = {}
        self.current_frame = 0

    @staticmethod
    def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        vec = np.asarray(vec, dtype=np.float64).reshape(-1)
        return vec / (np.linalg.norm(vec) + eps)

    def initiate_track_state(
        self,
        track_id: int,
        mean: np.ndarray,
        appearance_feature: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize bounded-memory quality, velocity, and gallery buffers for a new track."""
        self.history[track_id] = [np.asarray(mean, dtype=np.float64).copy()]
        self.velocities[track_id] = []
        self.appearances[track_id] = []
        if appearance_feature is not None:
            self.appearances[track_id].append(self._l2_normalize(appearance_feature, self.eps))
        self.track_quality[track_id] = self.q_init
        self.best_similarity[track_id] = 0.0
        self.memory_windows[track_id] = self.compute_memory_window(track_id, time_since_update=0)

    def get_track_quality(self, track_id: int) -> float:
        """Return bounded trajectory quality score Q_i^t in [0, 1]."""
        return float(self.track_quality.get(track_id, self.q_init))

    def update_quality_matched(self, track_id: int) -> float:
        """Eq. (21) matched branch: Q_i^t = min(1, Q_i^{t-1} + Delta Q^+)."""
        q_prev = self.get_track_quality(track_id)
        q_new = min(1.0, q_prev + self.delta_q_pos)
        self.track_quality[track_id] = q_new
        return q_new

    def decay_quality_unmatched(self, track_id: int) -> float:
        """Eq. (21) unmatched branch: Q_i^t = Q_i^{t-1} * gamma."""
        q_prev = self.get_track_quality(track_id)
        q_new = q_prev * self.gamma
        self.track_quality[track_id] = q_new
        return q_new

    def compute_memory_window(self, track_id: int, time_since_update: int = 0) -> int:
        """Eq. (22): L_i^t = round(L_min + (L_max - L_min) * Q_i^t * exp(-eta * tau_i))."""
        q = self.get_track_quality(track_id)
        tau = max(0, int(time_since_update))
        raw_len = self.l_min + (self.l_max - self.l_min) * q * math.exp(-self.eta * tau)
        win_len = int(np.clip(round(raw_len), self.l_min, self.l_max))
        self.memory_windows[track_id] = win_len
        return win_len

    def smooth_velocity(
        self,
        track_id: int,
        instantaneous_velocity: np.ndarray,
        time_since_update: int = 0,
    ) -> np.ndarray:
        """Eq. (23): v_i^t = alpha * v_hat_i^t + (1 - alpha) * sum_{j=1}^{L_i^t} w_j^{(v)} v_i^{t-j}."""
        inst_vel = np.asarray(instantaneous_velocity, dtype=np.float64)
        hist = self.velocities.get(track_id, [])
        if not hist:
            return inst_vel

        win_len = self.memory_windows.get(
            track_id, self.compute_memory_window(track_id, time_since_update)
        )
        l_eff = min(win_len, len(hist))
        if l_eff <= 0:
            return inst_vel

        # j = 1 corresponds to the most recent prior velocity v_i^{t-1} (hist[-1])
        j_idx = np.arange(1, l_eff + 1, dtype=np.float64)
        weights = np.exp(-self.rho_v * j_idx)
        weights /= weights.sum()

        recent_vels = np.asarray(hist[-l_eff:][::-1], dtype=np.float64)  # shape (l_eff, 4)
        historical_avg = np.dot(weights, recent_vels)
        return self.alpha * inst_vel + (1.0 - self.alpha) * historical_avg

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        track_id: Optional[int] = None,
        time_since_update: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Algorithm 1 lines 2-3: standard Kalman prediction (Eqs. (16)-(17)) and window update."""
        mean_pred, covariance_pred = super().predict(mean, covariance)
        if track_id is not None and time_since_update is not None:
            self.compute_memory_window(track_id, time_since_update)
        return mean_pred, covariance_pred

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
        track_id: Optional[int] = None,
        appearance_feature: Optional[np.ndarray] = None,
        time_since_update: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Algorithm 1 lines 14-15: Kalman update (Eqs. (18)-(20)), velocity smoothing (Eq. (23)),
        appearance gallery update, and quality update (Eq. (21))."""
        new_mean, new_covariance = super().update(mean, covariance, measurement)

        if track_id is not None:
            if track_id not in self.history:
                self.initiate_track_state(track_id, new_mean, appearance_feature=None)

            # Eq. (23): low-pass velocity smoothing over adaptive window L_i^t
            smoothed_vel = self.smooth_velocity(track_id, new_mean[4:8], time_since_update)
            new_mean[4:8] = smoothed_vel

            self.velocities[track_id].append(smoothed_vel.copy())
            if len(self.velocities[track_id]) > self.max_history_length:
                self.velocities[track_id].pop(0)

            self.history[track_id].append(new_mean.copy())
            if len(self.history[track_id]) > self.max_history_length:
                self.history[track_id].pop(0)

            # Circular appearance gallery update (capacity M_max = 10) and best-similarity tracking
            if appearance_feature is not None:
                norm_feat = self._l2_normalize(appearance_feature, self.eps)
                if self.appearances[track_id]:
                    sim = self.compute_similarity_score(track_id, norm_feat, time_since_update)
                    self.best_similarity[track_id] = max(
                        self.best_similarity.get(track_id, 0.0), sim
                    )
                self.appearances[track_id].append(norm_feat)
                if len(self.appearances[track_id]) > self.m_max:
                    self.appearances[track_id].pop(0)

            # Eq. (21): matched trajectory quality increment
            self.update_quality_matched(track_id)

        return new_mean, new_covariance

    def compute_similarity_score(
        self,
        track_id: int,
        appearance_feature: Optional[np.ndarray],
        time_since_update: int = 0,
    ) -> float:
        """Eqs. (24)-(25): temporally weighted cosine similarity over effective gallery M_i^t."""
        gallery = self.appearances.get(track_id)
        if not gallery or appearance_feature is None:
            return 0.5

        a_new = np.asarray(appearance_feature, dtype=np.float64).reshape(-1)
        a_new_norm = np.linalg.norm(a_new)

        win_len = self.memory_windows.get(
            track_id, self.compute_memory_window(track_id, time_since_update)
        )
        m_eff = min(win_len, len(gallery), self.m_max)
        if m_eff <= 0:
            return 0.5

        # j = 1 is the most recent stored appearance vector gallery[-1]
        recent_gallery = gallery[-m_eff:][::-1]
        sims = np.empty(m_eff, dtype=np.float64)
        for idx, a_j in enumerate(recent_gallery):
            denom = np.linalg.norm(a_j) * a_new_norm + self.eps
            sims[idx] = float(np.dot(a_j, a_new) / denom)

        j_idx = np.arange(1, m_eff + 1, dtype=np.float64)
        weights = np.exp(-self.rho_a * j_idx)
        weights /= weights.sum()
        return float(np.dot(weights, sims))

    def compute_adaptive_motion_weight(
        self, track_id: int, time_since_update: int = 0
    ) -> float:
        """Eq. (27): beta(Q_i^t, tau_i) = clip_{[0.1, 0.9]}((1 - beta_0) + lambda_Q*(Q_i^t - 0.5) - lambda_tau*tau_i)."""
        q = self.get_track_quality(track_id)
        tau = max(0, int(time_since_update))
        raw_beta = (1.0 - self.beta_0) + self.lambda_q * (q - 0.5) - self.lambda_tau * tau
        return float(np.clip(raw_beta, 0.1, 0.9))

    def get_combined_distance(
        self,
        mahalanobis_distance: float,
        appearance_distance: float,
        track_id: int,
        time_since_update: int = 0,
        gated_cost: float = 1e5,
    ) -> float:
        """Eqs. (26)-(27): fuse chi-square-normalized Mahalanobis distance and appearance distance."""
        if mahalanobis_distance > self.hard_gate_multiplier * self.tau_chi2:
            return gated_cost
        d_m2_tilde = mahalanobis_distance / self.tau_chi2
        beta = self.compute_adaptive_motion_weight(track_id, time_since_update)
        return float(beta * d_m2_tilde + (1.0 - beta) * appearance_distance)

    def compute_fused_cost(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        appearance_features: Optional[List[np.ndarray]],
        track_id: int,
        time_since_update: int = 0,
        gated_cost: float = 1e5,
    ) -> np.ndarray:
        """Compute fused association cost vector d_C(i, z) (Eqs. (24)-(27)) for one track vs. N detections."""
        maha_distances = super().gating_distance(mean, covariance, measurements, only_position=False)
        if appearance_features is None or track_id not in self.appearances:
            costs = maha_distances / self.tau_chi2
            costs[maha_distances > self.hard_gate_multiplier * self.tau_chi2] = gated_cost
            return costs

        beta = self.compute_adaptive_motion_weight(track_id, time_since_update)
        hard_limit = self.hard_gate_multiplier * self.tau_chi2
        fused_costs = np.empty(len(measurements), dtype=np.float64)
        for j, feat in enumerate(appearance_features):
            d_m2 = float(maha_distances[j])
            if d_m2 > hard_limit:
                fused_costs[j] = gated_cost
            else:
                s_bar = self.compute_similarity_score(track_id, feat, time_since_update)
                d_a = 1.0 - s_bar
                d_m2_tilde = d_m2 / self.tau_chi2
                fused_costs[j] = beta * d_m2_tilde + (1.0 - beta) * d_a
        return fused_costs

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False,
        track_id: Optional[int] = None,
        appearance_features: Optional[List[np.ndarray]] = None,
        time_since_update: int = 0,
    ) -> np.ndarray:
        """Return fused cost d_C(i, z) when track_id and appearance_features are given, else d_M^2."""
        if track_id is not None and appearance_features is not None and not only_position:
            return self.compute_fused_cost(
                mean, covariance, measurements, appearance_features, track_id, time_since_update
            )
        return super().gating_distance(mean, covariance, measurements, only_position)

    def compute_track_lifetime(self, track_id: int) -> float:
        """Eq. (28): T_i = T_base + T_Q * Q_i^t + T_S * max(0, (S_bar_i^max - S_thresh) / (1 - S_thresh))."""
        q = self.get_track_quality(track_id)
        s_max = self.best_similarity.get(track_id, 0.0)
        sim_term = max(0.0, (s_max - self.s_thresh) / max(1.0 - self.s_thresh, 1e-8))
        return float(self.t_base + self.t_q * q + self.t_s * sim_term)

    def should_keep_track(self, track_id: int, time_since_update: int = 0) -> bool:
        """Return True iff miss count tau_i <= adaptive lifetime threshold T_i (Eq. (28))."""
        return float(time_since_update) <= self.compute_track_lifetime(track_id)

    def increment_frame(self) -> None:
        """Increment internal frame counter."""
        self.current_frame += 1

    def clean_track_data(self, track_id: int) -> None:
        """Release all bounded-memory buffers associated with a deleted track."""
        for storage in (
            self.history,
            self.velocities,
            self.appearances,
            self.track_quality,
            self.best_similarity,
            self.memory_windows,
        ):
            storage.pop(track_id, None)


# Backward-compatible alias
SimpleStableKalmanFilter = AdaptiveMemoryKalmanFilter
