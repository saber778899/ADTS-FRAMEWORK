# vim: expandtab:ts=4:sw=4


class TrackState:
    """Enumeration type for single-target track lifecycle states."""

    Tentative = 1
    Confirmed = 2
    Deleted = 3


class Track:
    """A single target track with 8D kinematic state [x, y, a, h, vx, vy, va, vh]^T
    and bounded-memory quality / window metadata (Section V-B & V-C, Algorithm 1).
    """

    def __init__(self, mean, covariance, track_id, n_init, max_age, feature=None, q_init=0.50):
        self.mean = mean
        self.covariance = covariance
        self.track_id = track_id
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.quality = float(q_init)
        self.memory_window = 3

        self.state = TrackState.Tentative
        self.features = []
        if feature is not None:
            self.features.append(feature)

        self._n_init = n_init
        self._max_age = max_age

    def to_tlwh(self):
        """Get current position in `(top left x, top left y, width, height)` format."""
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    def to_tlbr(self):
        """Get current position in `(min x, min y, max x, max y)` format."""
        ret = self.to_tlwh()
        ret[2:] = ret[:2] + ret[2:]
        return ret

    def increment_age(self):
        self.age += 1
        self.time_since_update += 1

    def predict(self, kf):
        """Algorithm 1 lines 2-3: predict state & covariance, increment tau_i, update L_i^t."""
        self.increment_age()
        if hasattr(kf, 'compute_memory_window'):
            self.mean, self.covariance = kf.predict(
                self.mean,
                self.covariance,
                track_id=self.track_id,
                time_since_update=self.time_since_update,
            )
            self.memory_window = kf.compute_memory_window(
                self.track_id, self.time_since_update
            )
            self.quality = kf.get_track_quality(self.track_id)
        else:
            self.mean, self.covariance = kf.predict(self.mean, self.covariance)

    def update(self, kf, detection):
        """Algorithm 1 lines 14-15: Kalman measurement update, velocity smoothing,
        appearance gallery update, quality increment, and confirmation check."""
        prev_tau = self.time_since_update
        if hasattr(kf, 'compute_memory_window'):
            self.mean, self.covariance = kf.update(
                self.mean,
                self.covariance,
                detection.to_xyah(),
                track_id=self.track_id,
                appearance_feature=detection.feature,
                time_since_update=prev_tau,
            )
            self.quality = kf.get_track_quality(self.track_id)
        else:
            self.mean, self.covariance = kf.update(
                self.mean, self.covariance, detection.to_xyah()
            )

        if detection.feature is not None:
            self.features.append(detection.feature)

        self.hits += 1
        self.time_since_update = 0
        if self.state == TrackState.Tentative and self.hits >= self._n_init:
            self.state = TrackState.Confirmed

    def mark_missed(self, kf=None):
        """Algorithm 1 lines 18-19: decay quality Q_i^t and delete if tentative or tau_i > T_i."""
        if kf is not None and hasattr(kf, 'decay_quality_unmatched'):
            self.quality = kf.decay_quality_unmatched(self.track_id)
            if self.state == TrackState.Tentative:
                self.state = TrackState.Deleted
            elif not kf.should_keep_track(self.track_id, self.time_since_update):
                self.state = TrackState.Deleted
        else:
            if self.state == TrackState.Tentative:
                self.state = TrackState.Deleted
            elif self.time_since_update > self._max_age:
                self.state = TrackState.Deleted

    def is_tentative(self):
        """Returns True if this track is tentative (unconfirmed)."""
        return self.state == TrackState.Tentative

    def is_confirmed(self):
        """Returns True if this track is confirmed."""
        return self.state == TrackState.Confirmed

    def is_deleted(self):
        """Returns True if this track is deleted."""
        return self.state == TrackState.Deleted
