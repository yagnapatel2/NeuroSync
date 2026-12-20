"""NeuroSync timestamp-aware temporal memory engine."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from neurosync.features.landmark_features import (
    FEATURE_DIM,
    FeaturePacket,
)


@dataclass
class TemporalSequence:

    features: np.ndarray
    mask: np.ndarray
    timestamps: np.ndarray
    sampled: np.ndarray
    velocity: np.ndarray
    velocity_mask: np.ndarray
    acceleration: np.ndarray
    acceleration_mask: np.ndarray


class TemporalBuffer:

    def __init__(self):

        self.sample_count = 20
        self.sample_rate = 10.0
        self.step = 1.0 / self.sample_rate
        self.tolerance = 0.045

        self.samples = deque()
        self.started_at = None

    def append(self, timestamp, packet):

        if not np.isfinite(timestamp):
            raise ValueError("Invalid timestamp.")

        if self.samples and timestamp <= self.samples[-1][0]:
            raise ValueError("Timestamps must increase.")

        vector = np.asarray(
            packet.vector, dtype=np.float32
        )

        mask = np.asarray(
            packet.mask, dtype=bool
        )

        if (
            vector.shape != (FEATURE_DIM,)
            or mask.shape != (FEATURE_DIM,)
        ):
            raise ValueError("Invalid feature dimensions.")

        mask = mask & np.isfinite(vector)

        vector = np.where(mask, vector, 0.0)

        if self.started_at is None:
            self.started_at = timestamp

        self.samples.append(
            (timestamp, vector.copy(), mask.copy())
        )

        cutoff = timestamp - (
            (self.sample_count - 1) * self.step
            + self.tolerance
        )

        while (
            self.samples
            and self.samples[0][0] < cutoff
        ):
            self.samples.popleft()

    def window(self):

        if not self.samples:
            return None

        latest = self.samples[-1][0]

        duration = (
            self.sample_count - 1
        ) * self.step

        if latest - self.started_at < duration:
            return None

        shape = (self.sample_count, FEATURE_DIM)

        features = np.zeros(shape, dtype=np.float32)
        mask = np.zeros(shape, dtype=bool)

        velocity = np.zeros(shape, dtype=np.float32)
        velocity_mask = np.zeros(shape, dtype=bool)

        acceleration = np.zeros(shape, dtype=np.float32)
        acceleration_mask = np.zeros(shape, dtype=bool)

        timestamps = np.full(
            self.sample_count, np.nan
        )

        sampled = np.zeros(
            self.sample_count, dtype=bool
        )

        samples = list(self.samples)

        times = np.array([
            sample[0] for sample in samples
        ])

        targets = np.linspace(
            latest - duration,
            latest,
            self.sample_count,
        )

        # Timestamp-aware nearest-frame sampling.

        for i, target in enumerate(targets):

            index = int(
                np.argmin(np.abs(times - target))
            )

            if abs(times[index] - target) > self.tolerance:
                continue

            timestamp, vector, valid = samples[index]

            features[i] = vector
            mask[i] = valid

            timestamps[i] = timestamp
            sampled[i] = True

        # First derivative: feature velocity.

        for i in range(1, self.sample_count):

            if not (sampled[i] and sampled[i - 1]):
                continue

            dt = timestamps[i] - timestamps[i - 1]

            if dt <= 0:
                continue

            valid = mask[i] & mask[i - 1]

            velocity[i, valid] = (
                features[i, valid]
                - features[i - 1, valid]
            ) / dt

            velocity_mask[i] = valid

        # Second derivative: feature acceleration.

        for i in range(2, self.sample_count):

            valid = (
                velocity_mask[i]
                & velocity_mask[i - 1]
            )

            if not valid.any():
                continue

            dt = (
                timestamps[i] - timestamps[i - 2]
            ) / 2

            if dt <= 0:
                continue

            acceleration[i, valid] = (
                velocity[i, valid]
                - velocity[i - 1, valid]
            ) / dt

            acceleration_mask[i] = valid

        return TemporalSequence(
            features=features,
            mask=mask,
            timestamps=timestamps,
            sampled=sampled,
            velocity=velocity,
            velocity_mask=velocity_mask,
            acceleration=acceleration,
            acceleration_mask=acceleration_mask,
        )

    def clear(self):

        self.samples.clear()
        self.started_at = None
