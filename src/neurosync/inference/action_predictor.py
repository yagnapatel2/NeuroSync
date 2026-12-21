"""NeuroSync real-time action inference engine."""

from pathlib import Path
from collections import deque

import numpy as np
import torch

from neurosync.models.tcn import NeuroSyncTCN
from neurosync.features.landmark_features import FEATURE_DIM


class ActionPredictor:

    def __init__(self, checkpoint_path=None, threshold=0.65):

        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        if checkpoint_path is None:
            files = list(
                Path("data/processed/checkpoints").glob("tcn-*.pt")
            )

            if not files:
                raise RuntimeError("No trained checkpoint found.")

            checkpoint_path = max(
                files,
                key=lambda p: p.stat().st_mtime
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        self.labels = checkpoint["labels"]
        self.feature_dim = checkpoint["feature_dim"]
        self.sequence_length = checkpoint["sequence_length"]

        if checkpoint["schema_version"] != 1:
            raise ValueError("Unsupported checkpoint schema.")

        if self.feature_dim != FEATURE_DIM:
            raise ValueError("Feature dimension mismatch.")

        self.model = NeuroSyncTCN(
            feature_dim=self.feature_dim,
            num_classes=len(self.labels)
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.threshold = threshold
        self.history = deque(maxlen=3)

        print("Action model loaded:", checkpoint_path)
        print("Inference device:", self.device)

    def reset(self):
        self.history.clear()

    @torch.inference_mode()
    def predict(self, features, mask):

        features = np.asarray(features, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)

        expected = (self.sequence_length, self.feature_dim)

        if features.shape != expected or mask.shape != expected:
            raise ValueError("Invalid sequence shape.")

        mask = mask & np.isfinite(features)

        valid_frames = mask.any(axis=1).sum()

        if valid_frames < self.sequence_length * 0.7:
            self.reset()
            return "insufficient_input", 0.0

        features = np.where(mask, features, 0.0)

        x = torch.from_numpy(features).unsqueeze(0).to(self.device)
        m = torch.from_numpy(mask).unsqueeze(0).to(self.device)

        logits = self.model(x, m)

        probabilities = torch.softmax(
            logits, dim=1
        )[0].cpu().numpy()

        if not np.isfinite(probabilities).all():
            self.reset()
            return "uncertain", 0.0

        self.history.append(probabilities)

        smoothed = np.mean(
            np.stack(self.history), axis=0
        )

        index = int(np.argmax(smoothed))
        score = float(smoothed[index])

        if score < self.threshold:
            return "uncertain", score

        return self.labels[index], score
