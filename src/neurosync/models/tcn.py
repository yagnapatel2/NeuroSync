"""NeuroSync temporal convolutional neural network."""

import torch
from torch import nn

from neurosync.features.landmark_features import FEATURE_DIM


class TemporalBlock(nn.Module):

    def __init__(self, channels, dilation):

        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(
                channels, channels, 3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(
                channels, channels, 3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GroupNorm(8, channels),
        )

        self.activation = nn.GELU()

    def forward(self, x):

        return self.activation(
            x + self.network(x)
        )


class NeuroSyncTCN(nn.Module):

    def __init__(
        self,
        feature_dim=FEATURE_DIM,
        channels=48,
        num_classes=7,
    ):

        super().__init__()

        self.projection = nn.Conv1d(
            feature_dim * 2, channels, 1
        )

        self.temporal = nn.Sequential(
            TemporalBlock(channels, 1),
            TemporalBlock(channels, 2),
            TemporalBlock(channels, 4),
        )

        self.classifier = nn.Sequential(
            nn.Linear(channels, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, features, mask):

        features = torch.where(
            mask,
            features,
            torch.zeros_like(features),
        )

        x = torch.cat(
            [features, mask.float()],
            dim=-1,
        )

        x = self.projection(x.transpose(1, 2))
        x = self.temporal(x)

        weights = (
            mask.any(dim=-1)
            .unsqueeze(1)
            .to(x.dtype)
        )

        pooled = (
            (x * weights).sum(dim=-1)
            / weights.sum(dim=-1).clamp_min(1)
        )

        return self.classifier(pooled)


def main():

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    model = NeuroSyncTCN().to(device)

    features = torch.randn(
        4, 20, FEATURE_DIM,
        device=device,
    )

    mask = torch.ones_like(
        features, dtype=torch.bool
    )

    labels = torch.tensor(
        [0, 1, 2, 3], device=device
    )

    logits = model(features, mask)

    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()

    assert logits.shape == (4, 7)
    assert torch.isfinite(loss).item()

    print("NeuroSync TCN")
    print("=" * 40)
    print("Device:", device)
    print("Input:", features.shape)
    print("Output:", logits.shape)
    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))
    print("Forward pass: PASSED")
    print("Backward pass: PASSED")


if __name__ == "__main__":
    main()
