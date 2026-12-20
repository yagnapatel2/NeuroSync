"""NeuroSync TCN training and MLflow experiment pipeline."""

import argparse
from collections import Counter
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from neurosync.data.catalog import LABELS
from neurosync.data.dataset import NeuroSyncDataset
from neurosync.models.tcn import NeuroSyncTCN


def validate_classes(dataset):

    counts = Counter(
        label for _, label, _ in dataset.samples
    )

    missing = set(LABELS) - set(counts)

    if missing:
        raise ValueError(
            f"Missing action classes: {missing}"
        )

    return counts


def evaluate(model, loader, device):

    model.eval()

    matrix = np.zeros((7, 7), dtype=int)
    total_loss = 0.0

    with torch.no_grad():

        for batch in loader:

            x = batch["features"].to(device)
            mask = batch["mask"].to(device)
            y = batch["label"].to(device)

            logits = model(x, mask)

            total_loss += nn.functional.cross_entropy(
                logits, y, reduction="sum"
            ).item()

            predicted = logits.argmax(dim=1)

            np.add.at(
                matrix,
                (
                    y.cpu().numpy(),
                    predicted.cpu().numpy(),
                ),
                1,
            )

    denominator = (
        matrix.sum(axis=0) + matrix.sum(axis=1)
    )

    f1 = np.divide(
        2 * np.diag(matrix),
        denominator,
        out=np.zeros(7),
        where=denominator != 0,
    )

    return {
        "val_loss": total_loss / matrix.sum(),
        "val_accuracy": np.trace(matrix) / matrix.sum(),
        "val_macro_f1": f1.mean(),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=25
    )

    parser.add_argument(
        "--train-session", default="session01"
    )

    parser.add_argument("--validation-session")

    parser.add_argument(
        "--pilot", action="store_true"
    )

    args = parser.parse_args()

    if not args.pilot and not args.validation_session:
        parser.error("Provide validation session or --pilot.")

    if args.validation_session == args.train_session:
        parser.error("Training and validation sessions must differ.")

    if args.epochs < 1:
        parser.error("Epochs must be positive.")

    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    train_data = NeuroSyncDataset(
        session=args.train_session
    )

    counts = validate_classes(train_data)

    train_loader = DataLoader(
        train_data,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    val_loader = None

    if args.validation_session:

        val_data = NeuroSyncDataset(
            session=args.validation_session
        )

        validate_classes(val_data)

        val_loader = DataLoader(
            val_data,
            batch_size=8,
            shuffle=False,
            num_workers=0,
        )

    weights = torch.tensor(
        [
            len(train_data) / (7 * counts[label])
            for label in LABELS
        ],
        dtype=torch.float32,
        device=device,
    )

    model = NeuroSyncTCN().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights,
        reduction="sum",
    )

    mlflow.set_tracking_uri(
        "http://127.0.0.1:5050"
    )

    mlflow.set_experiment("NeuroSync-TCN")

    best_score = -1.0
    best_state = None

    with mlflow.start_run(
        run_name="tcn-pilot" if val_loader is None
        else "tcn-validation"
    ) as run:

        mlflow.log_params({
            "architecture": "TCN",
            "epochs": args.epochs,
            "batch_size": 8,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "optimizer": "AdamW",
            "device": str(device),
            "training_samples": len(train_data),
            "train_session": args.train_session,
            "validation_session": args.validation_session or "none",
            "class_weighting": "inverse_frequency",
            "seed": 42,
        })

        for epoch in range(args.epochs):

            model.train()

            loss_sum = 0.0
            weight_sum = 0.0
            correct = 0

            for batch in train_loader:

                x = batch["features"].to(device)
                mask = batch["mask"].to(device)
                y = batch["label"].to(device)

                optimizer.zero_grad()

                logits = model(x, mask)

                weighted_loss = criterion(logits, y)
                denominator = weights[y].sum()

                loss = weighted_loss / denominator

                loss.backward()
                optimizer.step()

                loss_sum += weighted_loss.item()
                weight_sum += denominator.item()

                correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

            metrics = {
                "train_loss": loss_sum / weight_sum,
                "train_accuracy": correct / len(train_data),
            }

            if val_loader is not None:

                metrics.update(
                    evaluate(model, val_loader, device)
                )

                score = metrics["val_macro_f1"]

                if score > best_score:

                    best_score = score

                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }

            mlflow.log_metrics(
                metrics, step=epoch + 1
            )

            print(
                f"Epoch {epoch + 1}/{args.epochs}: "
                f"{metrics}"
            )

        if best_state is None:
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        directory = Path("data/processed/checkpoints")
        directory.mkdir(parents=True, exist_ok=True)

        checkpoint = directory / f"tcn-{run.info.run_id}.pt"

        torch.save(
            {
                "model_state_dict": best_state,
                "labels": list(LABELS),
                "feature_dim": 242,
                "sequence_length": 20,
                "schema_version": 1,
            },
            checkpoint,
        )

        mlflow.log_artifact(
            str(checkpoint),
            artifact_path="checkpoints",
        )

        print("Training completed.")
        print("Model checkpoint:", checkpoint)


if __name__ == "__main__":
    main()
