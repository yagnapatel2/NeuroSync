"""NeuroSync DuckDB-integrated PyTorch dataset."""

from pathlib import Path

import duckdb
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from neurosync.data.catalog import LABELS


DATABASE = Path(
    "data/processed/neurosync.duckdb"
)

LABEL_TO_INDEX = {
    label: index
    for index, label in enumerate(LABELS)
}


class NeuroSyncDataset(Dataset):

    def __init__(self, session=None):

        connection = duckdb.connect(
            str(DATABASE),
            read_only=True,
        )

        try:

            query = """
                SELECT file_path, label, session
                FROM dataset_catalog
                WHERE is_valid = TRUE
            """

            parameters = []

            if session is not None:
                query += " AND session = ?"
                parameters.append(session)

            query += " ORDER BY file_path"

            self.samples = connection.execute(
                query, parameters
            ).fetchall()

        finally:
            connection.close()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label, session = self.samples[index]

        with np.load(path, allow_pickle=False) as data:

            features = data["features"].astype(
                np.float32
            )

            mask = data["mask"].astype(bool)

            features = np.where(mask, features, 0.0)

        return {
            "features": torch.from_numpy(features),
            "mask": torch.from_numpy(mask),
            "label": torch.tensor(
                LABEL_TO_INDEX[label],
                dtype=torch.long,
            ),
            "session": session,
        }


def main():

    dataset = NeuroSyncDataset(
        session="session01"
    )

    if len(dataset) == 0:
        raise RuntimeError("No valid dataset samples.")

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    batch = next(iter(loader))

    print("NeuroSync PyTorch Pipeline")
    print("=" * 40)
    print("Dataset samples:", len(dataset))
    print("Feature batch:", batch["features"].shape)
    print("Mask batch:", batch["mask"].shape)
    print("Label batch:", batch["label"].shape)
    print("MPS available:", torch.backends.mps.is_available())
    print("Dataset integration: PASSED")


if __name__ == "__main__":
    main()
