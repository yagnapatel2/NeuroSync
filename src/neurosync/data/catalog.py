"""NeuroSync dataset catalog."""

from pathlib import Path

import duckdb
import numpy as np

ROOT = Path("data/processed/sequences")
DATABASE = Path("data/processed/neurosync.duckdb")

LABELS = (
    "idle",
    "open_palm",
    "fist",
    "left_wink",
    "right_wink",
    "arm_raise",
    "palm_left_wink",
)


def main():

    DATABASE.parent.mkdir(parents=True, exist_ok=True)

    connection = duckdb.connect(str(DATABASE))

    try:
        connection.execute("""
            CREATE OR REPLACE TABLE dataset_catalog (
                file_path VARCHAR PRIMARY KEY,
                label VARCHAR,
                session VARCHAR,
                sampled_frames INTEGER,
                valid_features INTEGER,
                file_size_bytes BIGINT,
                is_valid BOOLEAN
            )
        """)

        for path in sorted(ROOT.rglob("*.npz")):

            with np.load(path, allow_pickle=False) as data:

                valid = (
                    data["features"].shape == (20, 242)
                    and data["mask"].shape == (20, 242)
                    and data["sampled"].shape == (20,)
                    and data["sampled"].sum() >= 16
                    and np.isfinite(data["features"]).all()
                )

                connection.execute(
                    "INSERT INTO dataset_catalog VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        str(path),
                        str(data["label"].item()),
                        str(data["session"].item()),
                        int(data["sampled"].sum()),
                        int(data["mask"].sum()),
                        path.stat().st_size,
                        bool(valid),
                    ],
                )

        counts = dict(connection.execute("""
            SELECT label, COUNT(*)
            FROM dataset_catalog
            WHERE is_valid = TRUE
            GROUP BY label
        """).fetchall())

        print("\nNeuroSync Dataset Catalog")
        print("=" * 40)

        for label in LABELS:
            print(f"{label:<20} {counts.get(label, 0)}/5")

        print("=" * 40)
        print("Valid samples:", sum(counts.values()))
        print("Database:", DATABASE)

    finally:
        connection.close()


if __name__ == "__main__":
    main()
