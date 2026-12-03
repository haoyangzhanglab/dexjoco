"""Read the official v1.1 low-dimensional demonstrations without LeRobot."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
from numpy.typing import NDArray

DATASET_ID = "DexJoCo/DexJoCo-Datasets-v1.1"
DATASET_REVISION = "077bbed4a3c9807ae88dad06842b7989533ab2bc"
DATA_GROUPS = ("rand_obj", "rand_full")


def read_episodes(
    root: Path, metadata: dict, episodes: int | None,
) -> Iterator[tuple[int, dict[str, NDArray], dict]]:
    with (root / "replay_initial_values.jsonl").open() as stream:
        entries = sorted((json.loads(line) for line in stream), key=lambda row: row["episode_index"])
    if [row["episode_index"] for row in entries] != list(range(metadata["total_episodes"])):
        raise ValueError("Initial scenes must cover every episode exactly once")
    count = len(entries) if episodes is None else episodes
    if not 1 <= count <= len(entries):
        raise ValueError(f"Requested {count} episodes from a dataset with {len(entries)}")
    episode_metadata = ds.dataset(root / "meta/episodes", format="parquet").to_table(
        columns=["episode_index", "length"],
    ).to_pydict()
    lengths = dict(zip(episode_metadata["episode_index"], episode_metadata["length"]))
    columns = {"action": "action", "action_rotvec": "action_rotvec", "proprio": "observation.state"}
    table = ds.dataset(root / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", *columns.values()],
        filter=ds.field("episode_index") < count,
    ).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    episode_ids = np.asarray(table["episode_index"])
    for index in range(count):
        start, stop = np.searchsorted(episode_ids, [index, index + 1])
        rows = table.slice(int(start), int(stop - start))
        frames = np.asarray(rows["frame_index"])
        length = lengths[index]
        if not len(frames) or not np.array_equal(frames, np.arange(length)):
            raise ValueError(
                f"Episode {index} requires {length} consecutive frames from index 0, got {len(frames)} rows"
            )
        values = {}
        for key, name in columns.items():
            column = rows[name].combine_chunks()
            (width,) = metadata["features"][name]["shape"]
            if not np.all(np.asarray(column.value_lengths()) == width):
                raise ValueError(f"Episode {index} has inconsistent {name} widths")
            array = np.asarray(column.flatten()).reshape(length, width)
            if array.dtype != np.float64 or not np.isfinite(array).all():
                raise ValueError(f"Episode {index} requires finite float64 {name}")
            values[key] = array if key == "action" else array.astype(np.float32)
        yield index, values, entries[index]["replay_initial_values"]


def main():
    parser = argparse.ArgumentParser(description="Download low-dimensional DexJoCo v1.1 demonstrations")
    parser.add_argument("--group", choices=DATA_GROUPS, default="rand_obj")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    patterns = [
        f"{args.group}/{task}/{suffix}"
        for task in args.tasks
        for suffix in ("data/**", "meta/episodes/**", "meta/info.json", "replay_initial_values.jsonl")
    ]
    snapshot_download(
        DATASET_ID, repo_type="dataset", revision=DATASET_REVISION,
        allow_patterns=patterns, local_dir=args.output,
    )


if __name__ == "__main__":
    main()
