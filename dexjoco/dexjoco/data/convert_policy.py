"""Export v1.1 demonstrations by replaying one original quaternion action per native step."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr
from numcodecs import BZ2, LZMA, Blosc, Delta, Zstd

from dexjoco.data.lerobot import (
    DATA_GROUPS,
    DATASET_ID,
    DATASET_REVISION,
    read_episodes,
)
from dexjoco.data.replay_policy import replay_frames
from dexjoco.policy_env import (
    EXPORT_OBSERVATIONS,
    POLICY_OBSERVATIONS,
    SIMULATOR_REVISION,
    DexJoCoEnv,
    sample_point_cloud,
)

# Time chunks span the full trailing dimensions. Only RGB and 1024 points are hot during training.
STORAGE = {
    "rgb": (8, Zstd(12)),
    "point_cloud": (2, Zstd(9)),
    "point_cloud_dense": (64, LZMA(preset=6)),
    "depth": (64, LZMA(preset=6)),
    "wrist_rgb": (64, LZMA(preset=6)),
    "wrist_depth": (64, BZ2(9)),
}
LOW_DIM = (256, Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE))


def convert_dataset(
    dataset_dir: str | Path, output: str | Path, *, episodes: int | None = None, rgb_key: str | None = None,
) -> None:
    root = Path(dataset_dir).resolve()
    task, data_group = root.name, root.parent.name
    if data_group not in DATA_GROUPS:
        raise ValueError(f"Expected the official <rand_obj|rand_full>/<task> directory, got {root}")
    workspace = data_group == "rand_obj" and not task.startswith("bimanual_")
    if not workspace and rgb_key == "ego_right":
        raise ValueError("ego_right requires single-arm rand_obj")
    keys = EXPORT_OBSERVATIONS if workspace else POLICY_OBSERVATIONS
    metadata = json.loads((root / "meta/info.json").read_text())
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Keep the temporary store on the destination filesystem for atomic publication.
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as directory:
        staging = Path(directory) / "dataset.zarr"
        group = zarr.open_group(str(staging), mode="w-")
        fields = group.create_group("data")
        buffers: dict[str, list[np.ndarray]] = {key: [] for key in (*keys, "action", "action_rotvec")}
        arrays = {}
        pending = []
        episode_ends = []
        initial_states = []

        def write(item):
            key, batch = item
            if key not in arrays:
                chunk, codec = STORAGE.get(key, LOW_DIM)
                if not workspace and key in ("rgb", "point_cloud"):
                    chunk, codec = 4, Zstd(3)
                arrays[key] = fields.create_dataset(
                    key, shape=(0, *batch.shape[1:]), dtype=batch.dtype, chunks=(chunk, *batch.shape[1:]),
                    compressor=codec, order="F" if key == "depth" else "C",
                    filters=[Delta(dtype="u2")] if key in ("depth", "wrist_depth") else None,
                )
            arrays[key].append(batch)

        def flush() -> None:
            batch = {key: np.stack(values) for key, values in buffers.items()}
            for values in buffers.values():
                values.clear()
            if workspace:
                batch["point_cloud"] = sample_point_cloud(batch["point_cloud_dense"])
            # Overlap compression with rendering, keeping only one block in flight.
            for future in pending:
                future.result()
            pending[:] = [writers.submit(write, item) for item in batch.items()]

        with ThreadPoolExecutor(max_workers=4) as writers, closing(DexJoCoEnv(
            task, action_format="quaternion", randomize=data_group == "rand_full", rgb_key=rgb_key,
            sensor_modalities=keys,
        )) as env:
            group.attrs.update(
                task_name=task, action_space="eef_rotvec", dt=env.dt, fps=metadata["fps"],
                native_fps=round(1 / env.dt), observation_timing="before_action",
                dataset_id=DATASET_ID, dataset_revision=DATASET_REVISION,
                simulator_revision=SIMULATOR_REVISION, camera=env.camera,
                offsamples=int(env.env.model.vis.quality.offsamples), randomize=env.env.randomize,
                randomize_dynamics=env.env.randomize_dynamics, data_processing=env.data_processing,
            )
            count = 0
            for index, source, initial in read_episodes(root, metadata, episodes):
                actions = source["action"]
                if actions.shape[1:] != env.action_space.shape:
                    raise ValueError(f"{task} episode {index}: unexpected action shape {actions.shape}")
                for step, obs in enumerate(replay_frames(env, task, index, actions, initial)):
                    if not np.array_equal(obs["proprio"], source["proprio"][step]):
                        raise RuntimeError(f"{task} episode {index}: proprio diverged at frame {step}")
                    for key, buffer in buffers.items():
                        buffer.append(source[key][step] if key in source else obs[key])
                    if len(buffers["proprio"]) == 64:
                        flush()
                count += len(actions)
                episode_ends.append(count)
                initial_states.append(initial)
                print(f"{task} episode={index} frames={len(actions)}", flush=True)
            if buffers["proprio"]:
                flush()
            for future in pending:
                future.result()
        meta = group.create_group("meta")
        meta.create_dataset("episode_ends", data=np.asarray(episode_ends, dtype=np.int64))
        meta.attrs["initial_states"] = initial_states
        zarr.consolidate_metadata(group.store)
        staging.rename(output)
    print(f"Saved {len(episode_ends)} episodes, {episode_ends[-1]} frames to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Official <group>/<task> directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, help="First N episodes; default: all")
    parser.add_argument("--rgb-key", choices=("ego", "ego_right"),
                        help="Override the official rand_obj camera for a separate view experiment")
    args = parser.parse_args()
    convert_dataset(args.dataset_dir, args.output, episodes=args.episodes, rgb_key=args.rgb_key)


if __name__ == "__main__":
    main()
