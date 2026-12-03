"""Export v1.1 demonstrations by replaying one original quaternion action per native step."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr
from numcodecs import Blosc, Zstd

from dexjoco.data.lerobot import (
    DATA_GROUPS,
    DATASET_ID,
    DATASET_REVISION,
    read_episodes,
)
from dexjoco.data.replay_policy import replay_frames
from dexjoco.policy_env import POLICY_OBSERVATIONS, SIMULATOR_REVISION, DexJoCoEnv


def convert_dataset(
    dataset_dir: str | Path, output: str | Path, *, episodes: int | None = None,
) -> None:
    root = Path(dataset_dir).resolve()
    task, data_group = root.name, root.parent.name
    if data_group not in DATA_GROUPS:
        raise ValueError(f"Expected the official <rand_obj|rand_full>/<task> directory, got {root}")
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
        compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
        buffers: dict[str, list[np.ndarray]] = {key: [] for key in (*POLICY_OBSERVATIONS, "action", "action_rotvec")}
        episode_ends = []
        initial_states = []

        def flush() -> None:
            if not buffers["proprio"]:
                return
            for key, values in buffers.items():
                batch = np.stack(values)
                if key in fields:
                    fields[key].append(batch)
                else:
                    visual = key in ("rgb", "point_cloud")
                    fields.create_dataset(
                        key, data=batch, chunks=(4 if visual else 256, *batch.shape[1:]),
                        compressor=Zstd(3) if visual else compressor,
                    )
                values.clear()

        with closing(DexJoCoEnv(
            task, action_format="quaternion", randomize=data_group == "rand_full",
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
        flush()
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
    args = parser.parse_args()
    convert_dataset(args.dataset_dir, args.output, episodes=args.episodes)


if __name__ == "__main__":
    main()
