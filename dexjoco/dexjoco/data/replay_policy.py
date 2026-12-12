"""Replay the original v1.1 quaternion actions stored in a policy Zarr."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
import zarr

from dexjoco.actions import quaternion_to_rotvec
from dexjoco.env_factory import TaskEnv, make_env
from dexjoco.policy_env import (
    EXPORT_OBSERVATIONS,
    POLICY_OBSERVATIONS,
    DexJoCoEnv,
    sample_point_cloud,
)


def replay_frames(env, task, index, actions, initial):
    """Yield one pre-action observation per published row and check native success."""
    if not len(actions) or actions.dtype != np.float64:
        raise ValueError(f"{task} episode {index} requires recorded float64 quaternion actions")
    obs, _ = env.reset(seed=index, options={"initial_state": initial})
    for step in range(len(actions) + 60):
        if step < len(actions):
            yield obs
        # The official replay can hold the final target for 60 extra ticks.
        action = actions[min(step, len(actions) - 1)]
        obs, _, terminated, truncated, info = env.step(action)
        if info["is_success"] or terminated or truncated:
            if step + 1 < len(actions):
                raise RuntimeError(f"{task} episode {index} ended at frame {step} of {len(actions)}")
            if info["is_success"]:
                return
            break
    raise RuntimeError(f"{task} episode {index}: expert replay failed at frame {step}")


def replay_dataset(path, episode=None, *, check_visuals=False):
    group = zarr.open_consolidated(str(path), mode="r")
    data, meta = group["data"], group["meta"]
    task = group.attrs["task_name"]
    ends = meta["episode_ends"][:]
    initial_states = meta.attrs["initial_states"]
    if episode is not None and not 0 <= episode < len(ends):
        raise ValueError(f"episode must be in [0, {len(ends)})")
    indices = range(len(ends)) if episode is None else [episode]
    keys = ("proprio",)
    opts = {key: group.attrs[key] for key in ("randomize", "randomize_dynamics", "offsamples")}
    env: DexJoCoEnv | TaskEnv
    if check_visuals:
        height, width = data["rgb"].shape[1:3]
        processing = group.attrs["data_processing"]
        workspace = processing["point_cloud"]["frame"] == "base"
        keys = EXPORT_OBSERVATIONS if workspace else POLICY_OBSERVATIONS
        env = DexJoCoEnv(
            task, sensor_modalities=keys, action_format="quaternion", render_width=width, render_height=height,
            num_points=data["point_cloud"].shape[1], workspace=workspace, rgb_key=processing["rgb"]["camera"], **opts,
        )
    else:
        env = make_env(task, render_mode="none", action_format="quaternion", **opts)
    frames = 0
    with closing(env):
        arrays = {key: data[key] for key in keys}
        block = 64 if check_visuals else arrays["proprio"].chunks[0]
        for index in indices:
            rows = slice(ends[index - 1] if index else 0, ends[index])
            actions = data["action"][rows]
            targets = quaternion_to_rotvec(actions, bimanual=task.startswith("bimanual_")).astype(np.float32)
            np.testing.assert_array_equal(targets, data["action_rotvec"][rows], err_msg=f"{task} {index}: targets")
            for step, obs in enumerate(replay_frames(env, task, index, actions, initial_states[index])):
                row = rows.start + step
                if step == 0 or row % block == 0:
                    start = row
                    stop = min(rows.stop, row - row % block + block)
                    expected = {key: array[start:stop] for key, array in arrays.items()}
                    if "point_cloud_dense" in expected:
                        sparse = sample_point_cloud(expected["point_cloud_dense"])
                        np.testing.assert_array_equal(sparse, data["point_cloud"][start:stop],
                                                      err_msg=f"{task} {index}/{step}: FPS")
                for key in keys:
                    actual = obs[key] if check_visuals else obs["agent_pos"]
                    np.testing.assert_array_equal(actual, expected[key][row - start], err_msg=f"{task} {index}/{step}: {key}")
            frames += len(actions)
    print(f"{task}: {len(indices)} successful native expert replays, {frames} frames matched ({', '.join(keys)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zarr", required=True, type=Path)
    parser.add_argument("--episode", type=int, help="Zero-based source episode index (default: all)")
    parser.add_argument("--check-visuals", action="store_true", help="Render and compare every observation field")
    args = parser.parse_args()
    replay_dataset(args.zarr, args.episode, check_visuals=args.check_visuals)


if __name__ == "__main__":
    main()
