"""Shared observations for demonstration conversion and policy rollouts."""

from typing import cast

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from dexjoco.common import CONTROL_TIMESTEP
from dexjoco.env_factory import TaskEnv, make_env

SIMULATOR_REVISION = "12ea8ffea2671072f4630a0c83d9233f308a59d4"
POLICY_OBSERVATIONS = ("proprio", "rgb", "point_cloud", "camera_intrinsic", "camera_extrinsic")


def _policy_info(info: dict) -> dict:
    success = bool(info["is_success"])
    info.update(success=success, success_condition=success)
    return info


def camera_intrinsic(height, width, fovy):
    focal = 0.5 * height / np.tan(np.deg2rad(fovy) / 2)
    return np.array(((focal, 0, (width - 1) / 2), (0, focal, (height - 1) / 2), (0, 0, 1)))


def depth_to_point_cloud(rgb, depth, *, intrinsic, position, rotation, far, num_points):
    """Metric depth to world XYZ (meters) and RGB [0, 1], at pixel centers."""
    valid = np.flatnonzero(np.isfinite(depth) & (depth > 0) & (depth < far * (1 - 1e-5)))
    if not len(valid):
        raise ValueError("The ego camera has no valid depth pixels")
    # Uniform pixel selection is deterministic; repeat pixels when fewer are visible.
    indices = valid[np.linspace(0, len(valid) - 1, num_points).astype(np.int64)]
    v, u = np.unravel_index(indices, depth.shape)
    z = depth[v, u]
    camera_points = np.column_stack((
        (u - intrinsic[0, 2]) * z / intrinsic[0, 0],
        -(v - intrinsic[1, 2]) * z / intrinsic[1, 1],
        -z,
    ))
    # MuJoCo camera axes: +x right, +y up, -z forward.
    world_points = camera_points @ rotation.T + position
    return np.column_stack((world_points, rgb[v, u] / 255.0)).astype(np.float32)


class DexJoCoEnv(gym.Wrapper):
    env: TaskEnv

    def __init__(
        self, task_name, *, sensor_modalities=POLICY_OBSERVATIONS,
        action_format="rotvec", render_width=224, render_height=224, num_points=4096,
        randomize=False, randomize_dynamics=False, offsamples=0, record_video=False, seed: int | None = None,
    ):
        super().__init__(make_env(
            task_name, render_mode="rgb_array", action_format=action_format, seed=seed,
            render_width=render_width, render_height=render_height,
            randomize=randomize, randomize_dynamics=randomize_dynamics, offsamples=offsamples,
        ))
        self.num_points = num_points
        self.camera = "back" if task_name.startswith("bimanual_") else "front"
        self.camera_id = self.env.model.camera(self.camera).id
        self.dt = CONTROL_TIMESTEP
        self.metadata = {"render_modes": ["rgb_array"], "render_fps": self.env.metadata["render_fps"]}
        self.record_video = record_video
        self.video_frames: list[np.ndarray] = []
        native_spaces = cast(spaces.Dict, self.env.observation_space)
        observation_spaces = {
            "camera_intrinsic": spaces.Box(-np.inf, np.inf, (9,), dtype=np.float32),
            "camera_extrinsic": spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32),
            "proprio": native_spaces["agent_pos"],
            "rgb": cast(spaces.Dict, native_spaces["pixels"])["ego"],
            "point_cloud": spaces.Box(-np.inf, np.inf, (num_points, 6), dtype=np.float32),
        }
        self.observation_space = spaces.Dict([
            (key, observation_spaces[key]) for key in sensor_modalities
        ])

    @property
    def action_cnt(self) -> int:
        return self.env.state_machine.step_count

    @property
    def data_processing(self) -> dict:
        return {
            "camera_intrinsic": {"camera": self.camera, "layout": "opencv_K_row_major_pixel_centers"},
            "camera_extrinsic": {"camera": self.camera, "layout": "world_to_opencv_3x4_row_major"},
            "proprio": {"layout": "right_pose_wxyz_fingers_then_left_if_bimanual"},
            "rgb": {
                "camera": "ego", "source": "native_renderer",
                "size": [self.env.render_height, self.env.render_width],
            },
            "point_cloud": {
                "frame": "world", "xyz_unit": "m", "rgb_range": [0, 1],
                "num_points": self.num_points, "sampling": "uniform_valid_pixels",
            },
        }

    def observation(self, raw):
        self.rgb = raw["pixels"]["ego"]
        observation = {"proprio": raw["agent_pos"], "rgb": self.rgb}
        observation_spaces = cast(spaces.Dict, self.observation_space).spaces
        model, data = self.env.model, self.env.data
        if "camera_intrinsic" in observation_spaces or "point_cloud" in observation_spaces:
            height, width = self.rgb.shape[:2]
            intrinsic = camera_intrinsic(height, width, model.cam_fovy[self.camera_id])
        if "camera_intrinsic" in observation_spaces:
            observation["camera_intrinsic"] = intrinsic.astype(np.float32).ravel()
        if "camera_extrinsic" in observation_spaces:
            # Convert world-to-MuJoCo camera axes (right, up, back) to OpenCV (right, down, forward).
            rotation = data.cam_xmat[self.camera_id].reshape(3, 3).T.copy()
            rotation[1:] *= -1
            extrinsic = np.column_stack((rotation, -rotation @ data.cam_xpos[self.camera_id]))
            observation["camera_extrinsic"] = extrinsic.astype(np.float32).ravel()
        if "point_cloud" in observation_spaces:
            # Reuse the RGB renderer and scene options without advancing visual effects again.
            renderer = cast(mujoco.Renderer, self.env.renderer)
            renderer.enable_depth_rendering()
            try:
                depth = self.env.render_camera(self.camera)
            finally:
                renderer.disable_depth_rendering()
            observation["point_cloud"] = depth_to_point_cloud(
                self.rgb, depth, intrinsic=intrinsic,
                position=data.cam_xpos[self.camera_id],
                rotation=data.cam_xmat[self.camera_id].reshape(3, 3),
                far=model.vis.map.zfar * model.stat.extent, num_points=self.num_points,
            )
        return {key: observation[key] for key in observation_spaces}

    def reset(self, *, seed=None, options=None):
        self.video_frames.clear()
        raw, info = self.env.reset(seed=seed, options=options)
        return self.observation(raw), _policy_info(info)

    def step(self, action):
        if self.record_video:
            self.video_frames.append(self.rgb)
        raw, reward, terminated, truncated, info = self.env.step(action)
        observation = self.observation(raw)
        return observation, reward, terminated, truncated, _policy_info(info)

    def render(self):
        return self.rgb

    def get_video(self):
        if not self.video_frames:
            return None
        video = np.stack(self.video_frames)
        self.video_frames.clear()
        return video
