"""Shared observations for v1.1 demonstration conversion and policy rollouts."""

from pathlib import Path
from typing import cast

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from dexjoco.common import CONTROL_TIMESTEP
from dexjoco.env_factory import TaskEnv, make_env

SIMULATOR_REVISION = "12ea8ffea2671072f4630a0c83d9233f308a59d4"
POLICY_OBSERVATIONS = ("proprio", "rgb", "point_cloud", "camera_intrinsic", "camera_extrinsic")
# Export only the dense cloud per frame. The writer samples the sparse cloud in batches.
EXPORT_OBSERVATIONS = (
    "proprio", "rgb", "depth", "camera_intrinsic", "camera_extrinsic", "point_cloud_dense",
    "wrist_rgb", "wrist_depth", "wrist_camera_intrinsic", "wrist_camera_extrinsic",
)
WORKSPACE_MIN = np.array([-0.90, -0.70, 0.90])
WORKSPACE_MAX = np.array([0.30, 0.70, 1.80])
TABLE_BIN = 0.0001
VOXEL_SIZE = 0.005
VOXEL_SHAPE = np.ceil((WORKSPACE_MAX - WORKSPACE_MIN) / VOXEL_SIZE).astype(int) + 1
DENSE_POINTS = 4096
POLICY_POINTS = 1024


def policy_camera(task):
    """Use the official rand_obj camera regardless of the caller's working directory."""
    config_dir = Path(__file__).resolve().parents[2] / "configs" / "rand_obj"
    config = yaml.safe_load((config_dir / f"{task}.yaml").read_text())
    return {"front": "ego", "ego_right": "ego_right"}[config["camera_mapping"]["base"]]


def policy_info(info: dict) -> dict:
    success = bool(info["is_success"])
    info.update(success=success, success_condition=success)
    return info


def camera_intrinsic(height, width, fovy):
    focal = 0.5 * height / np.tan(np.deg2rad(fovy) / 2)
    return np.array(((focal, 0, (width - 1) / 2), (0, focal, (height - 1) / 2), (0, 0, 1)))


def camera_extrinsic(data, camera_id, origin):
    # MuJoCo (right, up, back) to OpenCV (right, down, forward).
    rotation = data.cam_xmat[camera_id].reshape(3, 3).T.copy()
    rotation[1:] *= -1
    return np.column_stack((rotation, rotation @ (origin - data.cam_xpos[camera_id])))


def valid_depth(depth, far):
    return np.isfinite(depth) & (depth > 0) & (depth < far * (1 - 1e-5))


def depth_mm(depth, far):
    return np.where(valid_depth(depth, far), np.rint(depth * 1000), 0).astype(np.uint16)


def depth_to_point_cloud(rgb, depth, *, intrinsic, position, rotation, far, num_points, base=None):
    """Back-project floating-point depth and sample the workspace above the visible table."""
    indices = np.flatnonzero(valid_depth(depth, far))
    if not len(indices):
        raise ValueError("The main camera has no valid depth pixels")
    if base is None:  # Full-view diagnostics and the original bimanual/rand_full observations.
        indices = indices[np.linspace(0, len(indices) - 1, num_points, dtype=int)]
    v, u = np.unravel_index(indices, depth.shape)
    z = depth[v, u]
    camera_points = np.stack((
        (u - intrinsic[0, 2]) * z / intrinsic[0, 0],
        -(v - intrinsic[1, 2]) * z / intrinsic[1, 1],
        -z,
    ))
    xyz = (rotation @ camera_points + position[:, None]).T
    if base is not None:
        inside = np.flatnonzero(((xyz >= WORKSPACE_MIN) & (xyz <= WORKSPACE_MAX)).all(axis=1))
        if not len(inside):
            raise ValueError("No valid depth points in the robot workspace")
        # The tabletop is the dominant world-Z bin in the main view, before depth quantization.
        heights = xyz[inside, 2]
        bins = np.rint(heights / TABLE_BIN).astype(np.intp)
        table_z = np.bincount(bins).argmax() * TABLE_BIN
        inside = inside[heights > table_z + TABLE_BIN]
        if not len(inside):
            raise ValueError("No workspace points above the visible table")
        cells = ((xyz[inside] - WORKSPACE_MIN) / VOXEL_SIZE).astype(np.int32)
        _, first = np.unique(np.ravel_multi_index(cells.T, VOXEL_SHAPE), return_index=True)
        # Preserve pixel order and repeat observations if there are too few occupied cells.
        pixels = inside[np.sort(first)]
        selected = pixels[np.linspace(0, len(pixels) - 1, num_points, dtype=int)]
        xyz = xyz[selected] - base
        v, u = v[selected], u[selected]
    if rgb is None:
        return xyz.astype(np.float32)
    return np.column_stack((xyz, rgb[v, u] / 255.0)).astype(np.float32)


def sample_point_cloud(batch, device="cuda"):
    """Deterministic metric XYZ FPS on [B,4096,C], retaining the original colors."""
    import torch
    from pytorch3d.ops import sample_farthest_points

    points = torch.from_numpy(batch).to(device)
    _, indices = sample_farthest_points(points[..., :3], K=POLICY_POINTS, random_start_point=False)
    return points.gather(1, indices[..., None].expand(-1, -1, points.size(-1))).cpu().numpy()


class DexJoCoEnv(gym.Wrapper):
    env: TaskEnv

    def __init__(
        self, task_name, *, sensor_modalities=POLICY_OBSERVATIONS,
        action_format="rotvec", render_width=None, render_height=None, num_points=None, rgb_key=None,
        randomize=False, randomize_dynamics=False, offsamples=0, record_video=False, seed: int | None = None,
        workspace=None, pc_dim=6, device="cuda",
    ):
        bimanual = task_name.startswith("bimanual_")
        self.workspace = not (bimanual or randomize) if workspace is None else workspace
        size = 320 if self.workspace else 224
        render_width = size if render_width is None else render_width
        render_height = size if render_height is None else render_height
        if rgb_key is None:
            rgb_key = policy_camera(task_name) if self.workspace else "ego"
        self.rgb_key = rgb_key
        self.camera = {"ego": "back" if bimanual else "front", "ego_right": "right"}[rgb_key]
        self.num_points = num_points if num_points is not None else (POLICY_POINTS if self.workspace else DENSE_POINTS)
        if self.workspace and self.num_points not in (POLICY_POINTS, DENSE_POINTS):
            raise ValueError("Workspace observations support 1024 or 4096 points")
        self.pc_dim = pc_dim
        self.device = device
        self.keys = frozenset(sensor_modalities)
        # Diagnostic replay requests the unwrapped environment's native multi-view pixels.
        super().__init__(make_env(
            task_name, render_mode="none" if self.workspace and self.keys else "rgb_array",
            action_format=action_format, seed=seed, render_width=render_width, render_height=render_height,
            randomize=randomize, randomize_dynamics=randomize_dynamics, offsamples=offsamples,
        ))
        model = self.env.model
        self.camera_id = model.camera(self.camera).id
        self.intrinsic = camera_intrinsic(render_height, render_width, model.cam_fovy[self.camera_id])
        self.far = model.vis.map.zfar * model.stat.extent
        self.base = model.body("base").pos.copy() if self.workspace else np.zeros(3)
        self.wrist_id = None
        if any(key.startswith("wrist_") for key in self.keys):
            self.wrist_id = model.camera("handcam_rgb").id
            self.wrist_intrinsic = camera_intrinsic(render_height, render_width, model.cam_fovy[self.wrist_id])
        self.dt = CONTROL_TIMESTEP
        self.metadata = {"render_modes": ["rgb_array"], "render_fps": self.env.metadata["render_fps"]}
        self.record_video = record_video
        self.video_frames: list[np.ndarray] = []
        self.need_cloud = bool(self.keys & {"point_cloud", "point_cloud_dense"})
        self.need_rgb = record_video or "rgb" in self.keys or (self.need_cloud and pc_dim == 6)
        self.need_depth = self.need_cloud or "depth" in self.keys
        native_spaces = cast(spaces.Dict, self.env.observation_space)
        observation_spaces = {
            "proprio": native_spaces["agent_pos"],
            "rgb": spaces.Box(0, 255, (render_height, render_width, 3), dtype=np.uint8),
            "depth": spaces.Box(0, 65535, (render_height, render_width), dtype=np.uint16),
            "camera_intrinsic": spaces.Box(-np.inf, np.inf, (9,), dtype=np.float32),
            "camera_extrinsic": spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32),
            "point_cloud": spaces.Box(-np.inf, np.inf, (self.num_points, pc_dim), dtype=np.float32),
            "point_cloud_dense": spaces.Box(-np.inf, np.inf, (DENSE_POINTS, pc_dim), dtype=np.float32),
        }
        self.observation_space = spaces.Dict([
            (key, observation_spaces[key.removeprefix("wrist_")]) for key in sensor_modalities
        ])

    @property
    def action_cnt(self) -> int:
        return self.env.state_machine.step_count

    @property
    def data_processing(self) -> dict:
        frame = "base" if self.workspace else "world"
        size = [self.env.render_height, self.env.render_width]
        cloud = {
            "frame": frame, "xyz_unit": "m", "rgb_range": [0, 1], "num_points": self.num_points,
            "sampling": "uniform_valid_pixels",
        }
        result = {
            "camera_intrinsic": {"camera": self.camera, "layout": "opencv_K_row_major_pixel_centers"},
            "camera_extrinsic": {"camera": self.camera, "layout": f"{frame}_to_opencv_3x4_row_major"},
            "proprio": {"layout": "right_pose_wxyz_fingers_then_left_if_bimanual"},
            "rgb": {"camera": self.rgb_key, "source": "native_renderer", "size": size},
            "point_cloud": cloud,
        }
        if self.workspace:
            cloud.update(workspace_world=[WORKSPACE_MIN.tolist(), WORKSPACE_MAX.tolist()],
                         table_crop={"method": "height_mode", "bin_size": TABLE_BIN, "margin": TABLE_BIN},
                         voxel_size=VOXEL_SIZE, sampling="voxel_uniform")
            result["point_cloud_dense"] = dict(cloud, num_points=DENSE_POINTS)
            if self.num_points == POLICY_POINTS:
                cloud.update(sampling="voxel_uniform_fps", fps_from=DENSE_POINTS)
            result["depth"] = {"unit": "mm", "invalid": 0, "camera": self.rgb_key}
            result["wrist_rgb"] = dict(result["rgb"], camera="wrist")
            for key in ("depth", "camera_intrinsic", "camera_extrinsic"):
                result[f"wrist_{key}"] = dict(result[key], camera="handcam_rgb")
        return result

    def render_rgbd(self, camera, *, rgb=True, depth=True):
        if not (rgb or depth):
            return None, None
        env = self.env
        if env.renderer is None:
            env.renderer = mujoco.Renderer(env.model, height=env.render_height, width=env.render_width)
        renderer = env.renderer
        renderer.update_scene(env.data, camera=camera)
        color = renderer.render() if rgb else None
        metric = None
        if depth:
            renderer.enable_depth_rendering()
            try:
                metric = renderer.render()
            finally:
                renderer.disable_depth_rendering()
        return color, metric

    def observation(self, raw):
        data = self.env.data
        if self.workspace:
            self.rgb, depth = self.render_rgbd(self.camera, rgb=self.need_rgb, depth=self.need_depth)
        else:
            self.rgb = raw["pixels"][self.rgb_key]
            if self.need_depth:
                renderer = cast(mujoco.Renderer, self.env.renderer)
                renderer.enable_depth_rendering()
                try:
                    depth = self.env.render_camera(self.camera)
                finally:
                    renderer.disable_depth_rendering()
        obs = {"proprio": raw["agent_pos"], "rgb": self.rgb}
        if "camera_intrinsic" in self.keys:
            obs["camera_intrinsic"] = self.intrinsic.astype(np.float32).ravel()
        if "camera_extrinsic" in self.keys:
            obs["camera_extrinsic"] = camera_extrinsic(data, self.camera_id, self.base).astype(np.float32).ravel()
        if "depth" in self.keys:
            obs["depth"] = depth_mm(depth, self.far)
        if self.need_cloud:
            cloud = depth_to_point_cloud(
                self.rgb if self.pc_dim == 6 else None, depth, intrinsic=self.intrinsic,
                position=data.cam_xpos[self.camera_id], rotation=data.cam_xmat[self.camera_id].reshape(3, 3),
                far=self.far, num_points=DENSE_POINTS if self.workspace else self.num_points,
                base=self.base if self.workspace else None,
            )
            obs["point_cloud_dense"] = cloud
            if "point_cloud" in self.keys:
                if self.workspace and self.num_points == POLICY_POINTS:
                    cloud = sample_point_cloud(cloud[None], self.device)[0]
                obs["point_cloud"] = cloud
        if self.wrist_id is not None:
            obs["wrist_rgb"], wrist_depth = self.render_rgbd(
                "handcam_rgb", rgb="wrist_rgb" in self.keys, depth="wrist_depth" in self.keys,
            )
            if wrist_depth is not None:
                obs["wrist_depth"] = depth_mm(wrist_depth, self.far)
            obs["wrist_camera_intrinsic"] = self.wrist_intrinsic.astype(np.float32).ravel()
            obs["wrist_camera_extrinsic"] = camera_extrinsic(data, self.wrist_id, self.base).astype(np.float32).ravel()
        return {key: obs[key] for key in self.keys}

    def reset(self, *, seed=None, options=None):
        self.video_frames.clear()
        raw, info = self.env.reset(seed=seed, options=options)
        return self.observation(raw), policy_info(info)

    def step_physics(self, action):
        raw, reward, terminated, truncated, info = self.env.step(action)
        return raw, reward, terminated, truncated, policy_info(info)

    def step(self, action):
        if self.record_video:
            self.video_frames.append(self.rgb)
        raw, reward, terminated, truncated, info = self.step_physics(action)
        return self.observation(raw), reward, terminated, truncated, info

    def render(self):
        if self.rgb is None:
            self.rgb, _ = self.render_rgbd(self.camera, depth=False)
        return self.rgb

    def get_video(self):
        if not self.video_frames:
            return None
        video = np.stack(self.video_frames)
        self.video_frames.clear()
        return video
