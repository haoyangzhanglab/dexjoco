# DexJoCo Python environments

Use [`make_env`](dexjoco/env_factory.py) for a native [v1.1 task](UPSTREAM.md) or
[`DexJoCoEnv`](dexjoco/policy_env.py) for the observations used by DexMani Policy.
For teleoperation and OpenPI, see the [repository guide](../README.md).

## Gymnasium

This example resets a single-arm task without rendering. Set
`render_mode="rgb_array"` to also receive camera images in `obs["pixels"]`.

```python
from contextlib import closing

from dexjoco.env_factory import make_env

with closing(make_env("water_plant", render_mode="none", action_format="rotvec")) as env:
    obs, info = env.reset(seed=0)
    print(obs["agent_pos"].shape, env.action_space.shape)  # (23,) (22,)
```

Each action sets an absolute end-effector pose and 16 finger targets per arm.
Use `"rotvec"` for policy actions or `"quaternion"` for recorded wxyz actions.
Bimanual v1.1 tasks take the right pose and hand followed by the left pose
and hand. Each `step()` advances 20 ms and reports success in `info["is_success"]`.

## DexMani Policy observations

Follow the [setup guide](../docs/dexmani_policy.md) for the `policy` environment
with EGL, CUDA and PyTorch3D. Save the example as `example.py` and run
`bash scripts/run_policy.sh python example.py` from the repository root.

```python
from contextlib import closing

from dexjoco.policy_env import DexJoCoEnv

with closing(DexJoCoEnv("click_mouse")) as env:
    obs, info = env.reset(seed=0)
    print(obs["rgb"].shape, obs["point_cloud"].shape)  # (320, 320, 3) (1024, 6)
```

For single-arm `rand_obj`, the wrapper selects the right camera for
`click_mouse` and the front camera for the other five tasks. The default
observation also includes `proprio`, `camera_intrinsic` and `camera_extrinsic`.
The [field reference](../docs/dexmani_policy.md#观测与动作约定) gives the
coordinate frames, units and additional wrist and depth fields.

## License

The Gymnasium simulation foundation builds on work by [Kevin Zakka](https://kzakka.com/).
DexJoCo source uses the [MIT license](../LICENSE). Bundled robot and hand
assets retain their own licenses.
