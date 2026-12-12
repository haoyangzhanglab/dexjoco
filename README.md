<p align="center">
  <img src="docs/pics/dexjoco_logo.jpg" alt="dexjoco logo" height="110">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.16257"><img src="https://img.shields.io/badge/arXiv-2605.16257-b31b1b?style=flat-square" alt="arXiv"></a>
  <a href="https://dexjoco.github.io/"><img src="https://img.shields.io/badge/GitHub-Page-FF6B00?style=flat-square&logo=github&logoColor=white" alt="Project Homepage"></a>
  <a href="https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot"><img src="https://img.shields.io/badge/🤗%20HF-Dataset-FFD21E?style=flat-square" alt="HF Dataset"></a>
  <a href="https://huggingface.co/DexJoCo/DexJoCo-Pi05"><img src="https://img.shields.io/badge/🤗%20HF-Model-FFD21E?style=flat-square" alt="HF Models"></a>
  <a href="https://huggingface.co/papers/2605.16257"><img src="https://img.shields.io/badge/🤗%20HF-Paper-FFD21E?style=flat-square" alt="HF Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License"></a>
</p>

---

DexJoCo is a MuJoCo benchmark for dexterous manipulation. Its six single-arm
and five bimanual tasks cover tool use, coordination and multi-step manipulation.

| Goal | Start here |
|---|---|
| Train DP3, ManiFlow or FlowMatch on the six single-arm `rand_obj` tasks | [DexMani Policy guide (中文)](docs/dexmani_policy.md) |
| Run a native v1.1 task or inspect calibrated RGB-D and point clouds | [Gymnasium examples](dexjoco/README.md) |
| Evaluate or train π0.5 | [OpenPI evaluation](#openpi-evaluation) · [Training](#policy-training) |
| Collect or replay demonstrations | [Teleoperation](#teleoperation) · [Replay](#demonstration-replay) · [Data conversion](#data-conversion) |
| Connect a custom policy to the OpenPI client | [Policy interface](docs/custom_policy_integration.md) |

## Tasks

Each caption links to the task's `rand_obj` configuration. Use the filename
without `.yaml` as the task name.

<table width="100%">
  <tr>
    <td align="center" width="20%">
      <img src="docs/pics/photograph_4.png" alt="Bimanual photograph" width="100%">
      <br><sub><a href="configs/rand_obj/bimanual_photograph.yaml">Bimanual photograph</a></sub>
    </td>
    <td align="center" width="20%">
      <img src="docs/pics/ipad_2.png" alt="Bimanual unlock iPad" width="100%">
      <br><sub><a href="configs/rand_obj/bimanual_unlock_ipad.yaml">Bimanual unlock iPad</a></sub>
    </td>
    <td align="center" width="20%">
      <img src="docs/pics/assembly_3.png" alt="Bimanual assembly" width="100%">
      <br><sub><a href="configs/rand_obj/bimanual_assembly.yaml">Bimanual assembly</a></sub>
    </td>
    <td align="center" width="20%">
      <img src="docs/pics/hanoi_3.png" alt="Bimanual hanoi" width="100%">
      <br><sub><a href="configs/rand_obj/bimanual_hanoi.yaml">Bimanual Hanoi</a></sub>
    </td>
    <td align="center" width="20%">
      <img src="docs/pics/microwave_2.png" alt="Bimanual microwave" width="100%">
      <br><sub><a href="configs/rand_obj/bimanual_microwave_cook.yaml">Bimanual microwave</a></sub>
    </td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td align="center" width="16.66%">
      <img src="docs/pics/water_plant_4.png" alt="Water plant" width="100%">
      <br><sub><a href="configs/rand_obj/water_plant.yaml">Water plant</a></sub>
    </td>
    <td align="center" width="16.66%">
      <img src="docs/pics/hammer_3.png" alt="Hammer nail" width="100%">
      <br><sub><a href="configs/rand_obj/hammer_nail.yaml">Hammer nail</a></sub>
    </td>
    <td align="center" width="16.66%">
      <img src="docs/pics/glass_1.png" alt="Fold glasses" width="100%">
      <br><sub><a href="configs/rand_obj/fold_glasses.yaml">Fold glasses</a></sub>
    </td>
    <td align="center" width="16.66%">
      <img src="docs/pics/tongs_3.png" alt="Pinch tongs" width="100%">
      <br><sub><a href="configs/rand_obj/pinch_tongs.yaml">Pinch tongs</a></sub>
    </td>
    <td align="center" width="16.66%">
      <img src="docs/pics/bucket_4.png" alt="Pick bucket" width="100%">
      <br><sub><a href="configs/rand_obj/pick_bucket.yaml">Pick bucket</a></sub>
    </td>
    <td align="center" width="16.66%">
      <img src="docs/pics/mouse_3.png" alt="Click mouse" width="100%">
      <br><sub><a href="configs/rand_obj/click_mouse.yaml">Click mouse</a></sub>
    </td>
  </tr>
</table>

`rand_obj` varies object placement and table height. [`rand_full`](configs/rand_full/)
also varies the external cameras, lighting and table texture.

## Installation

For **DexMani Policy**, follow the [v1.1 setup and export instructions](docs/dexmani_policy.md).
Each task's `robot_data/dexjoco/<task>.zarr` contains calibrated 320×320 RGB-D
from the main and wrist cameras, plus 1024-point and 4096-point clouds from
the main view.

For **teleoperation and the OpenPI evaluation client**, run these commands
from the repository root.

```bash
conda env create -f environment-dexjoco.yaml
conda activate dexjoco
```

For **OpenPI training and serving**, install the separate `openpi` environment
once from the repository root.

```bash
(cd openpi && bash install.bash)
```

## OpenPI evaluation

Download a [DexJoCo π0.5 checkpoint](https://huggingface.co/DexJoCo/DexJoCo-Pi05)
under `checkpoints/`. Start both terminals at the repository root.

**Terminal 1** serves the `water_plant` policy.

```bash
cd openpi
conda activate openpi
python scripts/serve_policy.py --port=8000 policy:checkpoint \
  --policy.config water_plant \
  --policy.dir ../checkpoints/pi05_dexjoco_ckpt/water_plant
```

**Terminal 2** runs 50 evaluation episodes.

```bash
conda activate dexjoco
dexjoco-openpi-eval --config=./configs/rand_obj/water_plant.yaml \
  --seed=0 --port=8000 --episodes=50
```

For `rand_full`, serve `water_plant_rand_full` from
`../checkpoints/pi05_dexjoco_rand_full_ckpt/water_plant`. On the client,
use `--config=./configs/rand_full/water_plant.yaml --rand-full`.

The client renders offscreen by default. Use `--render-mode human` to watch
an episode or `dexjoco-openpi-eval --help` for all options.
The [custom policy guide](docs/custom_policy_integration.md) explains camera
mapping, action order and asynchronous inference.

## Policy training

For OpenPI, place the base checkpoint and
[LeRobot datasets](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot)
at the paths in [`openpi/config.yaml`](openpi/config.yaml). Bimanual tasks
require a [44-dimensional checkpoint](openpi/README.md#44-dimensional-checkpoint).

From the repository root, compute normalization statistics and train a policy.

```bash
cd openpi
conda activate openpi
python scripts/compute_norm_stats.py water_plant --batch-size=64 --num-workers=16
python scripts/train.py water_plant
```

See the [OpenPI guide](openpi/README.md) for custom datasets and multi-GPU runs.

## Teleoperation

Follow the [hardware tutorial](teleoperation/Teleoperation_System_Tutorial.pdf)
and [tracker and glove setup](teleoperation/README.md). From the repository
root, record 20 successful episodes of one task.

```bash
conda activate dexjoco
python scripts/demos/record_demos_zarr.py \
  --exp_name=water_plant --successes_needed=20 \
  --randomize=True --out_dir=./demos/water_plant
```

Each episode has its own `replay.zarr` and camera videos. Add `--save_depth`
to save depth in metres as float32 NPZ files and grayscale preview videos.

### Demonstration replay

Use the directory containing the episode folders for one task. You can also
replay the [published raw demonstrations](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-Raw).

```bash
conda activate dexjoco
python scripts/demos/replay_demos_zarr.py \
  --exp_name=water_plant --input_dir=./demos/water_plant \
  --out_dir=./replay_output --restore_state=True --randomize=True
```

Replay restores the initial scene and executes the recorded quaternion
actions. Use `--randomize=False` to disable visual randomization.
Add `--save_failed` to keep unsuccessful replays for inspection.

### Data format

Each `replay.zarr/data/` row pairs the state before a control step with its
action and timestamp. Use only the robot portion of `state` for training.
The remaining fields describe the scene for replay.

| Setup | Proprioception | Recorded `action` (wxyz) | OpenPI target `action_rotvec` |
|---|---|---|---|
| Single arm | `state[t, :23]` | 23 | 22 |
| Bimanual | `state[t, :46]` | 46 | 44 |

Bimanual recordings store the right pose and hand followed by the left pose
and hand. The [OpenPI client](dexjoco/dexjoco_openpi_client/dexjoco_openpi_env.py)
converts rotation vectors to quaternions and puts both poses before the hand
targets for the OpenPI environment.

### Data conversion

Use the [data converter](dexjoco-data-converter/README.md) to convert raw
recordings to LeRobot datasets or Zarr replay buffers. For the calibrated
single-arm datasets used by DexMani Policy, use the
[v1.1 demonstration exporter](docs/dexmani_policy.md#1-在-dexjoco-导出示教).

## 📄 License

DexJoCo-owned code in this repository is released under the
[`MIT License`](LICENSE).

Bundled components and assets retain their own license terms.

| Component                                                                | License Scope                                                        |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------- |
| [`teleoperation/GeoRT`](teleoperation/GeoRT)                             | Upstream non-commercial GeoRT license                                |
| [`franka_emika_panda`](dexjoco/dexjoco/sim/envs/xmls/franka_emika_panda) | Apache-2.0                                                           |
| [`wonik_allegro`](dexjoco/dexjoco/sim/envs/xmls/wonik_allegro)           | BSD-2-Clause                                                         |
| [`openpi/`](openpi)                                                      | Apache License, Version 2.0, plus Gemma model terms where applicable |

## 📚 Citation

```bibtex
@misc{wang2026dexjocobenchmarktoolkittaskoriented,
      title={DexJoCo: A Benchmark and Toolkit for Task-Oriented Dexterous Manipulation on MuJoCo},
      author={Hanwen Wang and Weizhi Zhao and Xiangyu Wang and Siyuan Huang and He Lin and Boyuan Zheng and Rongtao Xu and Gang Wang and Yao Mu and He Wang and Lue Fan and Hongsheng Li and Zhaoxiang Zhang and Tieniu Tan},
      year={2026},
      eprint={2605.16257},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2605.16257},
}
```
