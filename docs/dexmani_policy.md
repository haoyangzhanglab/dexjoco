# DexJoCo 示教导出、训练与评测

DexJoCo 提供任务环境、示教导出和共享观测。两个仓库以 Zarr 交接数据。训练只依赖 `dexmani_policy` 和 Zarr，导出与评测使用安装了 `dexjoco[policy]` 的 `policy` 环境。

## 1. 在 DexJoCo 导出示教

下载器的 `--group` 可选 `rand_obj`（默认）或 `rand_full`。导出器按官方目录 `<group>/<task>` 确定任务和视觉随机化条件。导出逐行执行官方 float64 四元数动作，每行推进一个原生控制步（20 ms，物理步长 2 ms），在动作前采集观测。额外保持末动作的最多 60 步只用于判定成功。Zarr 的 `fps` 沿用数据文件的 30 FPS，`dt` 记录实际控制周期 0.02 秒。

训练标签和本体状态直接读取官方 Parquet 的 `action_rotvec` 和 `observation.state`，并以 float32 保存。专家回放使用 Zarr 中原精度的 `data/action` 和该回合的初始场景。官方训练集的 RGB 为 640×640 AV1 视频。本地策略从仿真渲染 224×224 RGB 及其配准深度。RGB 取自单臂 `front` 或双臂 `back` 相机，点云由同帧深度反投影到世界坐标（米）。相机内参为整数像素中心的 3×3 矩阵，外参为世界到 OpenCV 相机的 3×4 矩阵，均以 float32 按行展开。

以 `water_plant` 为例，在 DexJoCo 根目录执行。

```bash
bash scripts/run_policy.sh python -m dexjoco.data.lerobot \
  --output datasets/lerobot_v11 --tasks water_plant
bash scripts/run_policy.sh python -m dexjoco.data.convert_policy \
  --dataset-dir datasets/lerobot_v11/rand_obj/water_plant \
  --output datasets/policy/water_plant.zarr
```

导出器直接将 RGB 和点云按每块 4 帧用 Zstd 无损压缩。`meta` 保存回合边界与官方初始场景。独立回放逐帧核对本体状态及训练动作标签。默认检查全部回合，加 `--episode 0` 可选择首条，`--check-visuals` 可重新渲染并逐值核对全部观测。

```bash
bash scripts/run_policy.sh python -m dexjoco.data.replay_policy \
  --zarr datasets/policy/water_plant.zarr --check-visuals
```

将整个 Zarr 目录移到 `dexmani_policy/robot_data/dexjoco/water_plant.zarr`。两组数据同时使用时，分别指定输出路径，在训练命令中用 `zarr_path=...` 选择。

## 2. 在 dexmani_policy 训练策略

训练时选择基础配方 `dp`（RGB）、`dp3`（点云）或 `flowmatch`（RGB 与点云），并用 `+eval=dexjoco_env` 加载 DexJoCo 的数据和环境配置。三种策略共用同一份 Zarr，以 `proprio` 为本体状态，以 `action_rotvec` 为监督目标。

训练时根据 Zarr 的随机化设置，将训练组记录在 checkpoint 的 `training_data.train_group` 中。评测环境的随机化条件由评测协议独立指定。在 `dexmani_policy` 根目录运行以下训练命令。

```bash
RECIPE=flowmatch  # 也可使用 dp 或 dp3
RUN=experiments/train/${RECIPE}/water_plant/run01
bash scripts/training/train.sh "$RECIPE" +eval=dexjoco_env task_name=water_plant hydra.run.dir="$RUN"
```

## 3. 在 dexmani_policy 评测策略

评测从 checkpoint 恢复策略。`DexJoCoRunner` 调用 `DexJoCoEnv`，与 DexManiSim 共用单回合策略执行逻辑，向环境发送原生绝对旋转向量动作。每个预测动作推进一个原生控制步，成功由原生任务判定。默认恢复 latest 的 EMA 权重，按评测种子 0、1、2 串行创建环境。每组初始化一次策略 Torch 随机流，连续 reset 并执行 50 回合后关闭环境。可用 `--eval-seeds` 和 `--episodes-per-seed` 覆盖默认值。录像按原生环境的 30 FPS 编码。在 `dexmani_policy` 根目录运行。

```bash
bash scripts/eval/evaluate.sh "$RUN"
```

正式评测默认使用 `rand_obj`（`randomize=False`）。在命令后加 `--randomize` 可显式启用 `rand_full` 视觉随机化，加 `--no-randomize` 可显式选择 `rand_obj`。两种条件下动力学随机化均固定关闭（`randomize_dynamics=False`），与训练 Zarr 和 checkpoint 保存的随机化设置无关。比较不同策略时须使用相同的评测随机化条件。

评测入口默认选择 EGL。如需沿用示教回放的 BLAS 和 NumPy 设置，可执行 `bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"`。结果默认写入 `$RUN/eval/<eval_id>/result_details.json`。`dexjoco.train_group` 记录训练组，`protocol.env_kwargs` 记录传给环境的参数，`dexjoco.eval_group` 和 `dexjoco.randomize_dynamics` 记录从评测环境读取的实际条件。结果还记录仿真提交、感知输入和动作块执行步数，`policy_rng=seed_once_per_eval_seed` 表示每组共享一个 Torch 随机流。追加 `--video` 可同时保存录像。

### 与论文表 II 的对照

上面的命令报告各组成功率的均值和样本标准差。论文按任务和随机化条件训练一次，同一策略评测 3 个种子、每组 50 回合，报告各组成功率的均值和标准差。`rand-obj` 和 `rand-full` 各自训练和测试。论文描述 30 Hz 控制、异步推理和重叠动作块融合。此处的本地 runner 在 v1.1 原生环境中同步执行预测动作块，每步 0.02 秒。比较时应明确这两种部署条件以及策略所用相机、深度、标定和本体输入。[论文 §III-E、§IV 和表 II](https://arxiv.org/html/2605.16257v2#S4) · [官方部署说明](https://github.com/brave-eai/dexjoco/blob/8d23b0fab23b17a58c4b55f3942e17013aaf8267/docs/custom_policy_integration.md)

[策略安装说明](https://github.com/haoyangzhanglab/dexmani_policy#安装) · [DexJoCo 仿真来源](../dexjoco/UPSTREAM.md)
