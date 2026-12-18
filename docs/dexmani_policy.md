# DexJoCo 单臂任务的策略训练与评测

DexJoCo 提供 [v1.1 仿真环境](../dexjoco/UPSTREAM.md)、示教导出和任务成功判定。DexMani Policy 负责离线训练和闭环评测。两个仓库通过 Zarr 交接示教，**每个任务只需导出一次，多种策略可以复用同一份数据**。已有 Zarr 时可[直接训练](#2-在策略仓库训练与续训)，训练机器无需安装模拟器。

本文以 `click_mouse` 为例。[单臂 `rand_obj` 任务](../configs/rand_obj)还包括 `water_plant`、`hammer_nail`、`pick_bucket`、`fold_glasses` 和 `pinch_tongs`。每个任务有 100 条官方示教，分别训练和评测。

## 整体架构

| 阶段 | 核心模块 | 数据流 |
| --- | --- | --- |
| 示教导出 | [`convert_policy`](../dexjoco/dexjoco/data/convert_policy.py) | 恢复官方初始场景，逐步执行专家动作，将动作前的观测和对应动作写入 Zarr |
| 离线训练 | [`DemonstrationDataset`](https://github.com/haoyangzhanglab/dexmani_policy/blob/main/dexmani_policy/datasets/demonstrations.py) 和[策略模型](https://github.com/haoyangzhanglab/dexmani_policy/tree/main/dexmani_policy/policies) | 在同一回合内采样时间窗口，用观测历史预测动作序列，保存模型断点 |
| 闭环评测 | [评测器](https://github.com/haoyangzhanglab/dexmani_policy/blob/main/dexmani_policy/evaluation/evaluator.py) 和 [`DexJoCoRunner`](https://github.com/haoyangzhanglab/dexmani_policy/blob/main/dexmani_policy/evaluation/runners/dexjoco.py) | 从断点恢复策略，在随机场景中交替执行动作和更新观测，按任务原生判定统计成功率 |

导出与评测共用 [`DexJoCoEnv`](../dexjoco/dexjoco/policy_env.py)，使相机视角、点云坐标系和本体状态的定义保持一致。评测时，`DexJoCoRunner` 按策略所需的观测创建环境，复用与 DexManiSim 相同的[单回合执行逻辑](https://github.com/haoyangzhanglab/dexmani_policy/blob/main/dexmani_policy/evaluation/runners/base.py)。

## 实验准备

以下假设 `dexjoco/` 和 `DexMani_Policy/` 位于同一目录。按 [DexMani Policy 安装说明](https://github.com/haoyangzhanglab/dexmani_policy#安装与数据准备)准备 Conda `policy` 环境。

导出示教或用默认点云进行闭环评测时，需要与 PyTorch、CUDA 匹配的 PyTorch3D，用于从 4096 个点中采样 1024 个点。离线训练时，若策略还需做最远点采样或近邻分组，也要安装 PyTorch3D。

导出、回放和闭环评测还需在 **DexJoCo 根目录** 安装仿真环境。下文的 [`run_policy.sh`](../scripts/run_policy.sh) 会激活 `policy` 并启用 EGL 无界面渲染。

```bash
conda activate policy
python -m pip install -e './dexjoco[policy]'
```

## 1. 在 DexJoCo 导出示教

在 **DexJoCo 根目录** 下载[官方 v1.1 示教](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-v1.1)的初始场景、状态和动作。转换时由仿真环境重新渲染 RGB-D 并生成点云。

```bash
TASK=click_mouse
OUT="../DexMani_Policy/robot_data/dexjoco/$TASK.zarr"

bash scripts/run_policy.sh python -m dexjoco.data.lerobot \
  --output datasets/lerobot_v11 --group rand_obj --tasks "$TASK"
bash scripts/run_policy.sh python -m dexjoco.data.convert_policy \
  --dataset-dir "datasets/lerobot_v11/rand_obj/$TASK" --output "$OUT"
```

导出器逐帧核对本体状态，全部选定回合通过原生成功判定后才生成最终目录。可用 [`replay_policy`](../dexjoco/dexjoco/data/replay_policy.py) 从 Zarr 回放首回合，复核本体状态、动作标签和任务成功判定。

```bash
bash scripts/run_policy.sh python -m dexjoco.data.replay_policy --zarr "$OUT" --episode 0
```

## 2. 在策略仓库训练与续训

在 **DexMani_Policy 根目录** 运行。先查阅[策略配方](https://github.com/haoyangzhanglab/dexmani_policy#策略配方)，选择支持 DexJoCo 的策略。若需下载视觉权重或分阶段训练，请按[策略仓库的训练说明](https://github.com/haoyangzhanglab/dexmani_policy#本地训练)准备。

以下以 DP3 为例。训练时指定 [`eval=dexjoco`](https://github.com/haoyangzhanglab/dexmani_policy/blob/main/dexmani_policy/configs/eval/dexjoco.yaml)，同时选择示教路径 `robot_data/dexjoco/<task>.zarr`、本体状态 `proprio`、动作标签 `action_rotvec` 和评测环境。

```bash
conda activate policy
TASK=click_mouse
POLICY=dp3
RUN="experiments/$POLICY/$TASK/run01"
python -m dexmani_policy.train --config-name="$POLICY" eval=dexjoco \
  task_name="$TASK" hydra.run.dir="$RUN"
```

每次实验使用独立的 `RUN` 目录。策略按配方从同一份 Zarr 读取所需的视觉观测。例如，DP3 只用点云的 XYZ 坐标，使用语义点云的策略还会通过相机内外参将三维点与主相机图像特征对齐。

训练中断后，执行 `python -m dexmani_policy.resume --run "$RUN"` 从该实验的最新断点继续训练。

## 3. 闭环评测

在 **DexMani_Policy 根目录** 沿用训练时的 `RUN`。评测默认加载 `$RUN/checkpoints/latest.pt`，训练启用 EMA 时使用 EMA 权重。

```bash
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

每回合重新采样物体布局和桌高。评测器默认从断点读取观测历史长度和每次规划后执行的动作步数。以 DP3 为例，策略根据最近两帧观测预测一段动作，依次执行前 8 步后重新规划。每个动作推进一个 20 ms 的原生控制步，两次规划之间的仿真时间为 160 ms。

默认用种子 `0 1 2` 各评测 50 回合。`$RUN/eval/<eval_id>/result_details.json` 记录逐回合结果、每个种子的成功率及跨种子的均值和样本标准差。录像和动作回放见[闭环评测与回放](https://github.com/haoyangzhanglab/dexmani_policy#闭环评测与回放)。

## 观测与动作约定

Zarr 的 `data/` 按帧对齐，`observation[t]` 在执行 `action[t]` **之前**采集。状态输入只包含机器人本体信息。末端位姿均在世界系中表示，位置单位为米，关节角和旋转向量的角度单位为弧度。

| 字段 | 单臂表示 | 用途 |
| --- | --- | --- |
| `proprio` | 23 维，末端位置、`wxyz` 四元数、16 个手指关节实测角 | 策略状态输入 |
| `action` | 23 维，末端绝对目标位置、`wxyz` 四元数、16 个手指关节目标 | 导出和专家回放逐行执行的官方 `float64` 动作 |
| `action_rotvec` | 22 维，同一绝对目标用三维旋转向量表示姿态 | 训练标签和闭环评测的动作格式 |

- **相机**　`click_mouse` 使用右侧主相机 `ego_right`，其余五项使用正面主相机 `ego`。`rgb` 和 `depth` 分辨率为 320×320，光轴深度以毫米保存，0 表示无效。腕部相机 `handcam_rgb` 的对应字段带 `wrist_` 前缀。
- **点云**　由主相机浮点深度反投影，裁剪工作空间并移除桌面后得到 4096 点的 `point_cloud_dense`，再用最远点采样得到 1024 点的 `point_cloud`。XYZ 位于机器人 `base` 系，单位为米，RGB 范围为 `[0, 1]`。
- **标定**　`camera_intrinsic` 是 3×3 内参，`camera_extrinsic` 是从 `base` 系到 OpenCV 相机系的 3×4 变换，平移单位为米。两者均按行展开。
- **时间**　物理步长为 2 ms，控制周期为 20 ms。数据文件沿用官方 30 FPS 时间轴，录像读取环境的 `render_fps`。
