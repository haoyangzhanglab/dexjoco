# DexJoCo 单臂 rand_obj 训练与评测

DP3、ManiFlow 和 FlowMatch 共用六项任务的示教，每个任务单独训练和评测。已有 `robot_data/dexjoco/<task>.zarr` 时，可[直接训练](#2-在策略仓库训练与续训)。

以下命令假设 `dexjoco/` 和 `DexMani_Policy/` 位于同一目录。按 [DexMani Policy 安装说明](https://github.com/haoyangzhanglab/dexmani_policy#安装与数据准备) 准备 Conda `policy` 环境，安装与 PyTorch、CUDA 匹配的 PyTorch3D。导出、回放和闭环评测还需在 **DexJoCo 根目录** 安装仿真环境。

```bash
conda activate policy
python -m pip install -e './dexjoco[policy]'
```

## 1. 在 DexJoCo 导出示教

在 **DexJoCo 根目录** 下载 [v1.1 示教](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-v1.1)，回放官方动作并通过 EGL 渲染双相机 RGB-D。只导出一项任务时，设置 `TASKS=(click_mouse)` 即可。

```bash
OUT=../DexMani_Policy/robot_data/dexjoco
TASKS=(water_plant hammer_nail pick_bucket fold_glasses pinch_tongs click_mouse)
bash scripts/run_policy.sh python -m dexjoco.data.lerobot \
  --output datasets/lerobot_v11 --group rand_obj --tasks "${TASKS[@]}"

for task in "${TASKS[@]}"; do
    bash scripts/run_policy.sh python -m dexjoco.data.convert_policy \
      --dataset-dir "datasets/lerobot_v11/rand_obj/$task" \
      --output "$OUT/$task.zarr" || break
done
```

每个任务 100 回合，六项共 237,392 帧，约 23.33 GiB。每条轨迹都须通过任务原生成功判定。导出器不会覆盖已有目录。

以下命令核对 `click_mouse` 首回合的图像、标定和点云。去掉 `--episode 0 --check-visuals` 可检查该任务全部回合的成功判定、本体状态和动作标签。

```bash
bash scripts/run_policy.sh python -m dexjoco.data.replay_policy \
  --zarr "$OUT/click_mouse.zarr" --episode 0 --check-visuals
```

## 2. 在策略仓库训练与续训

从本节起在 **DexMani_Policy 根目录** 运行。三种策略都使用本体状态 `proprio` 和动作标签 `action_rotvec`，默认读取预采样的 1024 点。

| 配方 | 视觉输入 |
|---|---|
| `dp3` | 点云 XYZ |
| `maniflow` | 点云 XYZRGB，编码器再采样到 256 点 |
| `flowmatch` | 点云 XYZ、主相机 RGB、内参和外参 |

以下示例用 DP3 训练 `click_mouse`。改用 FlowMatch 时，先在 `policy` 环境执行 `bash scripts/download_pretrained.sh` 下载 DINOv2-small 权重。

```bash
conda activate policy
POLICY=dp3
TASK=click_mouse
RUN="experiments/$POLICY/$TASK/run01"
python -m dexmani_policy.train --config-name="$POLICY" +eval=dexjoco_env \
  task_name="$TASK" hydra.run.dir="$RUN"
```

可在训练命令末尾加 `+max_updates=100` 先试跑 100 步。继续训练时执行 `python -m dexmani_policy.training.resume --run "$RUN"`。

**批量训练**覆盖三种策略和六项任务，共 18 组实验。每组默认用 100 条示教、种子 42 训练 100,000 步，结果保存在 `experiments/<policy>/<task>/<run>/`。

```bash
conda activate policy
bash scripts/download_pretrained.sh
for recipe in dp3 maniflow flowmatch; do
    bash scripts/train_dexjoco.sh "$recipe" || break
done
```

做 **4096 点对照**时，另设实验目录，在单任务训练命令中加 `dataset.point_cloud_key=point_cloud_dense` 切换数据源。若要让编码器也使用全部 4096 点，再加 `agent.encoder.num_points=4096`。

## 3. 闭环评测

将 `RUN` 设为要评测的实验目录。主实验使用 EMA 权重，每次同步执行 8 个动作后重新预测。每个模型用种子 0、1、2 各评测 50 回合。

```bash
RUN=experiments/dp3/click_mouse/run01
eval_cmd=(bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
          --checkpoint checkpoints/latest.pt --weights ema --action-steps 8
          --eval-seeds 0 1 2 --episodes-per-seed 50 --deterministic-cudnn
          --skip-intermediate-observations)
"${eval_cmd[@]}"
```

用同一份权重做动作融合对照时，执行 `"${eval_cmd[@]}" --blend-actions`。两次评测都同步重规划，对照组会融合前后两次预测的重叠动作。[官方推理流程](custom_policy_integration.md#action-chunks)采用异步推理，比较成功率时需注明差异。

结果保存在 `$RUN/eval/<eval_id>/result_details.json`。每项任务报告三个种子的成功率均值和样本标准差。汇总六项任务时，先在每个种子下对六项成功率等权平均，再跨种子统计。

### 录像与回放

录像时省略 `--skip-intermediate-observations`。以下命令先保存主视角录像和动作，再回放同一回合并导出多视角视频。

```bash
EVAL_DIR="$RUN/eval/replay_example"
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" \
  --eval-seeds 0 --episodes-per-seed 1 --video --save-replay --output-dir "$EVAL_DIR"
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.replay_eval \
  --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0 \
  --modalities rgb --width 320 --height 320
```

## 观测与动作约定

`rand_obj` 每回合随机化物体布局和桌高。主视角沿用[任务配置](../configs/rand_obj)，[click_mouse](../configs/rand_obj/click_mouse.yaml) 用右侧相机 `ego_right`，其余五项用正面相机 `ego`。主相机和腕部相机 `handcam_rgb` 均以 320×320 渲染。

FlowMatch 在训练和评测时将主 RGB 全图抗锯齿缩放至 224×224，同步调整内参，点云和外参保持不变。三种策略均不读取腕部图像和深度数组。

Zarr v2 使用无损压缩。`data/` 下的数组按帧对齐，`meta/episode_ends` 记录各回合的结束位置（不含该行）。每行观测采集于对应动作执行前。

| 字段 | 单帧形状与类型 | 含义 |
|---|---|---|
| `rgb`、`wrist_rgb` | 320×320×3 uint8 | 主相机、腕部相机 RGB |
| `depth`、`wrist_depth` | 320×320 uint16 | 光轴深度，单位毫米，0 表示无效 |
| `camera_intrinsic`、`wrist_camera_intrinsic` | 9 float32 | 3×3 内参，按行展开 |
| `camera_extrinsic`、`wrist_camera_extrinsic` | 12 float32 | 从机器人 `base` 到 OpenCV 相机系的 3×4 变换，按行展开，平移单位米 |
| `point_cloud`、`point_cloud_dense` | 1024×6、4096×6 float32 | `base` 系 XYZ（米）和 RGB（0 至 1） |
| `proprio` | 23 float32 | 世界系末端位置、wxyz 四元数、16 个手指关节实测角 |
| `action_rotvec` | 22 float32 | 策略目标，世界系绝对位置、旋转向量、16 个手指关节目标 |
| `action` | 23 float64 | 专家回放使用的原始动作，旋转用 wxyz 四元数表示 |

[点云](../dexjoco/dexjoco/policy_env.py)由主相机的原始浮点深度反投影得到。先在世界系按 `[-0.90, -0.70, 0.90]` 至 `[0.30, 0.70, 1.80]` 米裁剪，再用点云高度的众数估计并移除桌面，不读取仿真桌高。经 5 mm 体素采样后选取 4096 点，再用最远点采样（FPS）选出 1024 点。两份点云的原点均为 XML 的 `base`，位于世界坐标 `[-0.8, 0, 0.924]` 米。保存的毫米深度已量化，精确复现点云需回放示教。

每个动作对应一个 20 ms 控制步，物理步长为 2 ms。数据时间轴与录像沿用每秒 30 帧。
