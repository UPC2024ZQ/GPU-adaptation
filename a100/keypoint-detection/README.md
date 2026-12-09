# A100 关键点检测

本项目支持人体姿态估计和图像特征匹配。使用 NVIDIA A100 和 NVIDIA PyTorch `25.06-py3` 容器。复现时保留项目内部的 `zhangqiao/models/` 目录结构，将权重放在各模型的 `weights/` 下，并准备 COCO 2017 或 HPatches 数据集。

## 1. 还原共享环境

在 Bash 中进入包含 `evaluate.py` 和 `zhangqiao/` 的项目根目录。以下三步在同一个终端里执行。环境包放在项目内的 `zhangqiao/environment/`，默认解压到当前用户的 `.venvs/` 下。也可在运行前将 `VENV_ROOT` 设为其他可写目录。

```bash
TASK_DIR="$(pwd -P)"
VENV_ROOT="${VENV_ROOT:-$HOME/.venvs}"
PYTHON="$VENV_ROOT/zhangqiao-keypoint-a100/bin/python"

if [ ! -x "$PYTHON" ]; then
  mkdir -p "$VENV_ROOT"
  tar -xzf "$TASK_DIR/zhangqiao/environment/keypoint-a100-ngc25.06-py312.tar.gz" \
    -C "$VENV_ROOT"
fi

"$PYTHON" -c 'import torch; print(torch.cuda.get_device_name(0))'
```

## 2. 小样本推理与评测

下例使用 ViTPose Base Simple。更换模型时，从文末索引复制模型目录名。默认数据目录是与本项目同级的 `dataset/`。数据挂载在别处时，将 `DATA_ROOT` 设为包含 `coco2017/` 或 `hpatches-sequences-release/` 的目录。使用其他 GPU 时改 `DEVICE`。

```bash
MODEL="usyd-community--vitpose-base-simple"
DATA_ROOT="${DATA_ROOT:-$TASK_DIR/../dataset}"
DEVICE="cuda:0"
MODEL_DIR="$TASK_DIR/zhangqiao/models/$MODEL"

case "$MODEL" in
  ETH-CVG--lightglue_disk|ETH-CVG--lightglue_superpoint|magic-leap-community--superpoint)
    DATASET="$DATA_ROOT/hpatches-sequences-release"
    TASK_KIND="matching"
    BATCH_SIZE=1
    ;;
  *)
    DATASET="$DATA_ROOT/coco2017"
    TASK_KIND="pose"
    BATCH_SIZE=32
    ;;
esac

RUN="$MODEL_DIR/result/smoke_$(date +%Y%m%d_%H%M%S)"
"$PYTHON" -B "$MODEL_DIR/inference.py" --device "$DEVICE" --runtime native \
  --dataset "$DATASET" --batch-size "$BATCH_SIZE" --phase smoke --limit 2 --output-root "$RUN" &&
"$PYTHON" -B "$TASK_DIR/evaluate.py" --run-dir "$RUN" --dataset "$DATASET" --task "$TASK_KIND"
```

每个模型目录也提供便捷启动脚本。它按模型配置选择批大小，推理结束后调用共享评测脚本。

```bash
VENV_ROOT="$VENV_ROOT" bash "$MODEL_DIR/run-a100.sh" "$DATASET" 0 smoke
```

## 3. 全量推理与评测

```bash
RUN="$MODEL_DIR/result/full_$(date +%Y%m%d_%H%M%S)"
"$PYTHON" -B "$MODEL_DIR/inference.py" --device "$DEVICE" --runtime native \
  --dataset "$DATASET" --batch-size "$BATCH_SIZE" --phase full --output-root "$RUN" &&
"$PYTHON" -B "$TASK_DIR/evaluate.py" --run-dir "$RUN" --dataset "$DATASET" --task "$TASK_KIND"
```

评分写入 `$RUN/metrics.json`。姿态估计查看 COCO OKS AP 和 `forward_timing.json` 中的 ms/人。特征匹配查看单应性 AUC@5 px 和 `completion.json` 中的 ms/图像对。

<details>
<summary>模型索引与评测口径</summary>

| 模型目录 | 任务 | 数据集 | 全量范围 |
|---|---|---|---|
| `ETH-CVG--lightglue_disk` | 特征匹配 | HPatches | 108 序列 / 540 对 |
| `ETH-CVG--lightglue_superpoint` | 特征匹配 | HPatches | 108 序列 / 540 对 |
| `magic-leap-community--superpoint` | 特征匹配 | HPatches | 108 序列 / 540 对 |
| `qualcomm--LiteHRNet` | 人体姿态 | COCO 2017 | 5,000 图 / 6,352 人 · 17 点 |
| `qualcomm--MediaPipe-Pose-Estimation` | 人体姿态 | COCO 2017 | 5,000 图 / 6,352 人 · 上半身 13 点 |
| `usyd-community--vitpose-base-simple` | 人体姿态 | COCO 2017 | 5,000 图 / 6,352 人 · 17 点 |
| `usyd-community--vitpose-plus-base` | 人体姿态 | COCO 2017 | 5,000 图 / 6,352 人 · 17 点 |
| `usyd-community--vitpose-plus-huge` | 人体姿态 | COCO 2017 | 5,000 图 / 6,352 人 · 17 点 |

COCO 2017 数据目录应包含 `val2017/` 和 `annotations/person_keypoints_val2017.json`。姿态评测使用真实人体框。HPatches 沿用项目既有的 540 对评测协议。

</details>
