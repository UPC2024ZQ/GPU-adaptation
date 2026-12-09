# yolov8m-chest-xray-classification

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="classification"
MODEL="keremberke--yolov8m-chest-xray-classification"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/chest-xray-classification"
ENV_NAME="a100-yolo-classification"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/a100-yolo-classification/a100-yolo-classification.tar.gz"
G01_PYTHON="$ENV_ROOT/a100-g01-classification/bin/python"
```

## 权重与数据

模型来源为 https://huggingface.co/keremberke/yolov8m-chest-xray-classification

在本模型目录准备权重与配置。必要文件包括 `weights/SHA256SUMS`, `weights/best.pt`, `weights/config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset/chest-xray-classification` |

## 可选：按依赖清单自建环境

使用 Python 3.10.21、PyTorch `2.6.0+cu124` 及支持 CUDA 12.4 的 NVIDIA 驱动。在模型目录执行以下命令。

```bash
conda create -n model-runtime python=3.10.21 pip -y
conda activate model-runtime
python -m pip install --no-deps -r requirements.txt
python -c "import cv2, torch; print(cv2.__version__, torch.cuda.is_available())"
```

锁定清单使用 headless OpenCV。安装时保留 `--no-deps`，避免 pip 按 Ultralytics 的包声明额外安装 GUI 版。

## 2. 部署并激活环境

首次解包使用空目录。首次解包前先部署 g01-classification。通过 G01_PYTHON 指定其中的解释器。

```bash
"$G01_PYTHON" -m venv --without-pip "$ENV_DIR" &&
  tar -xzf "$ARCHIVE" -C "$ENV_DIR"
```

后续会话填好路径后直接激活。

```bash
source "$ENV_DIR/bin/activate" &&
  python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

## 3. 推理

默认以 `--max-samples 1` 检查一个样本。全量评测时删除 `--max-samples 1`。

```bash
mkdir -p "$RESULT_ROOT" &&
  RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")" &&
  RUN_DIR="$RUN_BASE/inference" &&
  cd "$MODEL_DIR" &&
  python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" \
    --output-root "$RUN_DIR" --max-samples 1
```

## 4. 评分

```bash
python -B "$PROJECT_ROOT/$TASK/evaluate.py" --run-dir "$RUN_DIR"
```

推理输出包含 inference_output.json 和 scoring_bundle。评分结果见 evaluation_summary.json 与评分包内的 metrics.json。
数据划分和标签映射保留模型实现中的协议，具体限制见 assets.json 与 inference/ 内的实现。

[A100 YOLO environment setup](../../environment/shared/a100-yolo-classification/README.md)

## 5. 验收结果

在本次全量推理的输出目录中核对评分样本数与登记数据集，再读取下表两项。

| 登记指标 | 结果文件 | JSON 字段 |
| --- | --- | --- |
| Top-1 Accuracy | `scoring_bundle/metrics.json` | `metrics.accuracy` |
| 平均前向推理耗时（ms/图） | `inference_summary.json` | `forward_ms_per_image` |
