# swinv2-base-patch4-window12-192-22k

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="classification"
MODEL="microsoft--swinv2-base-patch4-window12-192-22k"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/ILSVRC___imagenet-1k"
ENV_NAME="a100-g01-classification"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/g01-classification/a100-g01-classification.tar.gz"
```

## 权重与数据

模型来源为 https://huggingface.co/microsoft/swinv2-base-patch4-window12-192-22k

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/preprocessor_config.json`, `weights/pytorch_model.bin`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset/ILSVRC___imagenet-1k` |

## 可选：按依赖清单自建环境

使用 Python 3.10.21、PyTorch `2.6.0+cu124` 及支持 CUDA 12.4 的 NVIDIA 驱动。在模型目录执行以下命令。

```bash
conda create -n model-runtime python=3.10.21 pip -y
conda activate model-runtime
python -m pip install -r requirements.txt
python -m pip check
```

该环境使用 GUI 版 OpenCV，目标系统需要提供 `libGL.so.1` 等系统库。

## 使用 wheel 安装

网络不稳定时，可在同平台、同 Python 版本的环境中预下载 wheel，再将 wheelhouse 复制到目标机。在模型目录激活目标环境后执行：

```bash
python -m pip download --only-binary=:all: --dest ./wheelhouse -r requirements.txt
python -m pip install --no-index --find-links ./wheelhouse -r requirements.txt
```

## ImageNet-1K restricted scoring

The original 21,841-way head is unchanged. After forward timing ends, select the 1,000 columns in official map22kto1k.txt order. GT and predictions use ImageNet-1K indices. This reports restricted_1k_top1_accuracy through the standard evaluator accuracy field, not 22K-open-set accuracy. Full validation requires exactly 50,000 images from one canonical snapshot.

## Metric provenance and reproducible protocol

- Checkpoint: microsoft/swinv2-base-patch4-window12-192-22k, original 21,841-way classification head. No retraining or head replacement.
- Dataset: ImageNet-1K validation, 50,000 images, GT indices 0..999. This is not an ImageNet-22K image dataset. Default: ../../../../dataset/ILSVRC___imagenet-1k. Select one complete Arrow snapshot; do not concatenate duplicate/incomplete caches.
- Mapping: inference/map22kto1k.txt, from https://github.com/microsoft/Swin-Transformer/blob/main/data/map22kto1k.txt . Entry i selects the checkpoint output column corresponding to ImageNet-1K label i. Mapping is fixed for all images and independent of each image's GT.
- Prediction: logits_1k = logits_22k[:, mapping]; argmax(logits_1k) is compared against original 1K GT. No per-image GT filtering. The output tensor saved by this entry is the selected 1K logits.
- Primary metric: ImageNet-1K restricted Top-1. Public evaluate.py reports it as accuracy/top1_accuracy; Top-5 uses the same 1K candidates. protocol.json records the candidate space and mapping checksum. This is NOT 22K-open-set Top-1.
- Historical reference only: the old NPU run reported open-set Top-1=55.508% and restricted Top-1=82.442% on the same 50,000 images. These are different decision spaces, not a GPU/NPU precision gap. A new run must be scored; historical values are not guaranteed outputs.
- Timing: original full model forward uses device events. Selecting 1K columns and generating predictions happen after the forward event ends. Read forward_ms_per_image from inference_summary.json, not from offline scoring.
- Outputs: inference_output.json, logits.npy, predictions.csv, batch_timings.csv and scoring_bundle/{annotations,predictions,protocol}.json. Offline evaluation writes evaluation_summary.json and scoring_bundle/metrics.json.

## 2. 部署并激活环境

首次解包使用空目录。

```bash
mkdir -p "$ENV_DIR" &&
  tar -xzf "$ARCHIVE" -C "$ENV_DIR" &&
  "$ENV_DIR/bin/python" "$ENV_DIR/bin/conda-unpack"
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

## 5. 验收结果

在本次全量推理的输出目录中核对评分样本数与登记数据集，再读取下表两项。

| 登记指标 | 结果文件 | JSON 字段 |
| --- | --- | --- |
| Top-1 Accuracy | `scoring_bundle/metrics.json` | `metrics.accuracy` |
| 平均前向推理耗时（ms/图） | `inference_summary.json` | `forward_ms_per_image` |
