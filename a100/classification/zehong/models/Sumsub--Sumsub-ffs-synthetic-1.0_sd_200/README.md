# Sumsub-ffs-synthetic-1.0_sd_200

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="classification"
MODEL="Sumsub--Sumsub-ffs-synthetic-1.0_sd_200"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/coco/arrow_val"
ENV_NAME="a100-g01-classification"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/g01-classification/a100-g01-classification.tar.gz"
```

## 权重与数据

模型来源为 https://huggingface.co/Sumsub/Sumsub-ffs-synthetic-1.0_sd_200

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/diffusions200M.pt`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--dataset` | `../../../../dataset/coco/arrow_val` |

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

## Timing and evaluation dataset scope

Actual model batch size is 1, workers=0; Parquet read batches are not model batches. --warmup-steps defaults to 3. Device events measure original model forward only, excluding preprocessing, transfers, warmup and scoring. Results: inference_summary.json and batch_timings.csv. Historical CIFAKE result/full has no timing; the current COCO run includes full-set timing.

## COCO real-image evaluation

Current default uses the existing detection-datasets/coco val Arrow package: 4952 real images, all GT by human (raw output column 0). Official pipeline swaps output columns when attaching config labels, so the raw-head order is human, AI. Preprocessing follows publisher pipeline: direct Resize((640,640)), ToTensor, ImageNet mean/std, no crop. Batch=1, workers=0, warmup=3; device events time only forward. Report accuracy as real-image recognition rate; publisher COCO 94.1% is a reference on an unspecified split, not an identical-list benchmark. Original CIFAKE result/full is preserved.

Current evaluation assets and scope are recorded in assets.json: COCO val 4952 real images; accuracy means real-image recognition rate. Original CIFAKE result/full is historical and uses a different dataset. Full measured results are in result/coco_official_20261201. Publisher COCO 94.1% is not an identical-image-list baseline. Pure forward timing uses device events; preprocessing, copies, warmup and scoring are excluded.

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
  python -B inference.py --weights "$WEIGHTS" --dataset "$DATASET_PATH" \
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
| COCO 真实图识别率 | `scoring_bundle/metrics.json` | `metrics.accuracy` |
| 平均前向推理耗时（ms/图） | `inference_summary.json` | `forward_ms_per_image` |
