# tencent/DepthCrafter

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="depth-estimation"
MODEL="tencent--DepthCrafter"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT"
PIPELINE_WEIGHTS="$WEIGHTS/pipeline"
ENV_NAME="a100-g02-depth"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/g02-depth/a100-g02-depth.tar.gz"
```

## 权重与数据

模型来源为 https://huggingface.co/tencent/DepthCrafter

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/diffusion_pytorch_model.safetensors`, `weights/pipeline`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--pipeline-weights` | `weights/pipeline` |
| `--dataset-root` | `../../../../dataset` |

相对路径以 `inference.py` 所在的模型目录为基准。迁移时若保持模型内的权重布局及项目的 `dataset/` 布局，默认路径会指向迁移后的文件。自定义 SVD 快照位置可传入 `--pipeline-weights`。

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
  python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --dataset NYUv2 --pipeline-weights "$PIPELINE_WEIGHTS" \
    --output-root "$RUN_DIR" --max-samples 1
```

## 4. 评分

```bash
python -B "$PROJECT_ROOT/$TASK/evaluate.py" --run-dir "$RUN_DIR"
```

评分读取保存的深度预测、数据协议与真实深度，输出 AbsRel、RMSE、Log10 和 delta 指标。尺度对齐、裁剪和深度范围按 prediction_type 与数据协议处理，详见任务 README。

## 5. 验收结果

评分完成后，在本次 `--output-root` 指定的目录中读取结果。按登记表选定的全量测试集取值，将下表中的 `<数据集>` 替换为实际名称（如 `NYUv2`）。

| 登记指标 | 结果文件与 JSON 字段 | 含义 |
| --- | --- | --- |
| AbsRel | `summary.json` → `datasets.<数据集>.metrics.abs_rel` | 平均绝对相对误差，越低越好 |
| δ1 | `summary.json` → `datasets.<数据集>.metrics.delta1` | 预测深度与真实深度的比值及其倒数均小于 1.25 的有效像素比例，越高越好 |
| 平均前向推理耗时（ms/图） | `inference_summary.json` → `datasets.<数据集>.forward_ms_per_image`；评分后也可读 `summary.json` → `datasets.<数据集>.evaluation.forward_ms_per_image` | 推理阶段记录的每图平均前向时间 |
