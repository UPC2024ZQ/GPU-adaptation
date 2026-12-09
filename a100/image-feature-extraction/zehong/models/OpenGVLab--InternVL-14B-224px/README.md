# InternVL-14B-224px

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="image-feature-extraction"
MODEL="OpenGVLab--InternVL-14B-224px"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/coco_val_bundle_1000"
ENV_NAME="a100-g04-feature4"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/g04-feature4/a100-g04-feature4.tar.gz"
```

## 权重与输入

模型来源为 https://huggingface.co/OpenGVLab/InternVL-14B-224px

在本模型目录准备权重与配置。必要文件包括 `weights/__init__.py`, `weights/config.json`, `weights/configuration_intern_vit.py`, `weights/configuration_internvl.py`, `weights/flash_attention.py`, `weights/model-00001-of-00003.safetensors`, `weights/model-00002-of-00003.safetensors`, `weights/model-00003-of-00003.safetensors`, `weights/model.safetensors.index.json`, `weights/modeling_intern_vit.py`, `weights/modeling_internvl.py`, `weights/modeling_qllama.py`, `weights/preprocessor_config.json`, `weights/pytorch_model-00003-of-00003.bin`, `weights/pytorch_model.bin.index.json`, `weights/special_tokens_map.json`，其余文件见 assets.json。
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/coco_val_bundle_1000` |

**评测样本。** 评测包收录 1,000 个样本，输入为COCO 验证集图像。固定这批样本用于逐一比较两端输出，也控制了特征提取与传输开销。复现时两端使用包内同一份 `input_manifest.jsonl`。

## 按依赖清单自建环境（可选）

使用 Python 3.10.22、PyTorch `2.6.0+cu124` 及支持 CUDA 12.4 的 NVIDIA 驱动。在模型目录执行以下命令。

```bash
conda create -n model-runtime python=3.10.22 pip -y
conda activate model-runtime
python -m pip install -r requirements.txt
python -m pip check
```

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
  python -B inference.py --weights "$WEIGHTS" --bundle "$DATASET_PATH" \
    --output-root "$RUN_DIR" --max-samples 1
```

## 4. 评分

跨设备评分需要两份独立生成的特征。两端使用相同权重、样本及特征定义。单样本检查使用同一条输入，全量评测使用相同的完整输入包。将完整候选端运行目录复制或挂载到评分机器。路径填到直接包含 `evaluation_config.json`、`summary.json`、`input_manifest.jsonl`、`feature_index.jsonl` 和 `features/` 的一层。A100 的 `RUN_DIR` 作为基准放在第一个位置。

```bash
CANDIDATE_RUN="/path/to/910b-results/OpenGVLab--InternVL-14B-224px/result/run_001/inference"
python -B "$PROJECT_ROOT/$TASK/evaluate.py" \
  "$RUN_DIR" "$CANDIDATE_RUN" --output-root "$RUN_BASE/comparison"
```

### 自比快速开始

填好路径并激活环境后，可复制整段做单样本推理和自比。运行目录由命令生成，自比报告保存于 `comparison_self_check/comparison_summary.json`。跨设备验收仍需候选设备生成的特征。

```bash
mkdir -p "$RESULT_ROOT" &&
  RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")" &&
  RUN_DIR="$RUN_BASE/inference" &&
  cd "$MODEL_DIR" &&
  python -B inference.py --weights "$WEIGHTS" --bundle "$DATASET_PATH" \
    --output-root "$RUN_DIR" --max-samples 1 &&
  python -B "$PROJECT_ROOT/$TASK/evaluate.py" \
    "$RUN_DIR" "$RUN_DIR" --output-root "$RUN_BASE/comparison_self_check"
```

在本模型目录执行。两份结果须来自相同权重、输入清单和特征定义。 两个路径分别为 A100 基准 run 和候选设备 run，均须在评分机器上可读。目录内容和组织示例见[任务说明](../../../README.md#两个输入结果目录)。

公共评分器比较同一样本的特征，指标含余弦相似度和数值误差。准备的数据包与模型特征语义见 assets.json 和 inference/ 中的实现。

## 5. 验收结果

核对 comparison_summary.json 中 matched_images 等于本次预期样本数、invalid_images 为 0。登记以下逐样本均值与两端耗时。

| 指标 | 读取位置 |
| --- | --- |
| 余弦相似度 | 比较目录 comparison_summary.json → metrics.cosine.mean |
| 绝对 L2 误差 | 同文件 → metrics.l2_error.mean |
| 相对 L2 误差（以 A100 为基准） | 同文件 → metrics.relative_l2.mean |
| 平均前向耗时（ms/图） | 两端各自运行目录 summary.json → performance.forward_mean_ms_per_image |
