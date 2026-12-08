# aimv2-3b-patch14-448

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="image-feature-extraction"
MODEL="apple--aimv2-3B-patch14-448"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/imagenet_1k_feature_bundle_1000"
ENV_NAME="a100-g04-feature4"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/g04-feature4/a100-g04-feature4.tar.gz"
```

## 权重与输入

模型来源为 https://huggingface.co/apple/aimv2-3B-patch14-448

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/configuration_aimv2.py`, `weights/model.safetensors`, `weights/modeling_aimv2.py`, `weights/preprocessor_config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/imagenet_1k_feature_bundle_1000` |

### 默认验收子集

复现登记结果时，A100 和 910B 直接使用同一份 `imagenet_1k_feature_bundle_1000`。输入包把原图、样本 ID 和内容指纹绑定在一起，评分器据此逐图配对两端保存的特征。

默认验收集从 ImageNet-1K 验证集的每个类别选取 1 张图片，共 1,000 张。这样既覆盖全部类别，也控制了两端提取、保存和传输完整特征张量的开销。验收指标衡量这批固定样本上的跨设备输出差异。数据版本与抽样规则见 [dataset_manifest.json](inference/data_description/dataset_manifest.json)，每张图对应的源分片、行号和 SHA-256 见输入包中的 `input_manifest.jsonl`。

### 使用自己的图片（可选）

已有默认包时，直接执行下文推理命令。若要比较另一批原图，在模型目录运行一次：

```bash
python prepare_inputs.py --source /path/to/original_images --output /path/to/new_bundle
```

`prepare_inputs.py` 检查图片是否可读，原样复制图片并生成清单。输出路径须位于源目录之外且尚未创建。将生成的同一份包交给两端，各自在推理命令中用 `--bundle` 指向它；缩放与归一化由模型推理入口完成。脚本默认收录全部图片，可选的 `--count N` 按内容哈希、源相对路径排序取前 N 张。用 `--count 1000` 得到的是自定义子集，复现登记结果请使用上面的逐类抽样包。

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

单样本检查从标准包生成一条输入。全量评测时，以 `DATASET_PATH` 指向完整输入包并运行下方的全量命令。

```bash
mkdir -p "$RESULT_ROOT" &&
  RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")" &&
  RUN_DIR="$RUN_BASE/inference" &&
  cd "$MODEL_DIR" &&
python - "$DATASET_PATH" "$RUN_BASE/sample_bundle" <<'PY' &&
import json
import shutil
import sys
from pathlib import Path

source, target = map(Path, sys.argv[1:])
with (source / "input_manifest.jsonl").open(encoding="utf-8") as manifest:
    line = next(row for row in manifest if row.strip())
relative = Path(json.loads(line)["relative_path"])
image = target / relative
image.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(source / relative, image)
(target / "input_manifest.jsonl").write_text(line, encoding="utf-8")
PY
python -B inference.py --weights "$WEIGHTS" --bundle "$RUN_BASE/sample_bundle" \
    --output-root "$RUN_DIR"
```

```bash
mkdir -p "$RESULT_ROOT" &&
  RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")" &&
  RUN_DIR="$RUN_BASE/inference" &&
  cd "$MODEL_DIR" &&
  python -B inference.py --weights "$WEIGHTS" --bundle "$DATASET_PATH" \
    --output-root "$RUN_DIR"
```

## 4. 评分

跨设备评分需要两份独立生成的特征。两端使用相同权重、样本及特征定义。单样本检查使用同一条输入，全量评测使用相同的完整输入包。将完整候选端运行目录复制或挂载到评分机器。路径填到直接包含 `evaluation_config.json`、`summary.json`、`input_manifest.jsonl`、`feature_index.jsonl` 和 `features/` 的一层。A100 的 `RUN_DIR` 作为基准放在第一个位置。

```bash
CANDIDATE_RUN="/path/to/910b-results/apple--aimv2-3B-patch14-448/result/run_001/inference"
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
python - "$DATASET_PATH" "$RUN_BASE/sample_bundle" <<'PY' &&
import json
import shutil
import sys
from pathlib import Path

source, target = map(Path, sys.argv[1:])
with (source / "input_manifest.jsonl").open(encoding="utf-8") as manifest:
    line = next(row for row in manifest if row.strip())
relative = Path(json.loads(line)["relative_path"])
image = target / relative
image.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(source / relative, image)
(target / "input_manifest.jsonl").write_text(line, encoding="utf-8")
PY
python -B inference.py --weights "$WEIGHTS" --bundle "$RUN_BASE/sample_bundle" \
    --output-root "$RUN_DIR" &&
  python -B "$PROJECT_ROOT/$TASK/evaluate.py" \
    "$RUN_DIR" "$RUN_DIR" --output-root "$RUN_BASE/comparison_self_check"
```

单图检查时，从输入清单取第一条记录生成单图数据包，再执行推理。终端指令可以参考如下：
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
