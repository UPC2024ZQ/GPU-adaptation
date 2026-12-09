# MambaVision-L-21K

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="classification"
MODEL="nvidia--MambaVision-L-21K"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/ILSVRC___imagenet-1k"
ENV_NAME="mamba2"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/mamba2/mamba2.tar.gz"
PYTHON312="/usr/bin/python3.12"
```

## 权重与数据

权重来源和必要文件见 [assets.json](assets.json)。

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/configuration_mambavision.py`, `weights/model.safetensors`, `weights/modeling_mambavision.py`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset/ILSVRC___imagenet-1k` |

## 可选：按依赖清单自建环境

使用 Python 3.12.3、PyTorch `2.6.0+cu126` 及支持 CUDA 12.6 的 NVIDIA 驱动。在模型目录执行以下命令。

```bash
conda create -n model-runtime python=3.12.3 pip -y
conda activate model-runtime
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0+cu126 torchvision==0.21.0+cu126 torchaudio==2.6.0+cu126
python -m pip install setuptools==78.1.0 wheel==0.48.0 ninja==1.13.2 packaging==26.3
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
```

如有与 Python、PyTorch 和平台 ABI 匹配的 CUDA 扩展 wheel，请放在 `wheelhouse/`。从源码构建时，通过 `CUDA_HOME` 和 `PATH` 指定带 `nvcc` 的兼容 CUDA Toolkit。

## 使用 wheel 安装

若有与 Python 3.12、PyTorch 2.6.0+cu126 和系统 ABI 匹配的 causal-conv1d 与 mamba-ssm wheel，可将它们放到 wheelhouse 目录。在上面的 PyTorch 与构建依赖安装命令之后，执行：

 ```bash
python -m pip install --find-links ./wheelhouse --no-build-isolation -r requirements.txt
```

## 2. 部署并激活环境

首次解包使用空目录。首次解包需要系统 Python 3.12 和 venv 模块。通过 PYTHON312 修改解释器位置。

```bash
"$PYTHON312" -m venv --without-pip "$ENV_DIR" &&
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

保持推理时的 mamba2 环境激活，在本模型目录运行分类任务的公共评分器。

推理输出包含 inference_output.json 和 scoring_bundle。评分结果见 evaluation_summary.json 与评分包内的 metrics.json。
数据划分和标签映射保留模型实现中的协议，具体限制见 assets.json 与 inference/ 内的实现。

## 5. 验收结果

在本次全量推理的输出目录中核对评分样本数与登记数据集，再读取下表两项。

| 登记指标 | 结果文件 | JSON 字段 |
| --- | --- | --- |
| Top-1 Accuracy | `scoring_bundle/metrics.json` | `metrics.accuracy` |
| 平均前向推理耗时（ms/图） | `inference_summary.json` | `forward_ms_per_image` |
