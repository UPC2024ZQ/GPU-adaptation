# A100 图像分类验收环境

[任务页](../../README.md) · [模型索引](../README.md) · [模型与环境映射](model_environment.csv)

| 环境标识 | 模型数 | 归档名 |
| --- | ---: | --- |
| a100-yolo-classification | 1 | `a100-yolo-classification.tar.gz` |
| clip-hqq-a100-py311 | 1 | `clip-hqq-a100-py311.tar.gz` |
| g01-classification | 73 | `a100-g01-classification.tar.gz` |
| mamba2 | 2 | `mamba2.tar.gz` |

## 1. 填写路径

按模型页或环境映射表选择环境，修改 PROJECT_ROOT、ENV_ID 和 ARCHIVE_NAME。归档单独挂载时，填写 ARCHIVE 的实际位置。ENV_ROOT 可指向任意可写且允许执行文件的容器磁盘。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
ENV_ROOT="$HOME/a100-envs"
TASK="classification"
ENV_ID="g01-classification"
ARCHIVE_NAME="a100-g01-classification.tar.gz"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/$ENV_ID/$ARCHIVE_NAME"
ENV_DIR="$ENV_ROOT/${ARCHIVE_NAME%.tar.gz}"
```

## 2. 首次解包

在可见 A100 的 Linux x86_64 实例里将归档解包到空目录。下面的命令适用于 g01-classification 和 clip-hqq-a100-py311。其余两个环境用各自的小节。

```bash
mkdir -p "$ENV_DIR" &&
  tar -xzf "$ARCHIVE" -C "$ENV_DIR" &&
  "$ENV_DIR/bin/python" "$ENV_DIR/bin/conda-unpack"
```

### mamba2

用本机 Python 3.12 的 venv 模块创建空环境。若使用其他解释器位置，修改 PYTHON312。

```bash
PYTHON312="/usr/bin/python3.12"
"$PYTHON312" -m venv --without-pip "$ENV_DIR" &&
  tar -xzf "$ARCHIVE" -C "$ENV_DIR"
```

### a100-yolo-classification

先部署 g01-classification，再用该环境的解释器创建空环境。若 g01 解包在其他位置，修改 G01_PYTHON。

```bash
G01_PYTHON="$ENV_ROOT/a100-g01-classification/bin/python"
"$G01_PYTHON" -m venv --without-pip "$ENV_DIR" &&
  tar -xzf "$ARCHIVE" -C "$ENV_DIR"
```

## 3. 激活并检查

后续会话填好路径后直接激活。解包位置改变时，从归档在新位置重新解包。

```bash
source "$ENV_DIR/bin/activate" &&
  python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

返回模型页继续推理和评分。 [espejelomar--fastai-pet-breeds-classification 快速开始](../models/espejelomar--fastai-pet-breeds-classification/README.md)
