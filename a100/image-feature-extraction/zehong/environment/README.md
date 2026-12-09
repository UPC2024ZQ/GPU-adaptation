# A100 特征提取验收环境

[任务页](../../README.md) · [模型索引](../README.md) · [模型与环境映射](model_environment.csv)

| 环境标识 | 模型数 | 归档名 |
| --- | ---: | --- |
| g03-feature5 | 25 | `a100-g03-feature5.tar.gz` |
| g04-feature4 | 54 | `a100-g04-feature4.tar.gz` |

## 1. 填写路径

按模型页或环境映射表选择环境，修改 PROJECT_ROOT、ENV_ID 和 ARCHIVE_NAME。归档单独挂载时，填写 ARCHIVE 的实际位置。ENV_ROOT 可指向任意可写且允许执行文件的容器磁盘。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
ENV_ROOT="$HOME/a100-envs"
TASK="image-feature-extraction"
ENV_ID="g04-feature4"
ARCHIVE_NAME="a100-g04-feature4.tar.gz"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/$ENV_ID/$ARCHIVE_NAME"
ENV_DIR="$ENV_ROOT/${ARCHIVE_NAME%.tar.gz}"
```

## 2. 首次解包

在可见 A100 的 Linux x86_64 实例里将归档解包到空目录。

```bash
mkdir -p "$ENV_DIR" &&
  tar -xzf "$ARCHIVE" -C "$ENV_DIR" &&
  "$ENV_DIR/bin/python" "$ENV_DIR/bin/conda-unpack"
```

## 3. 激活并检查

后续会话填好路径后直接激活。解包位置改变时，从归档在新位置重新解包。

```bash
source "$ENV_DIR/bin/activate" &&
  python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

返回模型页继续推理和评分。 [facebook--dinov2-small 快速开始](../models/facebook--dinov2-small/README.md)
