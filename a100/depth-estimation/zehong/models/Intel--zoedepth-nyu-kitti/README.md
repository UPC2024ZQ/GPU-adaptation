# Intel/zoedepth-nyu-kitti

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="depth-estimation"
MODEL="Intel--zoedepth-nyu-kitti"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT"
ENV_NAME="a100-g02-depth"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/g02-depth/a100-g02-depth.tar.gz"
```

## 权重与数据

模型来源 https://huggingface.co/Intel/zoedepth-nyu-kitti 。weights/ 包含独立 config.json、preprocessor_config.json、model.safetensors；详细范围见 assets.json。

NYUv2 使用项目 dataset/NYUv2 下完整654张测试图及深度GT。不下载其他骨干，不依赖外部个人源码。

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
  python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --dataset NYUv2 --attention eager \
    --output-root "$RUN_DIR" --max-samples 1
```

## 4. 评分

```bash
python -B "$PROJECT_ROOT/$TASK/evaluate.py" --run-dir "$RUN_DIR"
```

从本模型目录执行：

默认batch=1、workers=4、预热3次、FP32。显式设置ZoeDepth backbone attention为eager并校验实际配置，不允许SDPA；不使用torch.compile。eager约束的是模型注意力实现，不是CPU回退。双端均执行原图和水平翻转两个模型前向，融合后评价；纯前向耗时为两个设备事件时长之和，排除预处理、传输、翻转与融合。指标abs_rel、delta1等由公共evaluate.py离线计算。单样本加--max-samples 1并使用新的输出目录；不能将单样本当全量精度。

## 5. 验收结果

评分完成后，在本次 `--output-root` 指定的目录中读取结果。按登记表选定的全量测试集取值，将下表中的 `<数据集>` 替换为实际名称（如 `NYUv2`）。

| 登记指标 | 结果文件与 JSON 字段 | 含义 |
| --- | --- | --- |
| AbsRel | `summary.json` → `datasets.<数据集>.metrics.abs_rel` | 平均绝对相对误差，越低越好 |
| δ1 | `summary.json` → `datasets.<数据集>.metrics.delta1` | 预测深度与真实深度的比值及其倒数均小于 1.25 的有效像素比例，越高越好 |
| 平均前向推理耗时（ms/图） | `inference_summary.json` → `datasets.<数据集>.forward_ms_per_image`；评分后也可读 `summary.json` → `datasets.<数据集>.evaluation.forward_ms_per_image` | 推理阶段记录的每图平均前向时间 |
