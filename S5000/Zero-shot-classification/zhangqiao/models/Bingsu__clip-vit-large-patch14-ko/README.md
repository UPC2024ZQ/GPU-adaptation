# Bingsu/clip-vit-large-patch14-ko · S5000 零样本图像分类

## S5000 容器部署

按[总 README](../../../README.md)导入统一镜像。权重位于本模型的 `weights/`，共享数据根目录需包含 `imagenet-1k`。本模型的 S5000 全量评测使用 **ImageNet-1K validation，50,000 个样本**。

在项目根目录运行。用 `mthreads-gmi` 查看空闲卡后替换示例卡号。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Zero-shot-classification/zhangqiao/models/Bingsu__clip-vit-large-patch14-ko"
DATASET_ROOT="$PROJECT/dataset"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" smoke
```

小样本通过后，再运行全量推理与评测。

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" full
```

启动脚本在推理后自动调用公共评测。精度和前向耗时保存在本次的 `result/` 子目录。[历史全量指标](result/run_001/metrics.json)。

如果要分开执行推理和评测，先将启动脚本的最后一个参数改为 `shell` 进入容器，然后执行：

```bash
RUN="$MODEL/result/manual_$(date -u '+%Y%m%dT%H%M%S%NZ')"
bash "$ZERO_SHOT_RUNTIME/infer.sh" "$MODEL" full "$RUN"
python -B /workspace/Zero-shot-classification/evaluate.py --run-dir "$RUN"
```

<details>
<summary>原运行说明、对比口径与结果记录</summary>

## 1. 进入模型目录

```bash
cd "/mnt/data/model inference for GPU adaptation/Zero-shot-classification/zhangqiao/models/Bingsu__clip-vit-large-patch14-ko"
```

## 2. 激活 S5000 环境

```bash
source /home/ecs-user/workspace/shared/miniconda3/etc/profile.d/conda.sh
conda activate wangxu_musa
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mthreads-gmi
```

本次使用物理 GPU 6。复跑前用 `mthreads-gmi` 确认目标卡空闲。设置 `MUSA_VISIBLE_DEVICES` 后，进程内以 `musa:0` 访问所选卡。

## 3. 全量推理

```bash
MUSA_VISIBLE_DEVICES=6 python -u inference.py \
  --device musa:0 --runtime native --phase full \
  --batch-size 16 --text-batch-size 128 \
  --output-root result/run_002
```

复跑时选择空的运行目录。模型读取本地 `weights/model.safetensors`，权重 revision 为 `278fc4af1db3edde1f73a501f167600832d0d554`。数据集位于 `/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k`。使用与 A100 一致的 14 个验证集 Parquet 分片、50,000 张图像及分片内批次边界。

## 4. 独立评测

```bash
python ../../../evaluate.py --run-dir result/run_002
```

评测从保存的预测和标签计算 Top-1，并在 `metrics.json` 中汇总前向耗时。正式结果位于 `result/run_001`。原始预测及标签位于该目录的 `scoring/` 下，设备和精度等运行信息位于 `run_metadata.json`。

## A100 对比口径

| 参数 | 设置 |
| --- | --- |
| 数据集 | ILSVRC/imagenet-1k validation，50,000 张，1,000 类 |
| 预处理 | 模型权重目录的 Hugging Face AutoProcessor，RGB 224×224 |
| 精度 | FP32，关闭自动混合精度 |
| 图像批大小 | 16，保留各分片尾批 |
| 文本批大小 | 配置 128，实际每类的 80 条提示词一次编码 |
| 提示词 | 复用 A100 英文 CLIP 80 模板和 ImageNet 类名 |
| 得分 | 文本特征逐条 L2 归一化后按类平均并再归一化，以余弦相似度排名 |
| 前向计时 | 同步计时，包含图像编码及图像特征 L2 归一化，包含首批 |
| 计时排除项 | 数据读取、解码、预处理、主机到设备传输、文本编码和相似度排名 |

A100 原始评测脚本保留在 `inference/a100/imagenet_supplement.py`，原入口保留为 `inference_a100.py`。S5000 使用 MUSA FP32，关闭 MUSA TF32。A100 脚本未显式覆盖 CUDA TF32 设置。

| 平台 | Top-1 | 前向耗时（ms/图） |
| --- | ---: | ---: |
| A100 | 54.700% | 10.441098 |
| S5000 | 54.722% | 9.311346 |

`model_config.json` 中 `current_evaluation` 指向 A100 的 `result/a100_classification_supplement/20261127T160419/metrics.json`。当前目录记录了该次运行的 Top-1。

<!-- results-detail -->

[result/run_001/a100_comparison.json](result/run_001/a100_comparison.json)

</details>
