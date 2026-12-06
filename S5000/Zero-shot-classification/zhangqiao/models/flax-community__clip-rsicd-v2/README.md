# flax-community/clip-rsicd-v2 · S5000 零样本分类

## S5000 容器部署

按[总 README](../../../README.md)导入统一镜像。权重位于本模型的 `weights/`，共享数据根目录需包含 `rsicd`。本模型的 S5000 全量评测使用 **RSICD 有标签测试子集，1,027 个样本**。

在项目根目录运行。用 `mthreads-gmi` 查看空闲卡后替换示例卡号。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Zero-shot-classification/zhangqiao/models/flax-community__clip-rsicd-v2"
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
cd "/mnt/data/model inference for GPU adaptation/Zero-shot-classification/zhangqiao/models/flax-community__clip-rsicd-v2"
```

## 2. 激活 S5000 环境

```bash
source /home/ecs-user/workspace/shared/miniconda3/etc/profile.d/conda.sh
conda activate wangxu_musa
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mthreads-gmi
```

## 3. 全量推理

下例使用物理卡 5，复跑时选择当前空闲卡及新的结果目录。进程内设备编号为 `musa:0`。

```bash
MUSA_VISIBLE_DEVICES=5 python -u inference.py --device musa:0 --runtime native --phase full \
  --batch-size 128 --text-batch-size 30 --output-root result/run_002
```

RSICD 官方带标签测试子集，1,027 张。使用 A100 原始样本清单和 Aerial photograph of {category} 提示词。 输入尺寸为 224×224，精度为 FP32。

数据集位于 `/mnt/data/model inference for GPU adaptation/dataset/rsicd`

## 4. 独立评测

```bash
python ../../../evaluate.py --run-dir result/run_002
```

| 平台 | Top-1 | 前向耗时（ms/图） |
| --- | ---: | ---: |
| A100 | 88.997% | 0.911314 |
| S5000 | 88.997% | 0.807597 |

正式运行完成后，实际结果目录保存 `metrics.json`、`forward_timing.json`、评分包和 `a100_comparison.json`。

<!-- latest-result -->

[最新运行结果](result/run_001/a100_comparison.json)

</details>
