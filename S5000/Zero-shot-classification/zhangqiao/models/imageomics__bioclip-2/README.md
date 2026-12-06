# imageomics/bioclip-2 · S5000 分类评测

## S5000 容器部署

按[总 README](../../../README.md)导入统一镜像。权重位于本模型的 `weights/`，共享数据根目录需包含 `bioclip_meta_album`。本模型的 S5000 全量评测使用 **Meta-Album 七个子集，16,200 个样本**。

在项目根目录运行。用 `mthreads-gmi` 查看空闲卡后替换示例卡号。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Zero-shot-classification/zhangqiao/models/imageomics__bioclip-2"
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
cd "/mnt/data/model inference for GPU adaptation/Zero-shot-classification/zhangqiao/models/imageomics__bioclip-2"
```

## 2. 激活环境

```bash
source /home/ecs-user/workspace/shared/miniconda3/etc/profile.d/conda.sh
conda activate wangxu_musa
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mthreads-gmi
```

## 3. 全量推理

示例使用物理卡 5。复跑时选择空闲卡和新的结果目录。

```bash
MUSA_VISIBLE_DEVICES=5 python -u inference.py --device musa:0 --runtime native --phase full \
  --batch-size 256 --output-root result/run_002
```

Meta-Album 七个验证子集，共 16,200 张。FP32 权重，图像编码用 FP16 自动混合精度，文本编码用 FP32。按子集沿用原始类别和每类 80 条提示词。 数据集位于 `/mnt/data/model inference for GPU adaptation/dataset/bioclip_meta_album`。

## 4. 独立评测

```bash
python ../../../evaluate.py --run-dir result/run_002
```

| 平台 | Top-1 | 前向耗时（ms/图） |
| --- | ---: | ---: |
| A100 | 39.093% | 无同口径记录 |
| S5000 | 38.994% | 2.422118 |

正式结果包含 `metrics.json`、`forward_timing.json` 和 `a100_comparison.json`。

<!-- latest-result -->

[最新运行结果](result/run_001/a100_comparison.json)

</details>
