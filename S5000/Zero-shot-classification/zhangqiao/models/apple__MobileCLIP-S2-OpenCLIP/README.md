# MobileCLIP-S2 OpenCLIP 在 S5000 上的推理与评测

## S5000 容器部署

按[总 README](../../../README.md)导入统一镜像。权重位于本模型的 `weights/`，共享数据根目录需包含 `imagenet-1k`。本模型的 S5000 全量评测使用 **ImageNet-1K validation，50,000 个样本**。

在项目根目录运行。用 `mthreads-gmi` 查看空闲卡后替换示例卡号。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Zero-shot-classification/zhangqiao/models/apple__MobileCLIP-S2-OpenCLIP"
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

本模型使用本地 `apple/MobileCLIP-S2-OpenCLIP` 权重和 80 套 CLIP 提示词，为 ImageNet-1K 的 1,000 类构建零样本文本分类器。推理保存逐图预测，独立评分读取已保存的输出计算 Top-1。

## 1. 进入模型目录并激活环境

在同一个 S5000 Bash 终端依次执行三节命令。复用服务器已有的 `wangxu_musa`，OpenCLIP 3.2.0 及少量附加依赖放在模型自己的 `inference/vendor/`。

```bash
PROJECT="/mnt/data/model inference for GPU adaptation"
MODEL="$PROJECT/Zero-shot-classification/zhangqiao/models/apple__MobileCLIP-S2-OpenCLIP"
DATASET="$PROJECT/dataset/imagenet-1k"

cd "$MODEL"
source /home/ecs-user/workspace/shared/miniconda3/etc/profile.d/conda.sh
conda activate wangxu_musa
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUSA_VISIBLE_DEVICES=5
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python -B -c 'import torch, torch_musa; print(torch.__version__, torch.musa.get_device_name(0))'
```

先用 `mthreads-gmi` 检查 GPU 占用。示例将物理 GPU 5 映射为 `musa:0`，复跑时可换一张空闲卡。S5000 使用 MUSA 环境，已有环境可直接激活。

## 2. 运行全量推理

```bash
RUN="$MODEL/result/run_002"
python -B inference.py \
  --dataset "$DATASET" --device musa:0 --runtime native \
  --batch-size 32 --text-batch-size 512 --phase full --output-root "$RUN"
```

使用 ImageNet-1K 的完整 50,000 张验证图。推理从 `val/` 读取由官方分片提取的原始图片，按 `hf_labels.csv` 和冻结索引核对标签、分片行号及图片 SHA-256。模型按 checkpoint 配置使用短边双线性缩放、256×256 中心裁剪、FP16 和 80 套提示词。权重严格加载，运行时使用本地文件。

选择新的 `result/` 子目录。可用 `--phase smoke` 试跑前 32 张，或用 `--check-inputs` 先检查权重和标签绑定。完成后，`scoring/predictions.json` 保存逐图 Top-1 预测，`scoring/annotations.json` 保存标准化标签，`forward_timing.json` 记录 `mean_forward_ms_per_image`。计时包含首次图像编码器前向和同步，解码、预处理、文本分类器构建、相似度计算与评分位于计时区间外。

## 3. 运行独立评测

```bash
python -B evaluate.py --run-dir "$RUN"
```

模型目录的 `evaluate.py` 复用零样本项目的标准 Top-1 评分器，读取并验证预测和标签。结果写入 `$RUN/metrics.json`，其中 `top1_accuracy` 为 0–1 小数。正式 S5000 结果位于 `result/run_001/`。


## S5000 全量结果

物理 GPU 5，FP16，batch size 32。50,000 张中识别正确 37,219 张，Top-1 为 **74.438%**，平均图像编码器前向耗时为 **2.816567 ms/图**。

- [独立评测结果](result/run_001/metrics.json)
- [运行与计时记录](result/run_001/forward_timing.json)

</details>
