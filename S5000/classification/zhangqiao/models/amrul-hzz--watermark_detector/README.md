# amrul-hzz--watermark_detector 在 S5000 上的推理与评测

使用本地模型权重在摩尔线程 S5000 上执行图像分类。模型推理位于 `inference/predict.py`，推理输出供公共 `classification/evaluate.py` 独立评分。

## S5000 部署

以下四步使用当前 S5000 上已有的镜像包、代码、权重和评测数据集，可在 Bash 中直接按顺序执行。第 1、2 步在宿主机执行。第 2 步进入容器后，第 3、4 步在同一个容器终端执行。

本模型使用共享的 PyTorch/MUSA 镜像 `zhangqiao-classification-s5000-unified:1.0`。

在新 S5000 上复现时，先准备兼容 MUSA SDK 5.2.0 的驱动、Docker 和 MT Container Toolkit，再从 GitHub 拉取指定版本的代码，例如 `git clone --branch <验收标签> <仓库地址> S5000`，并准备镜像包、权重和数据集。把下方的宿主机路径和物理 GPU 编号换成验收机的实际值。

### 1. 校验并导入镜像

镜像包和 SHA-256 校验文件位于 [统一镜像说明](../../environment/README.md)。在新机器上将镜像包和校验文件放在同一目录。如果当前用户无法直接访问 Docker，以下命令会通过 `sudo docker` 执行，需要有相应的 sudo 权限。

```bash
cd "/mnt/data/model inference for GPU adaptation/classification/zhangqiao/environment" && (
  DOCKER=(docker)
  if ! docker info >/dev/null 2>&1; then
    DOCKER=(sudo docker)
  fi
  IMAGE=zhangqiao-classification-s5000-unified:1.0
  sha256sum -c s5000-classification-unified-1.0.tar.gz.sha256 && \
    "${DOCKER[@]}" image load -i s5000-classification-unified-1.0.tar.gz && \
    "${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}}'
)
```

### 2. 进入代码目录并启动环境

先在宿主机用 `mthreads-gmi` 确认 GPU 6 空闲。如果 GPU 6 在用，将 `GPU=6` 改为实际空闲卡号。复制整段命令，保留数据集路径两侧的引号。默认使用模型目录下的 `weights/`，也可将 `WEIGHTS_DIR` 指向外部权重目录。权重目录需包含 `model_files.sha256` 及对应模型文件，包括 `config.json`、`preprocessor_config.json`、`pytorch_model.bin`。

```bash
REPO="/mnt/data/model inference for GPU adaptation"
DATASET="/mnt/data/model inference for GPU adaptation/dataset/scenery_watermarks"
MODEL_PATH="/workspace/classification/zhangqiao/models/amrul-hzz--watermark_detector"
WEIGHTS_DIR="$REPO${MODEL_PATH#/workspace}/weights"
GPU=6

DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  DOCKER=(sudo docker)
fi
IMAGE=zhangqiao-classification-s5000-unified:1.0

device_groups=()
for group in video render; do
  if entry="$(getent group "$group")"; then
    IFS=: read -r _ _ group_id _ <<< "$entry"
    device_groups+=(--group-add "$group_id")
  fi
done

if [[ -f "$REPO/classification/evaluate.py" &&
      -d "$DATASET" &&
      -f "$WEIGHTS_DIR/model_files.sha256" &&
      -f "$WEIGHTS_DIR/config.json" &&
      -f "$WEIGHTS_DIR/preprocessor_config.json" &&
      -f "$WEIGHTS_DIR/pytorch_model.bin" ]]; then
  "${DOCKER[@]}" run --rm -it --runtime=mthreads --network none --shm-size=8g \
    --user "$(id -u):$(id -g)" "${device_groups[@]}" \
    -e "MTHREADS_VISIBLE_DEVICES=$GPU" -e MTHREADS_DRIVER_CAPABILITIES=compute,utility \
    -e HOME=/tmp -e HF_HOME=/tmp/huggingface -e USER=s5000 -e LOGNAME=s5000 \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    --mount "type=bind,src=$REPO,dst=/workspace" \
    --mount "type=bind,src=$DATASET,dst=/evaluation-data,readonly" \
    --mount "type=bind,src=$WEIGHTS_DIR,dst=$MODEL_PATH/weights,readonly" \
    -w /workspace "$IMAGE" bash
else
  printf '%s\n' '请检查代码仓库、评测数据集路径和模型权重目录。' >&2
fi
```

进入容器后，镜像内的 Python 环境已可用。该物理卡在容器中映射为 `musa:0`。在容器内运行以下命令确认 GPU 可用。

```bash
python -B -c 'import torch, torch_musa; assert torch.musa.is_available() and torch.musa.device_count() == 1; print(torch.musa.get_device_name(0))'
```

### 3. 在容器内运行推理

先执行 32 张小样本验证。正式验收时将 `PHASE=full` 后重新执行这一段，使用本模型协议规定的完整评测范围。原评测配置为 FP32，batch size 为 32。每次使用新的结果目录。

```bash
MODEL=/workspace/classification/zhangqiao/models/amrul-hzz--watermark_detector
PHASE=smoke
RUN="$MODEL/result/${PHASE}_$(date -u '+%Y%m%dT%H%M%S%NZ')"

args=()
if [[ "$PHASE" == smoke ]]; then args+=(--limit 32); fi

python -B "$MODEL/inference.py" \
  --dataset /evaluation-data \
  --device musa:0 --runtime native --batch-size 32 --phase "$PHASE" \
  --output-root "$RUN" "${args[@]}"
```

### 4. 在容器内运行公共评测

推理成功后，在同一个容器终端中使用上一步的 `RUN` 执行评测。

```bash
python -B /workspace/classification/evaluate.py --run-dir "$RUN"
```

宿主机仓库下的 `classification/zhangqiao/models/amrul-hzz--watermark_detector/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `forward_timing.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/amrul-hzz--watermark_detector/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/scenery_watermarks" 6 smoke
```

容器已在当前 S5000 的物理 GPU 6 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T062911924556358Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

任务为 ViT 图像水印二分类，0=no_watermark，1=watermark。使用上传的原始 pytorch_model.bin 和两份配置离线加载，三个文件 SHA256 均与 MLU590 的同名部署一致。

### 文件格式

- inference.py：统一推理入口，支持 --device、--runtime native、--phase、--batch-size、--output-root。
- inference/predict.py：模型加载、Parquet 流式读取、原始 GT 和文件校验、S5000 前向与标准输出。
- inference/output_format.py：与参考部署相同的标准输出转换器；评分调用未修改的公共 classification/evaluate.py。
- inference/dataset_binding.json、dataset_manifest.json：来自 MLU590 的固定分片、22,762 个样本 ID、原始 GT 及每张内嵌图片 SHA256。
- inference/vendor/：模型私有 pyarrow 19.0.1，复用已有部署的同版依赖，不修改共享环境安装。
- inference/requirements-vendor.txt：私有依赖清单。
- inference/numerical_validation.json：六张真实图片的 FP32 CPU/MUSA 检查，包含有/无水印两类。
- inference/mlu590_predictions.json、mlu590_metrics.json：MLU590 固定参考结果。
- inference/deployment_sources.json、deployment_validation.json：来源、哈希和正式验证记录。
- weights/：原始上传文件与 model_files.sha256。
- result/integration_check/：32 张试运行。
- result/run_001/：全部 22,762 张正式推理与独立评测结果。
- ../../environment/pytorch-musa/ 提供共享镜像。

### 数据与 MLU590 对齐

数据根目录：`/mnt/data/model inference for GPU adaptation/dataset/scenery_watermarks`。
直接读取三个 Parquet 文件的内嵌图片和原始 label，不需要解压。
按分片文件名排序，保持文件内原始行序：7,588、7,587、7,587 行，共 22,762 张；其中 no_watermark 12,779 张，watermark 9,983 张。
每个样本 ID 沿用 MLU590 的 `train/shard_00000/000000` 格式。
每张图片的字节哈希、原始标签、源分片行号及图片路径字段均与 MLU590 保存的清单逐项核对。

这是上传 train 分片的全量固定替代评测，不重新划分训练集与测试集，不称为作者官方测试集。
原模型训练数据未披露，无法排除训练重叠，因此结果不能解释为已验证无重叠的泛化成绩。
数据绑定记录的来源为 qwertyforce/scenery_watermarks，许可为 CC-BY-NC-4.0，使用和交付需遵循来源许可。

### 推理、计时与评测

使用上传的 AutoImageProcessor（use_fast=False）：RGB，224×224 双线性缩放，乘 1/255，mean/std=[0.5,0.5,0.5]，无随机增强。
原始 ViT 权重严格加载，缺失、多余、不匹配参数均中止。FP32、eager attention、eval、inference_mode，关闭 TF32；CPU intra/inter-op 线程均为 1。
部署验证使用物理 GPU4。batch size 固定为 32，按 MLU590 方式保留分片边界，不把不同分片尾批合并。
各分片分别 238 批，总计 714 批；尾批大小分别 4、3、3，全部计入统计。
试运行取首 32 张，与 MLU590 跨分片选取的 10 张试运行不同；正式全量范围与参考一致。

`mean_forward_ms_per_image = 同步模型前向秒数 × 1000 / 实际计时图片数`。
无额外 warmup，第一次前向与所有尾批均计入；排除 Parquet 读取、图片解码、预处理、H2D/D2H、排序和评分。
inference_pipeline_wall_seconds 是推理循环及其末尾文件完整性检查的墙钟耗时，不包含初始模型加载和评分，不能与纯前向耗时混用。

保存原始两类 logits 与 native topk(2) 排序。公共评测输出 Top1、balanced accuracy、macro Precision/Recall/F1 等。
二分类 Top5 不适用，值为 null，状态为 not_applicable_fewer_than_five_classes。
任何图像解码、标签、哈希或运行错误均中止，不静默丢弃样本。输出目录必须不存在，避免覆盖以前的结果。

### 输出

每次推理在 run 目录保存 predictions.json、annotations.json、protocol.json、dataset_manifest.json、forward_timing.json、status.json 和 inference_output.json。
随后公共评测写入 metrics.json 和 evaluation_summary.json。
正式部署日志保存在 inference/full_run.log。

模型来源：https://huggingface.co/amrul-hzz/watermark_detector
数据来源：https://huggingface.co/datasets/qwertyforce/scenery_watermarks
只读参考部署：MLU590 `/root/Image_Classification1/zhangqiao/models/amrul-hzz--watermark_detector`。

### 本次正式结果（result/run_001）

{
  "images": 22762,
  "correct": 18989,
  "metrics": {
    "accuracy": 0.8342412793251911,
    "top1_accuracy": 0.8342412793251911,
    "top5_accuracy": null,
    "balanced_accuracy": 0.8344688788061545,
    "macro_precision_over_evaluated_target_classes": 0.8314628482972136,
    "macro_recall_over_evaluated_target_classes": 0.8344688788061545,
    "macro_f1_over_evaluated_target_classes": 0.832544881262256,
    "weighted_f1": 0.8346152125516347
  },
  "mean_forward_ms_per_image": 2.193915583641738,
  "mlu590_comparison": {
    "images": 22762,
    "top1_different_count": 0,
    "ranking_different_count": 0,
    "top1_different_sample_ids": [],
    "ranking_different_sample_ids": [],
    "max_abs_logit_difference": 3.325939178466797e-05,
    "top1_prediction_sha256": "bf1cb6181155dd0ca2511d96139d524805aa22c728737de6b5f1d8947849b68b",
    "mlu590_top1_prediction_sha256": "bf1cb6181155dd0ca2511d96139d524805aa22c728737de6b5f1d8947849b68b",
    "ranking_sha256": "6b953397ce0b34ab0dcf09593c9decb539d8582297d06bd5c5ed32661acbbab3",
    "mlu590_ranking_sha256": "6b953397ce0b34ab0dcf09593c9decb539d8582297d06bd5c5ed32661acbbab3",
    "mlu590_metrics": {
      "accuracy": 0.8342412793251911,
      "top1_accuracy": 0.8342412793251911,
      "top5_accuracy": null,
      "balanced_accuracy": 0.8344688788061545,
      "macro_precision_over_evaluated_target_classes": 0.8314628482972136,
      "macro_recall_over_evaluated_target_classes": 0.8344688788061545,
      "macro_f1_over_evaluated_target_classes": 0.832544881262256,
      "weighted_f1": 0.8346152125516347
    }
  }
}

全部 GT、样本 ID、内嵌图片哈希和原始权重与 MLU590 对齐；全量 Top1 与两类排序一致。六张真实图片 CPU/MUSA 数值检查通过。
