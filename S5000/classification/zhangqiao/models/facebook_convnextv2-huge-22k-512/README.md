# facebook_convnextv2-huge-22k-512 在 S5000 上的推理与评测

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

先在宿主机用 `mthreads-gmi` 确认 GPU 6 空闲。如果 GPU 6 在用，将 `GPU=6` 改为实际空闲卡号。复制整段命令，保留数据集路径两侧的引号。默认使用模型目录下的 `weights/`，也可将 `WEIGHTS_DIR` 指向外部权重目录。权重目录需包含 `model_files.sha256` 及对应模型文件，包括 `config.json`、`preprocessor_config.json`、`model.safetensors`。

```bash
REPO="/mnt/data/model inference for GPU adaptation"
DATASET="/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k"
MODEL_PATH="/workspace/classification/zhangqiao/models/facebook_convnextv2-huge-22k-512"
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
      -d "$DATASET/val" &&
      -f "$DATASET/hf_labels.csv" &&
      -f "$DATASET/imagenet1k_synsets.txt" &&
      -f "$WEIGHTS_DIR/config.json" &&
      -f "$WEIGHTS_DIR/preprocessor_config.json" &&
      -f "$WEIGHTS_DIR/model.safetensors" ]]; then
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
MODEL=/workspace/classification/zhangqiao/models/facebook_convnextv2-huge-22k-512
PHASE=smoke
RUN="$MODEL/result/${PHASE}_$(date -u '+%Y%m%dT%H%M%S%NZ')"

args=()
if [[ "$PHASE" == smoke ]]; then args+=(--limit 32); fi

python -B "$MODEL/inference.py" \
  --dataset /evaluation-data/val \
  --manifest /evaluation-data/hf_labels.csv \
  --synsets /evaluation-data/imagenet1k_synsets.txt \
  --device musa:0 --runtime native --batch-size 32 --phase "$PHASE" \
  --output-root "$RUN" "${args[@]}"
```

### 4. 在容器内运行公共评测

推理成功后，在同一个容器终端中使用上一步的 `RUN` 执行评测。

```bash
python -B /workspace/classification/evaluate.py --run-dir "$RUN"
```

宿主机仓库下的 `classification/zhangqiao/models/facebook_convnextv2-huge-22k-512/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/facebook_convnextv2-huge-22k-512/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k" 6 smoke
```

容器已在当前 S5000 的物理 GPU 5 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T062718872779018Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

本模型使用 weights/ 中已上传的本地权重，在摩尔线程 MTT S5000 上通过 PyTorch/torch_musa 执行 FP32 eager 推理。实现沿用 microsoft_resnet-34 的接口，调整 ConvNeXt V2 Huge 架构、512×512 输入尺寸与权重校验信息。

### 目录

- weights/ 保存模型权重、配置和 model_files.sha256。
- inference/predict.py 负责加载模型、推理、前向计时和导出标准评分包。
- inference/classification.py 提供标准评分包写入和校验。
- result/<run-id>/ 保存逐图预测、推理摘要、协议和公共评分结果。

### 数据集

默认使用 /mnt/data/model inference for GPU adaptation/dataset/imagenet-1k。

- 图片位于 val/。
- 标签索引位于 hf_labels.csv。
- 类别顺序位于 imagenet1k_synsets.txt。
- 全量验证要求 50,000 张图片、1,000 类、每类 50 张，类别映射与样本路径均在运行前校验。

### 统一评分

推理成功后生成 inference_output.json 和 standardized_classification/ 中的 annotations.json、predictions.json、protocol.json。公共 classification/evaluate.py 根据 --run-dir 读取这些文件，验证样本覆盖及哈希，生成 evaluation_summary.json 与 standardized_classification/metrics.json。评分指标以公共评测输出为准。

summary.json 的 timing.mean_forward_ms_per_image 按同步后的各批前向总秒数乘 1000，再除以实际图片数计算，预热除外。forward_ms_per_image 保留参考接口的同值字段。计时区间包含模型调用及完成同步，输入传输、读图、预处理、输出传输、Top-5 排序和保存位于计时区间外，最后不足一批的图片计入分母。

### 权重来源

使用用户上传的 config.json、preprocessor_config.json、model.safetensors，未确认上游提交版本。model_files.sha256 和推理脚本固定本地文件哈希，summary.json 中 verified_model_revision 为 null。可在 weights/ 目录执行 sha256sum -c model_files.sha256 复核。

### 验证记录

32 张随机子集已通过 GPU 1 上的 FP32、batch size 32 推理和公共 evaluate.py 评分，结果位于 result/smoke_s5000_20261116/。

全量运行位于 result/full_s5000_20261116/，以 summary.json 的状态与 evaluation_summary.json 的评分完成状态确认结果。

全量推理与公共评分已完成，50,000 张样本全部覆盖。

| 平台 | Batch size | 输入尺寸 | Top-1 | Top-5 | mean_forward_ms_per_image |
|---|---|---|---|---|---|
| S5000 GPU 1 | 32 | 512×512 | 88.8600% | 98.7440% | 74.806976 |
