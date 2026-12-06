# Devarshi--Brain_Tumor_Classification 在 S5000 上的推理与评测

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
DATASET="/mnt/data/model inference for GPU adaptation/dataset/Brain-Tumor-Classification/Testing"
MODEL_PATH="/workspace/classification/zhangqiao/models/Devarshi--Brain_Tumor_Classification"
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
MODEL=/workspace/classification/zhangqiao/models/Devarshi--Brain_Tumor_Classification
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

宿主机仓库下的 `classification/zhangqiao/models/Devarshi--Brain_Tumor_Classification/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/Devarshi--Brain_Tumor_Classification/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/Brain-Tumor-Classification/Testing" 6 smoke
```

容器已在当前 S5000 的物理 GPU 6 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T062825553041974Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

Swin-Tiny brain MRI 4-class classifier. Model folder Devarshi--Brain_Tumor_Classification preserved. Original uploaded pytorch_model.bin, config.json and preprocessor_config.json match MLU590 /root/Image_Classification1/zhangqiao/models/Devarshi_Brain_Tumor_Classification. S5000 loads the original BIN strictly; no conversion is needed.

### Layout

- inference.py: model entry, dataset/hash validation, Swin forward, native Top-1, synchronized timing and standard bundle export.
- inference/classification.py: standard publisher for unchanged public classification/evaluate.py.
- inference/dataset_manifest.json: 394 original Testing sample identities, explicit labels and image SHA256.
- inference/mlu590_reference.json and deployment_sources.json: cross-device input/weight provenance.
- inference/numerical_validation.json and deployment_validation.json: actual device checks.
- weights/: original uploads and model_files.sha256.
- result/integration_check/: 64-image deterministic smoke subset.
- result/run_001/: all 394 Testing images, native predictions and unified scoring.
- ../../environment/: zhangqiao environment inventory and model mapping.

### Dataset

Dataset archive: /mnt/data/model inference for GPU adaptation/dataset/Brain-Tumor-Classification.zip
Extracted root: /mnt/data/model inference for GPU adaptation/dataset/Brain-Tumor-Classification
ZIP CRC and all extracted file sizes/counts verified; original ZIP retained. Only Testing is used; Training is not scored.

| Model ID | Folder label | Testing images |
|---|---|---:|
| 0 | glioma_tumor | 100 |
| 1 | meningioma_tumor | 115 |
| 2 | no_tumor | 105 |
| 3 | pituitary_tumor | 74 |

All 394 image paths, labels, byte sizes and SHA256 match MLU590's Testing input manifest. IDs remain class_name/filename. Label IDs come explicitly from config.json. File coverage, hashes and label support are checked before inference. No random split is introduced. The author's original training/evaluation partition and overlap with this Testing split are unverified; scores do not establish reproduction of the model-card result.

### Preprocessing and metrics

Explicit ViTImageProcessor follows uploaded legacy ViTFeatureExtractor configuration, as on MLU590. Do not replace it with a default Swin processor: RGB, square 224x224 bicubic resize, rescale 1/255, mean [0.485,0.456,0.406], std [0.229,0.224,0.225], use_fast=False, no augmentation.
Strict SwinForImageClassification loading, FP32 eager, batch size 32, TF32 off, four DataLoader workers, main/worker torch intra/inter-op CPU threads 1. MLU590 uses serial image preparation; it is excluded from forward timing on both platforms.
mean_forward_ms_per_image = synchronized model forward seconds * 1000 / actual Testing count. Includes first forward and final partial batch, no extra warmup. Excludes decoding, preprocessing, H2D/D2H transfers, ranking and scoring. Small-run averages are affected by first-forward overhead.
Native torch.topk(1) ranking and raw logits match MLU590 export. Unified evaluator reports Top-1, balanced accuracy and precision/recall/F1. Top-5 is null with status not_applicable_fewer_than_five_classes. No synthetic categories or rankings are added.

### Verified S5000 Testing result

{
  "images": 394,
  "top1_percent": 72.33502538071066,
  "balanced_accuracy": 0.7283228414750154,
  "macro_f1": 0.7004954855400114,
  "top5": "not_applicable",
  "mean_forward_ms_per_image": 8.526446687785654,
  "mlu_comparison": {
    "images": 394,
    "input_images_labels_and_weight_hashes_match": true,
    "top1_predictions_identical": true,
    "top1_accuracy_equal": true,
    "top1_sha256": "0c1d056a05ee5e86958c9ba459225339e6b4c95dd3349e83dd390c41088fa503",
    "mlu_mean_forward_ms_per_image": 0.7149574398843165
  }
}

Every test identity, folder label, image hash and native prediction checked. Native and unified metrics agree. CPU/MUSA probes cover all 4 classes. Shared evaluator and reference model unchanged. See inference/deployment_validation.json.
