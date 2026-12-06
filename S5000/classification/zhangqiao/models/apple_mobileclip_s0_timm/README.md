# apple_mobileclip_s0_timm 在 S5000 上的推理与评测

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

先在宿主机用 `mthreads-gmi` 确认 GPU 6 空闲。如果 GPU 6 在用，将 `GPU=6` 改为实际空闲卡号。复制整段命令，保留数据集路径两侧的引号。默认使用模型目录下的 `weights/`，也可将 `WEIGHTS_DIR` 指向外部权重目录。权重目录需包含 `model_files.sha256` 及对应模型文件，包括 `config.json`、`mobileclip_s0.pt`、`pytorch_model.bin`。

```bash
REPO="/mnt/data/model inference for GPU adaptation"
DATASET="/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k"
MODEL_PATH="/workspace/classification/zhangqiao/models/apple_mobileclip_s0_timm"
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
      -f "$WEIGHTS_DIR/mobileclip_s0.pt" &&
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
MODEL=/workspace/classification/zhangqiao/models/apple_mobileclip_s0_timm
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

宿主机仓库下的 `classification/zhangqiao/models/apple_mobileclip_s0_timm/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/apple_mobileclip_s0_timm/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k" 6 smoke
```

容器已在当前 S5000 的物理 GPU 4 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T062718872281087Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

Reference implementation: /root/Image_Classification1/zhangqiao/models/apple_mobileclip_s0_timm on MLU590. Uploaded config.json, pytorch_model.bin and mobileclip_s0.pt hashes match the reference. All 22 MobileCLIP Python/config source files match the MLU590 copy. ImageNet class names and 80 prompt templates match exactly.

### Layout

- inference.py: S5000 entry, ImageNet loading, timm image encoding, similarity classification, timing and unified bundle export.
- inference/ml-mobileclip/: official Apple MobileCLIP source, pinned revision in upstream_revision.json.
- inference/vendor/: model-local open_clip_torch 3.2.0, ftfy 6.3.1 and wcwidth 0.2.13. Shared environment packages are unchanged.
- inference/build_text_classifier.py: builds ImageNet text classifier afresh for every run from uploaded mobileclip_s0.pt.
- inference/classification.py: publisher for unchanged public classification/evaluate.py.
- inference/mlu590_reference.json, deployment_sources.json and deployment_validation.json: reference hashes and validation records.
- weights/: original uploaded files and model_files.sha256.
- result/integration_check/: 64-image deterministic smoke subset.
- result/run_001/: complete 50000-image ImageNet-1K inference and evaluation.
- ../../environment/: zhangqiao base environment inventory and model mapping.

### Reference-aligned computation

MobileCLIP timm is a 512-dimensional image encoder. It is converted into a 1000-class zero-shot ImageNet classifier using the paired MobileCLIP-S0 text encoder. Strictly load uploaded timm weights and reparameterize the image model. Build 80 prompt features per class, normalize each feature, mean across prompts, and normalize each class mean. Scores are 100 * normalized image features @ normalized class features.T. Saved Top-5 scores are scaled cosine similarities. Exact tied scores use the lower canonical class ID first.
Each run independently reconstructs and saves imagenet_text_classifier.pt, imagenet_prompts.json and text_classifier_build.json in its output directory. It does not depend on a previous run's classifier. A real image verifies timm vs paired image encoder cosine >0.9999. CPU/MUSA text probes are checked before text bank generation.
Preprocessing follows MLU590 and paired official MobileCLIP: RGB, bilinear Resize(256) on shorter side, CenterCrop(256), ToTensor only. The uploaded timm config's bicubic/crop_pct preprocessing is explicitly overridden to match MLU590; original config remains untouched.
Dataset: /mnt/data/model inference for GPU adaptation/dataset/imagenet-1k. val 50000 images, 1000 classes with 50 images each; independent hf_labels.csv and pinned imagenet1k_synsets.txt map original image identities to canonical class IDs. Paths, coverage, manifest hashes and file sizes are checked; raw image content hashes are not recomputed.

### Timing and environment

FP32 eager, batch size 32, four DataLoader workers, main/worker CPU intra/inter-op threads 1, TF32 off. No extra warmup; first image batch is timed to match the MLU590 reference. mean_forward_ms_per_image = synchronized reparameterized timm image-encoder forward seconds * 1000 / actual image count. It excludes text classifier generation, image/text normalization, similarity projection, image loading, preprocessing, transfers, ranking and writes. The final partial batch is included. The forward metric does not represent full request latency.
Text encoding batches 256 prompts for setup efficiency; this does not change the 32-image batch size. Full text classification is recomputed per run; classifier construction time is reported separately. MLU590 uses serial image preparation and 80 text prompts per call, so full wall time and rounding may differ.

### Dependency reproduction

The shared PyTorch/MUSA image provides the base environment. Local dependency versions are recorded in inference/requirements-vendor.txt; restore with python -m pip install --no-deps --target inference/vendor -r inference/requirements-vendor.txt in a fresh model copy. inference/upstream_revision.json pins the fetched Apple source revision.

### Verified S5000 full result

{
  "images": 50000,
  "top1_percent": 67.774,
  "top5_percent": 91.166,
  "mean_forward_ms_per_image": 1.2646227709576487
}

All 50000 sample identities and labels checked against independent ImageNet manifest; native and unified scores agree. CPU/MUSA image and text probes passed. Two independently generated text classifiers have identical hashes. MLU reference weights, 22 source files, class names, templates, image preprocessing and image-forward timing scope agree. See inference/deployment_validation.json.
