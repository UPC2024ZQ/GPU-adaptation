# rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224 在 S5000 上的推理与评测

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

先在宿主机用 `mthreads-gmi` 确认 GPU 6 空闲。如果 GPU 6 在用，将 `GPU=6` 改为实际空闲卡号。复制整段命令，保留数据集路径两侧的引号。默认使用模型目录下的 `weights/`，也可将 `WEIGHTS_DIR` 指向外部权重目录。权重目录需包含 `model_files.sha256` 及对应模型文件，包括 `config.json`、`model.safetensors`、`preprocessor_config.json`。

```bash
REPO="/mnt/data/model inference for GPU adaptation"
DATASET="/mnt/data/model inference for GPU adaptation/dataset/Human_Action_Recognition"
MODEL_PATH="/workspace/classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224"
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
      -f "$WEIGHTS_DIR/model.safetensors" &&
      -f "$WEIGHTS_DIR/preprocessor_config.json" ]]; then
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
MODEL=/workspace/classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224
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

宿主机仓库下的 `classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/Human_Action_Recognition" 6 smoke
```

容器已在当前 S5000 的物理 GPU 5 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T062914871666066Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

15-class local ViTForImageClassification. Strictly loads uploaded safetensors. Weights, processor config and model config match MLU590 /root/Image_Classification1/zhangqiao/models/rvv-karma_Human-Action-Recognition-VIT-Base-patch16-224. The S5000 folder name with rvv-karma-- is preserved.

### Layout

- inference.py: model entry, fixed-split validation, data loading, ViT forward, native Top-5 and unified export.
- inference/classification.py: publisher for unchanged public classification/evaluate.py.
- inference/frozen_reference/: byte-identical MLU590 dataset_manifest.json, fingerprints.json, train.json and eval.json.
- inference/dataset_manifest.json: model-local binding to the exact ordered 2520-image MLU590 eval membership.
- inference/prepared/images/: 2520 eval images exported as original encoded bytes, without re-encoding. Training images are not exported or used for inference.
- inference/prepare_dataset.py: reproducible extraction using the existing frozen membership; it never generates a new split.
- inference/vendor/: model-local pyarrow 19.0.1, used only for source preparation.
- inference/mlu590_reference.json, dataset_preparation.json, deployment_sources.json and deployment_validation.json: provenance and actual verification.
- weights/: original uploads and model_files.sha256.
- result/integration_check/: 64-image deterministic subset of frozen eval.
- result/run_001/: all 2520 frozen eval samples and unified evaluation.
- ../../environment/: zhangqiao environment inventory and model mapping.

### Frozen data scope

Source: /mnt/data/model inference for GPU adaptation/dataset/Human_Action_Recognition/data/train-00000-of-00001.parquet
The uploaded source contains 12600 genuinely labeled train rows. Its SHA256 and external dataset_infos.json hash match MLU590. Every source row's class ID, encoded image size and image SHA256 were verified against the MLU frozen manifest.
MLU590 previously used sklearn train_test_split(seed=42,stratify=labels,test_size=0.2) to freeze 10080 reference train IDs and 2520 eval IDs (168 per class). This deployment copies those exact membership files without splitting again, verifies disjointness/complete coverage, and uses eval order exactly as recorded.
This is a fixed cross-hardware comparison subset. It is not the author's original validation membership. The author's training overlap is unverified; these scores are not an independent generalization estimate or a claimed reproduction of the model-card 87.86%. The public test subset with placeholder labels is not used.
Class IDs and model display names match the explicit frozen mapping, including listening_to_music -> Listening Music and using_laptop -> Using Laptop. Original train:00000000-style sample IDs are preserved.
The shared dataset is unchanged. Extracted eval images and all adaptation records are stored within this model's inference/. Every run verifies source hashes, frozen membership hashes, label mapping, image hashes and class support before inference. Per-image hashes are rechecked during decoding. Any mismatch stops the run without silently skipping images.

### Preprocessing, timing and scoring

Uploaded ViTImageProcessor, use_fast=False, RGB, bilinear resize 224x224, rescale 1/255, normalize mean/std 0.5. No random crop/flip or augmentation.
FP32 eager, batch size 32, TF32 off, four loader workers, main/worker torch intra/inter-op CPU threads 1. The MLU590 reference uses serial image preparation; preparation is excluded from forward timing on both devices.
No extra warmup. mean_forward_ms_per_image = synchronized model forward seconds * 1000 / actual image count, including the first forward and final partial batch. Excludes image reading, preprocessing, H2D/D2H transfers, ranking and scoring. Small smoke timings include startup overhead and should not be substituted for full-run timing.
Top-1/Top-5 use all 15 native output logits and native torch.topk ranking, with raw logit scores, matching MLU590. Standardized annotations and predictions retain the original IDs and fixed labels. Public classification/evaluate.py computes the metrics.

### Verified fixed-subset S5000 result

{
  "images": 2520,
  "top1_percent": 92.57936507936508,
  "top5_percent": 99.72222222222223,
  "mean_forward_ms_per_image": 3.0168908411666515,
  "mlu_output_comparison": {
    "rows": 2520,
    "top1_predictions_identical": true,
    "top5_order_identical": true,
    "top1_sha256": "d9868555ffb5b7d531b9bbef7b354e986d74d84f4d8c5422c01031e76769cbc1",
    "top5_sha256": "ff6ef71b74b530e5f3e2e37022fd9c633e4aaea14c4736f2db712b1e2d6d76ce",
    "top1_accuracy_equal": true,
    "top5_accuracy_equal": true
  }
}

Every original row identity, label, frozen membership and eval image hash verified. Native and unified metrics agree. CPU/MUSA probes passed. MLU590 and S5000 aggregate Top-1/Top-5 metrics agree; exact ranking comparison is recorded above. See inference/deployment_validation.json.
