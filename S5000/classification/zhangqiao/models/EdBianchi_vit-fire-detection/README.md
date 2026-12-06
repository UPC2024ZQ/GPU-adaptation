# EdBianchi_vit-fire-detection 在 S5000 上的推理与评测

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
DATASET="/mnt/data/model inference for GPU adaptation/dataset/SmokeFire"
MODEL_PATH="/workspace/classification/zhangqiao/models/EdBianchi_vit-fire-detection"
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
MODEL=/workspace/classification/zhangqiao/models/EdBianchi_vit-fire-detection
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

宿主机仓库下的 `classification/zhangqiao/models/EdBianchi_vit-fire-detection/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/EdBianchi_vit-fire-detection/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/SmokeFire" 6 smoke
```

容器已在当前 S5000 的物理 GPU 6 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T062718872182403Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

Three-class ViT classifier: Fire=0, Normal=1, Smoke=2. Original uploaded BIN, config and processor hashes match MLU590 /root/Image_Classification1/zhangqiao/models/EdBianchi_vit-fire-detection. Strictly loads local pytorch_model.bin; uploaded files are unchanged. Runtime is offline.

### Layout

- inference.py: model entry, Parquet test loading, label/hash validation, ViT forward, native ranking, timing and standard bundle export.
- inference/classification.py: standard publisher for unchanged public classification/evaluate.py.
- inference/dataset_binding.json and dataset_manifest.json: fixed test file hash, labels, original row identities and encoded image SHA256.
- inference/vendor/: model-local pyarrow 19.0.1; shared environment packages are unchanged.
- inference/requirements-vendor.txt: preparation/runtime dependency versions.
- inference/mlu590_reference.json, deployment_sources.json, numerical_validation.json and deployment_validation.json: provenance and actual verification.
- weights/: original uploads and model_files.sha256.
- result/integration_check/: 32-image deterministic smoke subset.
- result/run_001/: full 759-image test inference and unified scoring.
- ../../environment/: zhangqiao environment inventory and model mapping.

### Dataset

Root: /mnt/data/model inference for GPU adaptation/dataset/SmokeFire
Only test-00000-of-00001-42d26e110d541931.parquet is evaluated: 759 records, 253 per class. train (6060) and validation (756) are not used. No new split is introduced. The test file and model weights match the fixed MLU590 binding exactly.
The legacy Parquet does not embed ClassLabel names. Explicit label names are bound from the MLU590 record and dataset author documentation https://huggingface.co/datasets/EdBianchi/SmokeFire ; they match uploaded model id2label. Model training overlap has not been independently established; results apply to the supplied test split.
Parquet images are embedded bytes, decoded directly through Pillow and converted to RGB. The original test row IDs test/000000 etc are preserved. Full source hash, row count, labels, class distribution and each encoded image hash are checked before inference. The source hash is checked again after inference. No image extraction, re-encoding or label inference from predictions is used.

### Preprocessing and metrics

Uploaded AutoImageProcessor, use_fast=False: RGB, bilinear resize 224x224, rescale 1/255, mean/std [0.5,0.5,0.5], no augmentation.
FP32 eager, batch size 32, TF32 off, four loader workers, main/worker torch intra/inter-op CPU threads 1. No extra warmup; first forward and final partial batch are counted as in MLU590. Parquet loading, image decoding, preprocessing, transfers, ranking and scoring are excluded from synchronized forward timing.
timing.mean_forward_ms_per_image = forward seconds * 1000 / actual evaluated images. Small smoke timings include startup overhead and are not representative of the full-run average.
Native torch.topk(3) order and all three raw logits are preserved, matching MLU590. Unified scoring computes accuracy, balanced accuracy, precision, recall and F1. Top-5 is null with status not_applicable_fewer_than_five_classes; no artificial extra classes are added.

### Verified S5000 test result

{
  "images": 759,
  "correct": 755,
  "top1_percent": 99.47299077733861,
  "macro_f1": 0.9947295784183527,
  "top5": "not_applicable",
  "mean_forward_ms_per_image": 5.15515930773948,
  "mlu_comparison": {
    "images": 759,
    "weights_and_test_file_match": true,
    "top1_predictions_identical": true,
    "full_ranking_identical": true,
    "top1_accuracy_equal": true,
    "top1_sha256": "c2a883ec41632da34827b2a51115f8f28a71ad8ddd36836cc7f651b8474c2669",
    "ranking_sha256": "074a8de1aad2e1bdc886838068c23fcf0ae441220ee4f5771f9356e448226123"
  }
}

All test row identities, true labels and embedded-image hashes independently checked. Native statistics and unified scoring agree. CPU/MUSA checks cover all three classes. Exact MLU prediction/ranking comparison is recorded above. Public scorer and reference model unchanged. See inference/deployment_validation.json.
