# dima806_mushrooms_image_detection 在 S5000 上的推理与评测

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
DATASET="/mnt/data/model inference for GPU adaptation/dataset/Mushroom-Species/dataset"
MODEL_PATH="/workspace/classification/zhangqiao/models/dima806_mushrooms_image_detection"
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
MODEL=/workspace/classification/zhangqiao/models/dima806_mushrooms_image_detection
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

宿主机仓库下的 `classification/zhangqiao/models/dima806_mushrooms_image_detection/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/dima806_mushrooms_image_detection/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/Mushroom-Species/dataset" 6 smoke
```

容器已在当前 S5000 的物理 GPU 4 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T063004840313987Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

Uploaded Hugging Face ViTForImageClassification, 100 output classes, safetensors checkpoint. Weights and preprocessing files are kept unchanged. Class folder names are mapped exactly to config.json id2label/label2id. The alphabetical folder index must not be used as the model class ID.

### Layout

- inference.py: inference entry, image loading, synchronized forward timing, and standard scoring bundle export.
- inference/classification.py: existing project bundle publisher.
- inference/dataset_manifest.json: original relative paths, model class IDs and SHA256 of all 77382 source images.
- inference/deployment_sources.json and deployment_validation.json: provenance and deployment checks.
- weights/: uploaded config.json, preprocessor_config.json, model.safetensors, plus model_files.sha256.
- result/integration_check/: 64-image deterministic smoke subset.
- result/run_001/: full supplied dataset inference and unified evaluation.
- ../../environment/: zhangqiao environment inventory and model mapping.

### Dataset and preprocessing

Dataset: /mnt/data/model inference for GPU adaptation/dataset/Mushroom-Species/dataset
77382 images across 100 classes, class support ranges from 245 to 5837. The supplied folder dataset has no declared independent train/test split. Training overlap is unverified. Full-run scores apply to all supplied images and must not be presented as independent held-out test results. No random split is introduced.
Uploaded ViTImageProcessor configuration: RGB, bilinear resize to 224x224, rescale by 1/255, normalize mean [0.5,0.5,0.5] and std [0.5,0.5,0.5]. No random augmentation.
FP32 eager, batch size 32, four loader workers, main/worker intra/inter-op CPU threads 1, TF32 disabled, one warmup batch. timing.mean_forward_ms_per_image = synchronized forward seconds * 1000 / actual evaluated images. Includes final partial batch and excludes warmup, decoding, preprocessing, transfers, ranking and output writes.

### Verified full run

{
  "images": 77382,
  "classes": 100,
  "top1_percent": 93.06686309477656,
  "top5_percent": 99.31637848595281,
  "mean_forward_ms_per_image": 2.065868284748744,
  "balanced_accuracy": 0.8988956717252186,
  "macro_f1": 0.8923938874850416
}

Native and unified metrics agree. All 77382 prediction identities and folder labels checked. CPU/MUSA three-image comparison passed. Public evaluator and reference model entry hashes unchanged. See inference/deployment_validation.json.
