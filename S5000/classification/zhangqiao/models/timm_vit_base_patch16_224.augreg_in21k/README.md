# timm_vit_base_patch16_224.augreg_in21k 在 S5000 上的推理与评测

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

先在宿主机用 `mthreads-gmi` 确认 GPU 6 空闲。如果 GPU 6 在用，将 `GPU=6` 改为实际空闲卡号。复制整段命令，保留数据集路径两侧的引号。默认使用模型目录下的 `weights/`，也可将 `WEIGHTS_DIR` 指向外部权重目录。权重目录需包含 `model_files.sha256` 及对应模型文件，包括 `config.json`、`model.safetensors`。

```bash
REPO="/mnt/data/model inference for GPU adaptation"
DATASET="/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k"
MODEL_PATH="/workspace/classification/zhangqiao/models/timm_vit_base_patch16_224.augreg_in21k"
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
MODEL=/workspace/classification/zhangqiao/models/timm_vit_base_patch16_224.augreg_in21k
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

宿主机仓库下的 `classification/zhangqiao/models/timm_vit_base_patch16_224.augreg_in21k/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/timm_vit_base_patch16_224.augreg_in21k/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k" 6 smoke
```

容器已在当前 S5000 的物理 GPU 7 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T063103177199575Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

Uploaded 21843-class timm ViT-B/16 AugReg ImageNet-21K checkpoint, FP32, batch size 32. config.json and model.safetensors hashes and the full ImageNet-1K-to-native mapping match MLU590 /root/Image_Classification1/zhangqiao/models/timm_vit_base_patch16_224.augreg_in21k.

### Layout

- inference.py: public model entry.
- inference/predict.py: model loading, preprocessing, timed forward, native/restricted ranking and publishing.
- inference/data_support.py: image dataset, label validation and loader helpers copied from existing deployment.
- inference/classification.py: unchanged standard publisher for public classification/evaluate.py.
- inference/mlu590_reference.json and deployment_sources.json: weights and class-mapping provenance.
- inference/numerical_validation.json and deployment_validation.json: actual device validation.
- weights/: original uploaded files and model_files.sha256.
- result/integration_check/: 1000 images, one per ImageNet class; 999 images scored, one excluded.
- result/run_001/: full inference, two scoring bundles, mapping, forward timing and unified evaluation.
- ../../environment/: zhangqiao environment inventory and model mapping.

### Dataset and two scoring spaces

Uses existing /mnt/data/model inference for GPU adaptation/dataset/imagenet-1k, val 50000 images. Independent hf_labels.csv and pinned imagenet1k_synsets.txt establish original identities and canonical class IDs. Paths, manifests, coverage and class counts are verified. Image content SHA256 is not recomputed.
The checkpoint keeps its original 21843-class classifier. timm ImageNetInfo('imagenet-21k-goog') supplies the native synset order. ImageNet-1K synset n04399382 has no matching native class. Full inference processes all 50000 images, but both scoring bundles explicitly exclude that class's 50 images and score 49950 images.

| Bundle | Candidates | Ground truth IDs |
|---|---:|---|
| global-21843 | All original 21843 outputs | Canonical native ImageNet-21K IDs |
| restricted-999 | Only the 999 mappable ImageNet-1K outputs | Original ImageNet-1K IDs retained |

restricted-999 changes the candidate set; it is not the original full 21843-class result and not a complete standard 1000-class ImageNet-1K benchmark. Always report both results and the excluded scope. The same forward is shared by both rankings; the model is not run twice. class_mapping.json records all 21843 synsets, all 1000 dataset synsets, the 999 mappings and each excluded sample.
all_predictions.csv includes all inferred images, including excluded-class images. Each bundle has annotations.json, predictions.json, protocol.json and metrics.json. inference_output.json declares bundles=['global-21843','restricted-999']; the shared evaluator scores both.

### Preprocessing and timing

Matches MLU590: timm resolve_model_data_config/create_transform, RGB, bicubic resize shorter side 248 (floor(224/0.9)), center crop 224, mean/std [0.5,0.5,0.5], no augmentation. Strict safetensors loading keeps all 21843 outputs.
FP32 eager, TF32 off, batch size 32, four CPU loader workers with intra/inter-op threads 1 in main and workers. No extra warmup; first forward included as in MLU590. PyTorch attention implementation flags and library versions are recorded in summary.json.
mean_forward_ms_per_image = synchronized full-model forward seconds * 1000 / all inferred images. Full denominator is 50000, not 49950. Includes final partial batch, all output logits and excluded-class images; excludes loading, preprocessing, input transfer, TopK, restricted column selection and scoring. One timing applies to both bundles.

### Verified full S5000 result

{
  "inferred_images": 50000,
  "scored_images_per_bundle": 49950,
  "metrics": {
    "global-21843": {
      "images": 49950,
      "top1_accuracy_percent": 55.18318318318318,
      "top5_accuracy_percent": 82.18818818818819
    },
    "restricted-999": {
      "images": 49950,
      "top1_accuracy_percent": 81.89589589589589,
      "top5_accuracy_percent": 96.08808808808809
    }
  },
  "mean_forward_ms_per_image": 2.057679986115545
}

All 50000 source identities, excluded scope, both 49950-sample ground-truth mappings and saved native rankings checked. Unified metrics match native statistics. CPU/MUSA three-image check, including the unmapped class, passed. Shared evaluator and helper reference entry unchanged. See inference/deployment_validation.json.
