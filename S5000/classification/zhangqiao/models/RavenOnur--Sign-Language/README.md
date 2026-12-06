# RavenOnur--Sign-Language 在 S5000 上的推理与评测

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
DATASET="/mnt/data/model inference for GPU adaptation/dataset/Sign_Language_MNIST"
MODEL_PATH="/workspace/classification/zhangqiao/models/RavenOnur--Sign-Language"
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
MODEL=/workspace/classification/zhangqiao/models/RavenOnur--Sign-Language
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

宿主机仓库下的 `classification/zhangqiao/models/RavenOnur--Sign-Language/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/RavenOnur--Sign-Language/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/Sign_Language_MNIST" 6 smoke
```

容器已在当前 S5000 的物理 GPU 4 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T062856577640064Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

24-class ViT static sign-letter classifier. Folder name RavenOnur--Sign-Language preserved. Original uploaded BIN/config/processor hashes match MLU590 /root/Image_Classification1/zhangqiao/models/RavenOnur_Sign-Language. The original pytorch_model.bin is loaded strictly; no weight conversion is needed on S5000.

### Layout

- inference.py: model entry, test CSV validation, grayscale reconstruction, ViT forward, native Top-5 and standard bundle export.
- inference/classification.py: existing publisher for public classification/evaluate.py.
- inference/dataset_binding.json and dataset_manifest.json: test CSV hash, source/model letter mapping, source row identities and grayscale pixel SHA256.
- inference/mlu590_reference.json and deployment_sources.json: original weight and data provenance.
- inference/numerical_validation.json and deployment_validation.json: actual device and output checks.
- inference/dataset/: original MLU590 reference CSV copied before the user uploaded the ZIP; retained for provenance, not used by current default inference.
- weights/: original uploads and model_files.sha256.
- result/integration_check/: 64-image seeded smoke subset.
- result/run_001/: full 7172-image test inference and unified evaluation.
- ../../environment/: zhangqiao environment inventory and model mapping.

### Dataset and ground truth

Default dataset root: /mnt/data/model inference for GPU adaptation/dataset/Sign_Language_MNIST
The user-uploaded Sign_Language_MNIST.zip was extracted and CRC/file-size checked; original ZIP retained. sign_mnist_test.csv matches MLU590 SHA256 0e9d67bae23e67f40728e0b63bf15ad4bd5175947b8a9fac5dd9f17ce133c47b. The nested duplicate sign_mnist_test/sign_mnist_test.csv is identical and is not counted twice. Training CSVs and explanatory images are not evaluated.
7172 test rows, columns label,pixel1,...,pixel784. Original dataset labels are alphabet indices 0..24 excluding 9 (J). Model output IDs are contiguous 0..23 for ABCDEFGHIKLMNOPQRSTUVWXY. Mapping is source alphabet index -> letter -> model ID; e.g. dataset10=K -> model9, dataset24=Y -> model23. Z has no class. Every label/pixel/row count and per-class support is checked against the MLU590 binding. Predictions preserve IDs test:00000000 etc.
Source CSV is verified before and after inference. Each grayscale image is reconstructed from row-major 28x28 uint8 pixels and replicated to RGB without re-encoding. Manifest stores the pixel hash and original row index.
This is evaluation on the alternate Sign Language MNIST test split used by MLU590. The model author's original training/evaluation data is undisclosed; overlap is unverified. It must not be treated as reproducing the author's reported 100% accuracy.

### Preprocessing and timing

Uploaded ViTImageProcessor with use_fast=False: grayscale replicated to RGB, bilinear resize to 224x224, rescale 1/255, mean/std [0.5,0.5,0.5]. No augmentation. Strict original BIN loading keeps all 24 logits.
FP32 eager, batch size 32, TF32 off, main/worker torch CPU intra/inter-op threads 1, four loader workers. Matches MLU590 forward-timing scope: no extra warmup, first forward and final partial batch included. MLU uses serial image preparation; preparation is excluded from both forward timings.
mean_forward_ms_per_image is synchronized model forward seconds * 1000 / actual image count; excludes CSV parsing, image construction, preprocessing, transfers, TopK and scoring. Smoke timings include startup overhead and should not be substituted for full-run timing.
Top-1/Top-5 preserve native torch.topk order and raw logit scores over all 24 outputs. Unified classification/evaluate.py computes metrics from original sample IDs and explicitly mapped true labels.

### Verified full test result

{
  "images": 7172,
  "top1_percent": 11.01505856107083,
  "top5_percent": 28.65309537088678,
  "mean_forward_ms_per_image": 2.3968769523080873,
  "mlu_output_comparison": {
    "rows": 7172,
    "top1_predictions_identical": true,
    "top5_order_identical": false,
    "top1_sha256": "6bd8173c519b0c28eaa89ba8cab614e6b0c3ddc576b0f2258bcac001493fdb88",
    "top5_sha256": "5a5ee8260f3eb728a185192898ef68771a7c0d5d2c2ba770ceda3c4f327ed747",
    "top1_accuracy_equal": true,
    "top5_accuracy_equal": true
  }
}

All 7172 source identities, labels, letter mappings and pixel hashes verified independently. Unified scores agree with native statistics. First 32 CPU/MUSA logits and Top1/Top5 rankings pass. MLU aggregate results and exact ranking comparison are recorded above. Low accuracy was already observed on the reference backend; its root cause is unconfirmed. See inference/deployment_validation.json.

### Detailed cross-device ranking check

{
  "rows": 7172,
  "top1_predictions_identical": true,
  "top5_order_identical": false,
  "top1_sha256": "6bd8173c519b0c28eaa89ba8cab614e6b0c3ddc576b0f2258bcac001493fdb88",
  "top5_sha256": "5a5ee8260f3eb728a185192898ef68771a7c0d5d2c2ba770ceda3c4f327ed747",
  "top1_accuracy_equal": true,
  "top5_accuracy_equal": true,
  "top5_order_different_samples": 1,
  "top5_set_different_samples": 0,
  "top5_gt_membership_different_samples": 0,
  "mismatched_rows_overlap_max_logit_difference": 2.086162567138672e-06,
  "details_file": "inference/mlu590_top5_differences.json"
}

All 7172 Top-1 predictions match MLU590. Exact Top-5 differences are preserved in inference/mlu590_top5_differences.json; equality of aggregate metrics does not imply identical ordering.
