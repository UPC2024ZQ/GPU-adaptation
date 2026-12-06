# microsoft_swinv2-tiny-patch4-window8-256 在 S5000 上的推理与评测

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
DATASET="/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k"
MODEL_PATH="/workspace/classification/zhangqiao/models/microsoft_swinv2-tiny-patch4-window8-256"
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
MODEL=/workspace/classification/zhangqiao/models/microsoft_swinv2-tiny-patch4-window8-256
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

宿主机仓库下的 `classification/zhangqiao/models/microsoft_swinv2-tiny-patch4-window8-256/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/microsoft_swinv2-tiny-patch4-window8-256/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k" 6 smoke
```

容器已在当前 S5000 的物理 GPU 6 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T062953406873680Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

microsoft/swinv2-tiny-patch4-window8-256

本模型使用上传的 weights/pytorch_model.bin、config.json 和 preprocessor_config.json，在 S5000 上通过 PyTorch/torch_musa 执行 ImageNet-1K 分类推理。上传文件的 SHA-256 已固定在推理脚本和 weights/model_files.sha256 中，上游提交版本尚未固定。

目录沿用已有分类模型的结构，包含 inference.py、inference/classification.py、weights/、result/。推理生成标准分类评分包，公共 classification/evaluate.py 负责计算统一指标。

默认数据集为 /mnt/data/model inference for GPU adaptation/dataset/imagenet-1k，读取 val/ 中的图像、hf_labels.csv 中的独立GT索引以及 imagenet1k_synsets.txt 中的标准类别顺序。完整验证为50,000张、1,000类、每类50张。模型配置的1,000个类别名称及顺序已与已有 ImageNet 分类参考逐项核对。

按本模型的预处理配置将RGB图像缩放至256×256，使用bicubic插值、均值[0.485,0.456,0.406]和标准差[0.229,0.224,0.225]。完整处理器配置保存在 summary.json，实际输入形状为(batch,3,256,256)，输出为(batch,1000)。


默认使用GPU 1，可通过 --device 选择其他空闲卡。输出目录必须尚未存在，再次运行时将两条命令中的 run_001 改为同一个新名称。小样本验证使用 --limit 64 --output-dir "$PWD/result/integration_check"。

运行采用FP32、eager、batch size 32、4个数据worker、预热1批，主进程及每个worker均为1个计算线程和1个interop线程，TF32关闭。summary.json 的 timing.mean_forward_ms_per_image 与 timing.forward_ms_per_image 为同值，按每批同步后的前向耗时总和除以实际图片数计算。排除预热、图像读取、CPU预处理、输入输出传输、Top-5计算和结果写入，最后不足32张的一批按实际数量计入分母。

推理成功后生成 samples.csv、predictions.csv、summary.json、run.log、evaluator_source.py、inference_output.json 和 standardized_classification/。统一评测生成 evaluation_summary.json 和 standardized_classification/metrics.json，正式指标以统一评测结果为准。

64张小样本推理和统一评分已通过，位于 result/integration_check/。3张真实图片的CPU/MUSA Top-1一致，最大logits差异约1.53e-5，核对记录位于 inference/cpu_musa_validation.json。完整结果位于 result/run_001/。

全量推理与统一评分已完成。

| 指标 | 结果 |
|---|---|
| Top-1 | 81.3580% |
| Top-5 | 95.7140% |
| mean_forward_ms_per_image | 1.485146 |
