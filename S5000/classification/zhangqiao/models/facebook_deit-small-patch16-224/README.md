# facebook_deit-small-patch16-224 在 S5000 上的推理与评测

使用本地模型权重在摩尔线程 S5000 上执行图像分类。模型推理位于 `inference/predict.py`，推理输出供公共 `classification/evaluate.py` 独立评分。

## S5000 部署

以下四步使用当前 S5000 上已有的镜像包、代码、权重和 ImageNet-1K 数据集，可在 Bash 中直接按顺序执行。第 1、2 步在宿主机执行。第 2 步进入容器后，第 3、4 步在同一个容器终端执行。

本模型使用与 ResNet-34 相同的 PyTorch/MUSA 镜像 `zhangqiao-classification-s5000-unified:1.0`。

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

先在宿主机用 `mthreads-gmi` 确认 GPU 6 空闲。如果 GPU 6 在用，将 `GPU=6` 改为实际空闲卡号。复制整段命令，保留数据集路径两侧的引号。默认从模型目录下的 `weights/` 读取权重，也可将 `WEIGHTS_DIR` 指向外部权重目录。权重目录需包含 `config.json`、`preprocessor_config.json`、`pytorch_model.bin` 和 `model_files.sha256`。

```bash
REPO="/mnt/data/model inference for GPU adaptation"
DATASET="/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k"
WEIGHTS_DIR="$REPO/classification/zhangqiao/models/facebook_deit-small-patch16-224/weights"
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

if [[ -f "$REPO/classification/evaluate.py" && -d "$DATASET/val" &&
      -f "$DATASET/hf_labels.csv" && -f "$DATASET/imagenet1k_synsets.txt" &&
      -f "$WEIGHTS_DIR/model_files.sha256" && -f "$WEIGHTS_DIR/config.json" &&
      -f "$WEIGHTS_DIR/preprocessor_config.json" && -f "$WEIGHTS_DIR/pytorch_model.bin" ]]; then
  "${DOCKER[@]}" run --rm -it --runtime=mthreads --network none --shm-size=8g \
    --user "$(id -u):$(id -g)" "${device_groups[@]}" \
    -e "MTHREADS_VISIBLE_DEVICES=$GPU" -e MTHREADS_DRIVER_CAPABILITIES=compute,utility \
    -e HOME=/tmp -e HF_HOME=/tmp/huggingface -e USER=s5000 -e LOGNAME=s5000 \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    --mount "type=bind,src=$REPO,dst=/workspace" \
    --mount "type=bind,src=$DATASET,dst=/evaluation-data,readonly" \
    --mount "type=bind,src=$WEIGHTS_DIR,dst=/evaluation-weights,readonly" \
    -w /workspace "$IMAGE" bash
else
  printf '%s\n' '请检查代码仓库、ImageNet-1K 数据集路径和 DeiT-small 权重目录。' >&2
fi
```

进入容器后，镜像内的 Python 环境已可用。该物理卡在容器中映射为 `musa:0`。在容器内验证 GPU：

```bash
python -B -c 'import torch, torch_musa; assert torch.musa.is_available() and torch.musa.device_count() == 1; print(torch.musa.get_device_name(0))'
```

### 3. 在容器内运行推理

先执行 32 张小样本验证。正式验收时将 `PHASE=full` 后重新执行这一段，使用完整的 50,000 张 ImageNet-1K 验证图片。原评测配置为 FP32，batch size 为 32。每次使用新的结果目录。

```bash
MODEL=/workspace/classification/zhangqiao/models/facebook_deit-small-patch16-224
PHASE=smoke
RUN="$MODEL/result/${PHASE}_$(date -u '+%Y%m%dT%H%M%S%NZ')"

args=()
if [[ "$PHASE" == smoke ]]; then args+=(--limit 32); fi

python -B "$MODEL/inference.py" \
  --model-dir /evaluation-weights \
  --dataset /evaluation-data/val \
  --manifest /evaluation-data/hf_labels.csv \
  --synsets /evaluation-data/imagenet1k_synsets.txt \
  --device musa:0 --runtime native --phase "$PHASE" \
  --output-root "$RUN" "${args[@]}"
```

### 4. 在容器内运行公共评测

推理成功后，在同一个容器终端中使用上一步的 `RUN`：

```bash
python -B /workspace/classification/evaluate.py --run-dir "$RUN"
```

宿主机仓库下的 `classification/zhangqiao/models/facebook_deit-small-patch16-224/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 中的 `timing.mean_forward_ms_per_image`，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-deit-small.sh](run-deit-small.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用无需交互输入密码的 `sudo docker`。

```bash
bash classification/zhangqiao/models/facebook_deit-small-patch16-224/run-deit-small.sh "/mnt/data/model inference for GPU adaptation/dataset/imagenet-1k" 6 smoke
```

本目录的容器试跑在物理 GPU 6 上完成了 32 张推理和统一评测。Top-1 为 78.125%，Top-5 为 90.625%，平均前向耗时为 0.6719 ms/图。结果位于 `result/smoke_20261205T062104404737253Z/`。

## 数据、权重和既有验证记录

facebook/deit-small-patch16-224

本模型使用上传的 weights/pytorch_model.bin、config.json 和 preprocessor_config.json。上传配置声明 ViTForImageClassification（model_type=vit），加载器据此使用 ViTForImageClassification。模型类别为 ImageNet-1K 的1,000类，类别名称和顺序已与已有 ImageNet 分类模型逐项核对。

目录结构包含 inference.py、inference/classification.py、weights/、result/。上传文件SHA-256固定在推理脚本及 weights/model_files.sha256 中，上游提交版本尚未固定。推理生成标准分类评分包，公共 classification/evaluate.py 负责评分。

默认数据集为 /mnt/data/model inference for GPU adaptation/dataset/imagenet-1k，读取 val/ 图像、hf_labels.csv 独立GT索引和 imagenet1k_synsets.txt 类别顺序。完整评测为50,000张、1,000类、每类50张。

使用上传预处理配置，由 AutoImageProcessor 加载对应的 ViTImageProcessor。RGB图像缩放至224×224，按处理器默认的bilinear插值执行，像素缩放后使用均值和标准差各[0.5,0.5,0.5]归一化。实际处理器配置保存在 summary.json，输入形状为(batch,3,224,224)，输出为(batch,1000)。

运行固定FP32、eager attention、batch size 32、4个数据worker、预热1批，主进程及各worker使用1个计算线程和1个interop线程，TF32关闭。timing.mean_forward_ms_per_image 与 timing.forward_ms_per_image 同值，按同步后的前向总耗时除以实际图片数计算。预热、图片读取、CPU预处理、输入输出传输、Top-5计算及文件写入排除在计时区间外，最后不足32张的一批按实际图片数计入分母。

推理产物为 samples.csv、predictions.csv、summary.json、run.log、evaluator_source.py、inference_output.json 和 standardized_classification/。统一评分生成 evaluation_summary.json 与 standardized_classification/metrics.json，正式指标以公共评分器输出为准。正式目录为 result/run_001/，小样本目录为 result/integration_check/。

原服务器环境下已完成 64 张小样本推理与统一评分，以及 50,000 张全量评测。下表为原环境的全量结果。3张真实图片CPU/MUSA Top-1一致，最大logits差异约4.36e-5，记录位于 inference/cpu_musa_validation.json。

| 指标 | 结果 |
|---|---|
| Top-1 | 77.1380% |
| Top-5 | 93.0520% |
| mean_forward_ms_per_image | 0.655378 |
