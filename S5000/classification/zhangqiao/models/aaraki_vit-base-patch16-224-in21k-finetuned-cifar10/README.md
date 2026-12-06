# aaraki_vit-base-patch16-224-in21k-finetuned-cifar10 在 S5000 上的推理与评测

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
DATASET="/mnt/data/model inference for GPU adaptation/dataset/cifar-10-batches-py"
MODEL_PATH="/workspace/classification/zhangqiao/models/aaraki_vit-base-patch16-224-in21k-finetuned-cifar10"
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
MODEL=/workspace/classification/zhangqiao/models/aaraki_vit-base-patch16-224-in21k-finetuned-cifar10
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

宿主机仓库下的 `classification/zhangqiao/models/aaraki_vit-base-patch16-224-in21k-finetuned-cifar10/result/` 会保留结果。准确率见 `evaluation_summary.json`，平均前向耗时见 `summary.json` 的 `mean_forward_ms_per_image` 字段，单位为 ms/图。


## 使用脚本运行

准备好镜像、权重和数据集后，可在仓库根目录运行 [run-s5000.sh](run-s5000.sh)，依次执行推理和统一评测。将数据集路径和 GPU 编号替换为新机器上的实际值。先用 `smoke` 验证，完整评测时使用 `full`。脚本需要当前用户能访问 Docker，或已获授权使用 `sudo docker`。

```bash
bash classification/zhangqiao/models/aaraki_vit-base-patch16-224-in21k-finetuned-cifar10/run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/cifar-10-batches-py" 6 smoke
```

容器已在当前 S5000 的物理 GPU 5 上通过 `smoke` 推理和统一评测。结果见 [本次试跑](result/smoke_20261205T063130408090477Z/evaluation_summary.json)。

## 数据、权重和既有验证记录

aaraki/vit-base-patch16-224-in21k-finetuned-cifar10

本模型使用上传的 pytorch_model.bin、config.json 和 preprocessor_config.json。模型目录名保留 aaraki_vit-base-patch16-224-in21k-finetuned-cifar10，模型标识为 aaraki/vit-base-patch16-224-in21k-finetuned-cifar10。已固定上传权重的 SHA-256 校验值，上游提交版本尚未固定。

目录结构沿用 ResNet-34，包含 weights/、inference.py、inference/classification.py、result/。推理入口负责数据读取、预处理、模型前向、Top-5 导出和计时，再由公共 classification/evaluate.py 计算统一指标。

数据集已解压到 /mnt/data/model inference for GPU adaptation/dataset/cifar-10-batches-py。运行使用 test_batch 中的全部10,000张测试图，每类1,000张。类别名称从 batches.meta 读取，按官方0–9类别ID与模型输出直接对齐，模型配置中的类别顺序与官方类别逐项核对，原始 id2label 同时记录在 summary.json。

原始图像为32×32 RGB，按本地模型预处理配置缩放至224×224，使用均值和标准差各[0.5,0.5,0.5]，保留原预处理器的插值与归一化规则。每个样本以 test_batch/原始五位行号 标识，samples.csv 还保存原始文件名、行号、GT类别及类别名。test_batch 和 batches.meta 的SHA-256固定在推理脚本中，读取前验证文件完整性。


GPU默认物理1号卡，可用 --device 选择其他空闲卡。默认输出 result/run_001，输出目录必须尚未存在，再次运行时将两条命令的结果目录改为同一个新名称。小样本检查使用 --limit 64 --output-dir "$PWD/result/integration_check"。

运行固定FP32、eager attention、batch size 32、4个CPU读取/预处理worker、预热1批，主进程和worker各使用1个计算线程及1个interop线程，关闭TF32。--data-root 可显式指定包含 test_batch 和 batches.meta 的同格式数据集目录。

summary.json 的 timing.mean_forward_ms_per_image 与 timing.forward_ms_per_image 为同值，按同步后的模型前向总耗时除以实际图片数计算。预热、读图/批数据读取、CPU预处理、设备输入输出传输、Top-5计算和文件写入排除在计时区间外，最后不足32张的一批按实际图片数计入分母。

推理成功后生成 samples.csv、predictions.csv、summary.json、run.log、evaluator_source.py、inference_output.json 和 standardized_classification/。统一评测成功后生成 evaluation_summary.json 与 standardized_classification/metrics.json。指标以统一评测输出为准。

正式结果目录为 result/run_001/，64张的小样本结果目录为 result/integration_check/。数据集压缩包通过官方MD5 c58f30108f718f92721af3b95e74349a 校验，保留在 dataset/cifar-10-python.tar.gz。


全量推理与统一评分已完成。

| 指标 | 结果 |
|---|---|
| Top-1 | 97.8800% |
| Top-5 | 100.0000% |
| mean_forward_ms_per_image | 2.072934 |
