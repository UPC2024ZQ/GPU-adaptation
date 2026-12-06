# microsoft/swinv2-large-patch4-window12to16-192to256-22kto1k-ft

[模型主页](https://huggingface.co/microsoft/swinv2-large-patch4-window12to16-192to256-22kto1k-ft) · [镜像与验证记录](../../environment/README.md)

## S5000 部署

使用摩尔线程 S5000、兼容 MUSA SDK 5.2.0 的驱动、Docker 和 MT Container Toolkit。当前项目根目录为 `/mnt/data/model inference for GPU adaptation`。在新机器上使用实际的项目路径、数据集路径和空闲 GPU 编号。项目需包含公共的 `classification/evaluate.py` 和本模型的 `inference/` 以及 `classification/zhangqiao/environment/zehong_s5000/` 中的运行脚本。

本模型使用 `zhangqiao-classification-s5000-unified:1.0` 镜像和本目录 `weights/` 下的离线权重。评测数据目录为 `/mnt/data/model inference for GPU adaptation/dataset/ILSVRC___imagenet-1k`，正式评测包含 50000 张图片。

### 1. 校验并导入镜像

在宿主机执行。已有相同版本的镜像可以直接进入下一步。

```bash
cd "/mnt/data/model inference for GPU adaptation/classification/zhangqiao/environment" && (
  DOCKER=(docker)
  if ! docker info >/dev/null 2>&1; then
    DOCKER=(sudo docker)
  fi
  sha256sum -c s5000-classification-unified-1.0.tar.gz.sha256 &&
    "${DOCKER[@]}" image load -i s5000-classification-unified-1.0.tar.gz
)
```

### 2. 进入代码目录并启动环境

在宿主机用 `mthreads-gmi` 确认物理卡空闲，再执行以下命令。将 `6` 改成实际空闲卡号。

```bash
cd "/mnt/data/model inference for GPU adaptation/classification/zhangqiao/models/microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft" &&
  bash ./run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/ILSVRC___imagenet-1k" 6 shell
```

### 3. 在容器内运行推理

以下命令使用物理卡映射后的 `musa:0`，batch size 为 32。默认试跑 4 张，正式评测时将 `PHASE=smoke` 改为 `PHASE=full`。

```bash
PHASE=smoke
RUN="$MODEL/result/${PHASE}_$(date -u '+%Y%m%dT%H%M%S%NZ')"
args=()
if [[ "$PHASE" == smoke ]]; then args+=(--max-samples 4); fi
python -B "$MUSA_RUNNER" "$MODEL" "$DATASET" "$RUN" --batch-size 32 "${args[@]}"
```

### 4. 在容器内运行公共评测

推理完成后，在同一个容器中执行。

```bash
python -B /workspace/classification/evaluate.py --run-dir "$RUN"
```

公共评分见 `result/<运行编号>/evaluation_summary.json`，平均前向耗时见同级的 `inference_summary.json` 中的 `mean_forward_ms_per_image`，单位为 ms/图。

## 使用脚本运行

镜像导入后，在宿主机执行以下命令即可依次完成推理和统一评测。全量运行时将最后的 `smoke` 改为 `full`。

```bash
cd "/mnt/data/model inference for GPU adaptation/classification/zhangqiao/models/microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft" &&
  bash ./run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset/ILSVRC___imagenet-1k" 6 smoke
```

## 容器验证

已在当前 S5000 的物理 GPU 7 上完成 4 张样本推理和统一评测。[查看本次试跑结果](result/smoke_20261206T022231364571434Z/evaluation_summary.json)。

## 历史全量结果

[查看迁移前的 S5000 评测结果](result/s5000_20261205_021239/full/evaluation_summary.json)。
