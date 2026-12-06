# varun1505/face-characteristics

[模型主页](https://huggingface.co/varun1505/face-characteristics) · [镜像与验证记录](../../environment/README.md)

## S5000 部署

使用摩尔线程 S5000、兼容 MUSA SDK 5.2.0 的驱动、Docker 和 MT Container Toolkit。当前项目根目录为 `/mnt/data/model inference for GPU adaptation`。在新机器上使用实际的项目路径、数据集路径和空闲 GPU 编号。项目需包含公共的 `classification/evaluate.py` 和本模型的 `inference/`。

本模型使用 `zhangqiao-classification-s5000-unified:1.0` 镜像，离线权重位于 `weights/best_model.pth`。评测数据位于项目数据目录下的 `facial_skin_conditions_v2/`，指令接收该目录的上一级作为数据根目录。历史全量协议包含 30 个样本。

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
cd "/mnt/data/model inference for GPU adaptation/classification/zhangqiao/models/varun1505__face-characteristics" &&
  bash ./run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset" 6 shell
```

### 3. 在容器内运行推理

以下命令使用物理卡映射后的 `musa:0`，batch size 为 32。默认试跑 4 张，正式评测时将 `PHASE=smoke` 改为 `PHASE=full`。

```bash
PHASE=smoke
RUN="$MODEL/result/${PHASE}_$(date -u '+%Y%m%dT%H%M%S%NZ')"
args=()
if [[ "$PHASE" == smoke ]]; then args+=(--max-images 4); fi
python -B "$MODEL/inference.py" --device musa:0 --batch-size 32 --output-root "$RUN" "${args[@]}"
```

### 4. 在容器内运行公共评测

推理完成后，在同一个容器中执行。

```bash
python -B /workspace/classification/evaluate.py --run-dir "$RUN"
```

公共评分见 `result/<运行编号>/evaluation_summary.json`，平均前向耗时见该运行目录下的 `runs/<推理编号>/inference_time.json`，单位为 ms/图。

## 使用脚本运行

镜像导入后，在宿主机执行以下命令即可依次完成推理和统一评测。全量运行时将最后的 `smoke` 改为 `full`。

```bash
cd "/mnt/data/model inference for GPU adaptation/classification/zhangqiao/models/varun1505__face-characteristics" &&
  bash ./run-s5000.sh "/mnt/data/model inference for GPU adaptation/dataset" 6 smoke
```

## 容器验证

已在当前 S5000 的物理 GPU 7 上完成 4 张样本推理及统一评测。[查看这次试跑结果](result/smoke_20261206T015323686400836Z/evaluation_summary.json)。

## 历史全量结果

[查看迁移前的 S5000 评测结果](result/s5000/run_20261204_155006_286574/evaluation_summary.json)。

## 数据与配置

| 项目 | 设置 |
|---|---|
| 数据集 | [UniqueData/dermatology-dataset-acne-redness-and-bags-under-the-eyes](https://huggingface.co/datasets/UniqueData/dermatology-dataset-acne-redness-and-bags-under-the-eyes) |
| 目录 | `dataset/facial_skin_conditions_v2/` |
| 划分 | train |
| 样本范围 | 30 |
| 年份 | 2023（HF 分发仓库创建年份） |
| 默认批次 | 64 |

公开皮肤面部图像具有痤疮/泛红/眼袋等类型信息，用于面部特征代理分类；30条只支持小样本功能验证。

采用同任务公开替代数据；分数不能标作该模型官方测试结果复现。

acne→acne，redness→skin redness，bags→puffy eyes；使用原发布类型字段。
