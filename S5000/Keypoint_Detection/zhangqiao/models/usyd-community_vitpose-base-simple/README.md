# ViTPose Base Simple · S5000 推理与评测

## S5000 容器部署

按[任务总 README](../../../README.md)导入共享镜像。权重位于本模型的 `weights/`。本模型用于人体姿态估计，使用 `dataset/coco2017`，原全量范围为 **5,000 图 / 6,352 人 · 17 点**。

在项目根目录运行。用 `mthreads-gmi` 确认示例 GPU 空闲，或改用其他空闲卡。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Keypoint_Detection/zhangqiao/models/usyd-community_vitpose-base-simple"
DATASET="$PROJECT/dataset/coco2017"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET" "$GPU" smoke
```

小样本通过后，使用同一组变量运行全量推理与公共评测。

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET" "$GPU" full
```

每次运行创建新的 `result/` 子目录。OKS AP 见 `metrics.json`，前向耗时见 `forward_timing.json`，单位为 ms/人。 [历史全量指标](result/run_001/metrics.json)。

### 分步推理与评测

在宿主机把启动脚本最后一个参数改成 `shell`，进入容器后运行：

```bash
RUN="$MODEL/result/manual_$(date -u '+%Y%m%dT%H%M%S%NZ')"
python -B "$MODEL/inference.py" --dataset "$KEYPOINT_DATASET" --device musa:0 \
  --runtime native --phase full --output-root "$RUN"
python -B /workspace/Keypoint_Detection/evaluate.py --run-dir "$RUN" \
  --task pose --dataset "$KEYPOINT_DATASET"
```

<details>
<summary>原运行说明、模型协议与历史记录</summary>

在摩尔线程 S5000 上用 ViTPose 从 RGB 图片和人体边界框预测 COCO 17 点。模型加载和前向由 `inference/predict.py` 负责，设备选择与同步在 `inference/device_runtime.py`。批量推理和本地服务共用模型预测代码，独立评测读取保存的结果。

## 1. 激活共享环境

在 S5000 的 Bash 终端执行。S5000 使用 Python 3.10 和 MUSA 版 PyTorch（`torch_musa`），A100 参考使用 NVIDIA CUDA 容器。当前服务器直接复用已就绪的 `.venv-musa`。

```bash
PROJECT="/mnt/data/model inference for GPU adaptation"
TASK="$PROJECT/Keypoint_Detection"
MODEL="$TASK/zhangqiao/models/usyd-community_vitpose-base-simple"
ENV_DIR="$TASK/zhangqiao/environment"
BASE=/home/ecs-user/workspace/shared/miniconda3/envs/wangxu_musa
DATASET="$PROJECT/dataset/coco2017"

cd "$MODEL"
source "$ENV_DIR/.venv-musa/bin/activate"
export LD_LIBRARY_PATH="$BASE/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUSA_VISIBLE_DEVICES=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

python -B -c 'import torch, torch_musa; print(torch.__version__, torch.musa.get_device_name(0))'
```

示例选择物理 GPU 4，进程内对应 `musa:0`。运行前可将 `MUSA_VISIBLE_DEVICES` 改为其他空闲卡。若共享环境备份已由管理员提供，只在首次使用且环境尚未还原时解压到其原定路径，再执行激活。当前目录已有可用环境，无需解压。需要从依赖清单重建时，参见 [共享环境说明](../../environment/README.md)。

## 2. 运行全量推理

沿用上一节变量，在同一终端执行。选择尚未使用的结果目录编号。

```bash
RUN="$MODEL/result/run_003"
python -B inference.py \
  --dataset "$DATASET" --device musa:0 --runtime native \
  --batch-size 32 --phase full --output-root "$RUN"
```

`predictions.json` 保存关键点和置信度，`forward_timing.json` 保存同步前向耗时（ms/人）。FP32、batch size 32，计入首次前向，计时排除图片解码、预处理和评分。

## 3. 运行评测

```bash
python -B "$TASK/evaluate.py" \
  --dataset "$DATASET" --run-dir "$RUN" --task pose
```

COCO val2017 含 5,000 张图片，使用官方 `person_keypoints_val2017.json` 的 GT 人框，共 6,352 个符合条件的实例。按 COCO 17 点 OKS 协议用 `pycocotools.COCOeval` 算 AP，单尺度、无翻转、无姿态 NMS。指标写入 `metrics.json`，汇总写入 `evaluation_summary.json`。已有结果可设置 `RUN` 后直接评测。

## 4. 启动本地推理服务

批量推理及评测使用前三节。启用服务时按需安装附加依赖到个人缓存，在同一终端启动。

```bash
SERVICE_DEPS="$HOME/.cache/vitpose-s5000-service"
python -m pip install --target "$SERVICE_DEPS" -r inference/requirements-service.txt
PYTHONPATH="$SERVICE_DEPS${PYTHONPATH:+:$PYTHONPATH}" \
  python -B inference/serve.py --device musa:0 --port 8000
```

`POST http://127.0.0.1:8000/predict` 接收 `image_base64`（原图字节的 Base64）和 `boxes`（原图像素坐标的 `[x, y, width, height]` 列表）。返回每个人框的关键点、分数、关节 ID，以及本次模型前向秒数。`/docs` 提供请求和返回格式。

</details>
