[中文](README.md) | [English](README.en.md)

[模型索引](../../README.md) · [环境解包](../../environment/README.md) · [任务页](../../../README.md)

## 1. 填写路径

将 PROJECT_ROOT 改为实例中的项目挂载目录。数据和权重单独挂载时，改 DATA_ROOT 或 WEIGHTS。环境解包到可写且可执行的 ENV_ROOT，结果默认存放在本模型的 result/。

```bash
PROJECT_ROOT="/your/mount/model inference for GPU adaptation"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$HOME/a100-envs"

TASK="classification"
MODEL="codewithdark--vit-chest-xray"
MODEL_DIR="$PROJECT_ROOT/$TASK/zehong/models/$MODEL"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/chexpert"
ENV_NAME="a100-g01-classification"
ENV_DIR="$ENV_ROOT/$ENV_NAME"
ARCHIVE="$PROJECT_ROOT/$TASK/zehong/environment/shared/g01-classification/a100-g01-classification.tar.gz"
```

## 权重与数据

模型来源：https://huggingface.co/codewithdark/vit-chest-xray。入口在加速卡上离线推理，保存预测后由独立 CPU 评分器计算精度。

在 `weights/` 准备 [assets.json](assets.json) 中列出的权重与配置。数据默认位置为 `../../../../dataset/chexpert/`，包含 CheXpert-v1.0-small 的完整验证划分：`valid.csv` 和其引用的 234 张 `valid/<patient>/<study>/<image>.jpg`。CSV 中的 `CheXpert-v1.0-small/` 前缀由加载器去除后定位图像，不修改原 CSV。数据按其访问条款单独获取，权重和数据不随代码发布。

## 可选：按依赖清单自建环境

Python 3.10.21；NVIDIA 驱动须支持 CUDA 12.4，PyTorch 为 2.6.0+cu124。
在本模型目录执行；requirements.txt 是现有共享环境的独立依赖清单。现有环境通过测试不等于已经验证了另一台机器上的空环境安装。

```bash
conda create -n chexpert-runtime python=3.10.21 pip -y
conda activate chexpert-runtime
python -m pip install -r requirements.txt
python -m pip check
```

完整清单包含 GUI 版 OpenCV；安装这些包时，系统应提供 libGL.so.1。模型入口本身不导入 OpenCV。

离线安装可在相同平台、相同 Python 版本的联网机器下载 wheel，再复制到目标机器。

```bash
python -m pip download --only-binary=:all: --dest wheelhouse -r requirements.txt
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
```

## 2. 部署并激活环境

首次解包使用空目录。

```bash
mkdir -p "$ENV_DIR" &&
  tar -xzf "$ARCHIVE" -C "$ENV_DIR" &&
  "$ENV_DIR/bin/python" "$ENV_DIR/bin/conda-unpack"
```

后续会话填好路径后直接激活。

```bash
source "$ENV_DIR/bin/activate" &&
  python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

## 3. 推理

默认以 `--max-samples 1` 检查一个样本。全量评测时删除 `--max-samples 1`。

```bash
mkdir -p "$RESULT_ROOT" &&
  RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")" &&
  RUN_DIR="$RUN_BASE/inference" &&
  cd "$MODEL_DIR" &&
  python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" \
    --output-root "$RUN_DIR" --max-samples 1
```

## 4. 评分

```bash
python -B "$PROJECT_ROOT/$TASK/evaluate_multilabel.py" --run-dir "$RUN_DIR"
```

相对输入、输出路径均以模型目录为准。已存在的结果目录不会覆盖；再次运行请改为 `result/run_002` 等新目录。默认 FP32、batch size 64、workers 8、预热 3 次，不回退 CPU。前向耗时由设备事件测量，排除预处理、传输、预热、sigmoid 与离线评分。
使用 **evaluate_multilabel.py**，不能使用单分类的 `evaluate.py`。在本模型目录执行：

评分只读取 `inference_output.json` 和 `scoring_bundle/` 内的 `annotations.json`、`predictions.json`、`protocol.json`，不加载模型或图像。输出为 `evaluation_summary.json` 与 `scoring_bundle/metrics.json`。迁移结果时应保留整个运行目录。

5 个输出按上游顺序为 Cardiomegaly、Edema、Consolidation、Pneumonia、No Finding，逐标签使用 sigmoid > 0.5，不用 softmax/argmax。主要指标 `label_accuracy` = 正确二元判断数 /（图像数 × 5），不是 Top-1。空 GT 置 0，不确定值 -1 拒绝评分。预处理从权重中的 preprocessor_config.json 读取。

## 5. 验收结果

在本次全量推理的输出目录中核对评分样本数与登记数据集，再读取下表两项。

| 登记指标 | 结果文件 | JSON 字段 |
| --- | --- | --- |
| 逐标签二分类 Accuracy（5 个标签） | `scoring_bundle/metrics.json` | `metrics.label_accuracy` |
| 平均前向推理耗时（ms/图） | `inference_summary.json` | `forward_ms_per_image` |
