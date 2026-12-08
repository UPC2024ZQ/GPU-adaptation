项目包含 58 个分类模型。每个模型使用自己的权重、模型配置、预处理和标签映射，公共运行组件负责推理、计时和标准化预测包，公共评测器负责校验预测包并计算分类指标。
## 项目结构

```text
/data/model inference for GPU adaptation/
├── dataset/                                  # 数据集文件
└── classification/
    ├── evaluate.py                           # 公共分类评测入口
    └── lirongfu/
        ├── environment/
        │   ├── activate_venv.py              # 恢复并激活分类 Python 环境
        │   └── classification-eval.tar.gz    # 分类环境归档
        ├── classification_runtime/           # 公共模型加载、推理、计时和结果导出
        ├── sources/                           # 模型原生实现及源码清单
        ├── docs/
        │   └── datasets.md                    # 数据来源、划分、样本量和标签适配
        ├── tests/                             # 运行组件与接口检查
        ├── models/
        │   └── <模型ID>/
        │       ├── inference.py              # 该模型的统一入口
        │       ├── inference/model.json       # 模型与数据协议配置
        │       ├── weights/best_model.pth     # 模型权重
        │       ├── result/                    # 推理、评测和运行日志
        │       └── README.md                  # 模型说明
        └── serve.py                           # 多张用户图片的常驻推理服务
```

远程数据目录包含 43 个数据集目录，供 58 个模型按配置使用。数据集路径、模型样本范围、标签映射和样本数量以 `classification/lirongfu/docs/datasets.md` 及对应模型的 `README.md` 为准。58 个模型使用的划分各不相同，数据协议中会标明发布版 test、train、固定子集或代理标签等具体范围。

## 1. 激活分类环境

使用 Python 3.10，在同一个 Bash 终端依次执行以下步骤。

```bash
cd "/data/model inference for GPU adaptation"

# 第一步：准备环境
python classification/lirongfu/environment/activate_venv.py

# 第二步：第一步成功后，激活环境。
source /classification-eval/bin/activate
```

脚本检查根目录下的 `/classification-eval`。环境不存在时，从脚本所在目录的 `classification-eval.tar.gz` 解压恢复；存在时复用。首次恢复需要根目录写入权限。准备过程成功时没有提示文本，失败时输出错误并返回非零状态。第一步报错时，应先处理错误，再执行第二步。新终端可直接执行第二步。

`source` 激活当前终端的 Python 环境。后续推理、评测命令在该终端内执行。

检查 Python、PyTorch 和 CUDA：

```bash
python -c 'import sys, torch; print("Python:", sys.executable); print("PyTorch:", torch.__version__); print("CUDA available:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "未检测到 CUDA")'
python -m pip check
```

远程环境清单记录 Python 3.10、PyTorch `2.8.0+cu126`、torchvision `0.23.0+cu126`、TensorFlow `2.15.1` 和 Mamba `2.2.6.post3`。实际能否使用 GPU 以当前服务器驱动和上述 CUDA 检查结果为准。

## 2. 单个模型全量推理与评测

完成环境激活后，在项目根目录运行模型入口。以下示例使用 Dewa 犬只情绪分类模型及其配置的数据集。

```bash
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda \
  --batch-size 64 \
  --evaluate
```

命令会按模型配置读取数据和权重，完成推理、前向计时、预测包导出，并调用公共分类评测器。Dewa 模型配置使用 `dataset/dewa_dog_emotion/` 的 800 张 test 图片。其他模型按各自配置读取数据集，具体划分见数据协议表。

运行完整配置数据集时不要传入 `--max-samples`。如需快速检查加载和推理链路，可运行小样本：

```bash
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda \
  --batch-size 2 \
  --max-samples 2 \
  --evaluate
```

小样本评分保存为该模型结果目录下的 `smoke_results.json`，不会更新完整评测的 `results.json` 和 `inference_time.json`。

模型入口常用参数如下。

| 参数 | 作用 |
|---|---|
| `--device cuda` | 在可用 CUDA GPU 上运行，也可设置为 `cpu` |
| `--batch-size 64` | 批大小，默认值为 64 |
| `--evaluate` | 推理完成后调用公共评测器并保存指标 |
| `--max-samples N` | 最多处理 N 张图片，用于小样本检查；`--max-images` 为同义参数 |
| `--image PATH` | 对单张用户图片推理，不执行基准评测 |
| `--checkpoint PATH` | 指定兼容的模型权重包 |
| `--output PATH` | 指定写入模型 `result/` 目录内的指标 JSON 路径，与 `--evaluate` 配合使用 |
| `--check` | 检查模型权重包，不执行图片推理 |
| `--help` | 查看当前模型入口支持的参数 |

单张图片推理示例：

```bash
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --image inputs/example.jpg \
  --device cuda
```

`inputs/example.jpg` 需要由使用者提供。单张图片没有基准真值，不能与 `--evaluate` 同时使用。

## 3. 单独评测已导出的预测包

带 `--evaluate` 的推理命令会自动完成评测。也可以先推理导出预测包，再调用项目根目录的共享评测器。

```bash
# 推理并导出完整数据集预测包
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64

# 评测该模型最近一次完整预测包
python classification/evaluate.py \
  --run-dir classification/lirongfu/models/Dewa__dog_emotion_v3/result/dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet
```

`--run-dir` 指向包含 `inference_output.json` 的预测包目录。`--bundle` 指向具体的一次运行目录，该目录中包含 `protocol.json`：

```bash
python classification/evaluate.py \
  --bundle "classification/lirongfu/models/Dewa__dog_emotion_v3/result/dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet/runs/<运行ID>"
```

将 `<运行ID>` 替换为 `runs/` 下实际存在的目录名。评测器校验预测包、标签、类别和文件哈希，不会重新加载模型或执行推理。使用 `--bundle` 时，指标写入所选运行目录的 `metrics.json`；使用 `--run-dir` 时，除各运行目录的 `metrics.json` 外，还会在包目录写入 `evaluation_summary.json`。

## 4. 评测指标

指标由 `classification/evaluate.py` 计算，数值以 0 到 1 的小数保存。

| 字段 | 含义 |
|---|---|
| `accuracy`、`top1_accuracy` | Top-1 分类准确率 |
| `top5_accuracy` | 真实类别是否出现在模型原生排序的前五类中 |
| `balanced_accuracy` | 各实际真值类别召回率的宏平均 |
| `macro_precision_over_evaluated_target_classes` | 实际真值类别上的宏平均精确率 |
| `macro_recall_over_evaluated_target_classes` | 实际真值类别上的宏平均召回率 |
| `macro_f1_over_evaluated_target_classes` | 实际真值类别上的宏平均 F1 |
| `weighted_f1` | 按各类真值样本数加权的 F1 |

结果还包含逐类别的 precision、recall、F1 和 support。Top-5 只在类别数不少于五类且模型输出包含原生前五名排序时计算；其他情况在 `metric_status.top5_accuracy` 中记录原因。模型适配中的类别映射、标签排除或连续分数分档规则见对应模型配置及数据协议。

`inference_time.json` 记录前向推理耗时，包括必要的设备同步，不包含权重加载、图片读取、预处理、预测包写入和指标计算。字段为 `total_latency_s`、`sample_count` 和 `avg_latency_ms`。

## 5. 结果保存位置

默认结果写入对应模型目录的 `result/`，例如：

```text
classification/lirongfu/models/Dewa__dog_emotion_v3/result/
├── results.json                         # 最近一次发布的完整评测指标
├── inference_time.json                  # 最近一次完整运行的前向计时
├── latest.json                          # 最近一次完整评测包索引
├── latest_inference.json                # 最近一次完整推理包索引
├── runs/<运行ID>/                       # 本次运行日志和设备信息
│   ├── status.json
│   ├── stdout.log
│   ├── execution.json
│   ├── evaluation_bundle.json
│   └── inference_time.json
└── dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet/
    ├── inference_output.json
    └── runs/<运行ID>/
        ├── annotations.json              # 真值标签和类别
        ├── predictions.json               # 模型预测及可用的原生 Top-k 排序
        ├── protocol.json                  # 数据范围、评分规则和输入文件哈希
        └── metrics.json                   # 该次运行的评测结果
```

`results.json` 和模型级 `inference_time.json` 在完整推理并成功评分后更新。小样本运行的日志、预测包和计时保留在运行目录中，汇总指标写入 `smoke_results.json`。

若要保留已有模型结果，可在运行前指定另一结果根目录。相对路径以项目根目录为基准：

```bash
export CLASSIFICATION_RESULT_ROOT="classification-results/full-run-$(date +%Y%m%d_%H%M%S)"
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64 --evaluate
unset CLASSIFICATION_RESULT_ROOT
```

新结果会写入 `classification-results/<运行批次>/<模型ID>/`。数据集和权重仍按模型配置及默认目录读取。




