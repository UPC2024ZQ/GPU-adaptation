# 掩码生成：模型推理与统一评测

本目录是掩码生成项目的任务目录，包含公共评测脚本和 16 个模型的推理入口、环境配置、运行日志及结果。MAC 专用模型不在本项目中。模型加载各自的开源权重，沿用已配置的数据集、预处理和推理流程，统一输出 mIoU。

## 目录结构

本文件位于项目的 `mask-generation/`。在 Git 仓库中，共享数据目录为同级的 `a100/dataset/`。以下项目根目录指 Git 仓库的 `a100/` 或服务器上具有相同任务布局的部署目录。串行运行方式见 [lirongfu 操作教程](lirongfu/README.md)。

```text

mask-generation/                     # 本 README 所在目录
    ├── README.md
    ├── evaluate.py                      # 所有模型共用的评测脚本
    └── lirongfu/
        ├── README.md
        ├── environment/
        │   ├── README.md
        │   ├── mask-eval.txt             # Python 依赖版本记录
        │   ├── model_environment.csv     # 模型与环境的对应关系
        │   └── deployment_ready.json     # 部署检查状态
        └── models/<模型名称>/
            ├── README.md
            ├── inference.py             # 单模型入口、日志与状态管理
            ├── inference/
            │   ├── config.json          # 数据集、后端及批次设置
            │   └── sources.json         # 原生源码索引
            ├── weights/best_model.pth    # 模型权重包（无权重下载版本不含此文件）
            └── result/
                ├── results.json         # 最近保存的 mIoU
                ├── inference_time.json  # 纯前向计时
                ├── latest.json          # 最近一次成功完整评测包的信息
                └── runs/<RUN_ID>/
                    ├── stdout.log
                    ├── status.json
                    ├── results.json
                    ├── inference_time.json
                    └── evaluation_bundle.json
```

结果文件按运行阶段生成；尚未结束或失败的运行可能只有日志、状态或部分产物。保留整个 `result/`，不要仅凭目录存在或旧指标文件判断本次运行成功。

## 1. 激活分类环境

使用 Python 3.10，在同一个 Bash 终端依次执行以下步骤。

```bash
cd '/data/model inference for GPU adaptation'

# 第一步：准备环境
python mask-generation/lirongfu/environment/activate_venv.py

# 第二步：第一步成功后，激活环境。
source /mask-eval/bin/activate
```

脚本检查根目录下的 `/mask-eval`。环境不存在时，从脚本所在目录的 `mask-eval.tar.gz` 解压恢复；存在时复用。首次恢复需要根目录写入权限。准备过程成功时没有提示文本，失败时输出错误并返回非零状态。第一步报错时，应先处理错误，再执行第二步。新终端可直接执行第二步。

`source` 激活当前终端的 Python 环境。后续推理、评测命令在该终端内执行。




## 2.推理与评测流程

单模型入口依次执行：加载权重及配置 → 读取数据与预处理 → 推理并记录前向时延 → 导出 COCO 风格评测包 → 调用公共 `evaluate.py` → 保存指标、日志和运行状态。

所有示例均使用相对项目路径。除特别说明外，下面命令从外层项目根目录执行；从本 README 所在目录执行一次 `cd ..` 即可到达该目录。

### 2.1运行一个模型

以 `facebook__sam-vit-base` 为例：

```bash
# 1、在已激活的掩码环境中，从项目根目录进入模型目录
cd mask-generation/lirongfu/models/facebook__sam-vit-base

# 2、推理、计时、导出评测包并评测
python -u inference.py --device cuda --evaluate
```

也可以留在项目根目录执行：

```bash
python -u mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py --device cuda --evaluate
```

直接使用当前激活的 Python 环境，无需添加 `--environment current`。默认保留各模型现有配置；视频模型按原流程逐帧传播，SAM/ONNX 中的批次可能指提示点批次，并不等于一次处理同样数量的图片。具体设置见各模型 `inference/config.json`。




### 2.2只重新评测

下面的命令不加载模型、不重新推理，读取已保存的最近一次成功完整 COCO 评测包：

```bash
python mask-generation/evaluate.py \
  --run-dir mask-generation/lirongfu/models/facebook__sam-vit-base/result/COCO-2017_facebook__sam-vit-base_coco
```

评测指定历史运行时，将路径改为该评测包的 `runs/<RUN_ID>/`。旧布局可继续使用 `--run-dir dataset/COCO-2017_facebook__sam-vit-base_coco`。`--bundle` 是 `--run-dir` 的别名。评测会保存包内 `metrics.json` 和对应运行的指标，完整运行默认也写回模型的 `result/results.json`。

## 3.指标和推理时延

`result/results.json` 保存 mIoU，例如 `{"miou": 0.85}` 表示 85%。IoU 为预测掩码与真实掩码的交集除以并集。公共评测保留各任务的评测单元和聚合规则：单掩码计算 IoU；实例集合按一对一匹配并对未匹配项记零分；视频按对象与帧分组；医学体积按原协议处理。COCO 风格是数据组织方式，这里计算的不是 COCO AP，也不是 J&F。

不同数据集、提示方式及聚合规则下的 mIoU 不能仅凭指标名称相同就直接横向比较。评测包内的 `units`、`mask_pairs` 等为统计计数，不是额外的精度指标。

`result/inference_time.json` 以模型名称为键，保存：

- `total_latency_s`：总前向推理时间，单位秒。
- `sample_count`：累计参与前向计时的样本数。
- `avg_latency_ms`：总前向时间除以样本数，换算为毫秒。

计时不包含数据读取、预处理、评测包封装和指标计算。样本单位随模型流程而定，可能是图片、视频帧、提示实例或切片查询，不能将所有模型的计数一律视为独立图片数。

## 4.日志、结果与未完成运行

- 模型 `result/runs/<RUN_ID>/stdout.log` 保存该模型的终端输出与报错。
- `status.json` 记录运行状态、命令、环境、起止时间及退出码；应结合该文件判断是否完成。
- `evaluation_bundle.json` 通过相对路径指向此次评测包。
- 旧部署的 `inference_logs/<RUN_ID>/` 和 `inference_logs/completed/` 保留了串行入口的历史记录。
- 底层可续跑缓存可能位于服务器 `/tmp/mask-unified-*`，不在本任务目录内；下载 `result/` 不等同于下载全部断点缓存。

运行期间复制下来的日志和状态是下载当时的副本，可能仍显示 `running`，也可能尚未生成最终指标。下载不改变服务器上的运行状态；后续结果需要再次同步。

