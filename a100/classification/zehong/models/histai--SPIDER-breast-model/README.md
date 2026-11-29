[中文](README.md) | [English](README.en.md)

# SPIDER-breast-model

## 资产与环境

模型来源为 https://huggingface.co/histai/SPIDER-breast-model

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/configuration_spider.py`, `weights/model.safetensors`, `weights/modeling_spider.py`, `weights/preprocessor_config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--hf-cache` | `weights/.runtime_cache` |
| `--dataset-root` | `../../../../dataset/SPIDER-breast/SPIDER-breast` |


按 assets.json 准备对应数据集及 weights/.runtime_cache 下的 histai/hibou-L 骨干快照。

## 创建并激活环境

使用 Python 3.10.21、PyTorch `2.6.0+cu124` 及支持 CUDA 12.4 的 NVIDIA 驱动。在模型目录执行以下命令。

```bash
conda create -n model-runtime python=3.10.21 pip -y
conda activate model-runtime
python -m pip install -r requirements.txt
python -m pip check
```

该环境使用 GUI 版 OpenCV，目标系统需要提供 `libGL.so.1` 等系统库。

## 使用 wheel 安装

在平台及 Python 版本相同的机器预下载锁定的 wheel，将 wheelhouse 复制到目标机，再在已激活的环境中安装。

```bash
python -m pip download --only-binary=:all: --dest ./wheelhouse -r requirements.txt
python -m pip install --no-index --find-links ./wheelhouse -r requirements.txt
```

## 推理

激活对应环境后，从本模型目录运行。

```bash
python -B inference.py --output-root result/run_001
```

默认结果为 result/run_001，已有目录不会覆盖。可用 --output-root result/run_002 选择新目录。完整参数见 python inference.py --help。

完整数据推理省略 --max-samples，功能检查可加 --max-samples 1。

## 评分

在本模型目录执行，使用分类任务已有的公共评分器。

```bash
python ../../../evaluate.py --run-dir "$PWD/result/run_001"
```

推理输出包含 inference_output.json 和 scoring_bundle。评分结果见 evaluation_summary.json 与评分包内的 metrics.json。
数据划分和标签映射保留模型实现中的协议，具体限制见 assets.json 与 inference/ 内的实现。
