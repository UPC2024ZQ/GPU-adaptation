[中文](README.md) | [English](README.en.md)

# MambaVision-L-21K

## 资产与环境

模型来源为 来源与必要文件见 assets.json，未固定的版本需在准备资产时确认。

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/configuration_mambavision.py`, `weights/model.safetensors`, `weights/modeling_mambavision.py`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset/ILSVRC___imagenet-1k` |


## 创建并激活环境

使用 Python 3.12.3、PyTorch `2.6.0+cu126` 及支持 CUDA 12.6 的 NVIDIA 驱动。在模型目录执行以下命令。

```bash
conda create -n model-runtime python=3.12.3 pip -y
conda activate model-runtime
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0+cu126 torchvision==0.21.0+cu126 torchaudio==2.6.0+cu126
python -m pip install setuptools==78.1.0 wheel==0.48.0 ninja==1.13.2 packaging==26.3
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
```

如有与 Python、PyTorch 和平台 ABI 匹配的 CUDA 扩展 wheel，请放在 `wheelhouse/`。从源码构建时，通过 `CUDA_HOME` 和 `PATH` 指定带 `nvcc` 的兼容 CUDA Toolkit。

## 使用 wheel 安装

按上节安装 PyTorch 和构建依赖后，将匹配的 CUDA 扩展 wheel 放入 wheelhouse，再执行以下命令。

```bash
python -m pip install --find-links ./wheelhouse --no-build-isolation -r requirements.txt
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
