[中文](README.md) | [English](README.en.md)

# A100 运行环境

`model_environment.csv` 记录各模型的 Python 版本与共享安装清单。进入模型目录后，可按该模型 README 使用独立的 `requirements.txt` 安装。

| 环境 | 模型数 | Python | PyTorch | 安装清单 |
| --- | ---: | --- | --- | --- |
| a100-yolo-classification | 1 | 3.10.21 | `2.6.0+cu124` | [requirements-install.txt](shared/a100-yolo-classification/requirements-install.txt) |
| clip-hqq-a100-py311 | 1 | 3.11.16 | `2.7.1+cu118` | [requirements-install.txt](shared/clip-hqq-a100-py311/requirements-install.txt) |
| g01-classification | 71 | 3.10.21 | `2.6.0+cu124` | [requirements-install.txt](shared/g01-classification/requirements-install.txt) |
| mamba2 | 2 | 3.12.3 | `2.6.0+cu126` | [requirements-install.txt](shared/mamba2/requirements-install.txt) |

YOLO 和 MambaVision 的安装有顺序要求，请按模型 README 操作。wheel 须匹配目标 Python 和 CUDA 版本。网络不稳定时可按模型 README 先准备 wheelhouse。
