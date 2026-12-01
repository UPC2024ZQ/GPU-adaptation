[中文](README.md) | [English](README.en.md)

# A100 运行环境

`model_environment.csv` 记录各模型的 Python 版本与共享安装清单。进入模型目录后，可按该模型 README 使用独立的 `requirements.txt` 安装。

| 环境 | 模型数 | Python | PyTorch | 安装清单 |
| --- | ---: | --- | --- | --- |
| g03-feature5 | 25 | 3.10.22 | `2.6.0+cu124` | [requirements-install.txt](shared/g03-feature5/requirements-install.txt) |
| g04-feature4 | 54 | 3.10.22 | `2.6.0+cu124` | [requirements-install.txt](shared/g04-feature4/requirements-install.txt) |

YOLO 和 MambaVision 的安装有顺序要求，请按模型 README 操作。wheel 须匹配目标 Python 和 CUDA 版本。网络不稳定时可按模型 README 先准备 wheelhouse。
