[中文](README.md) | [English](README.en.md)

# A100 Runtime Environments

The model mapping in `model_environment.csv` records the Python version and shared installation manifest. From the model directory, use its standalone `requirements.txt` and the commands in the model README.

| Environment | Models | Python | PyTorch | Install manifest |
| --- | ---: | --- | --- | --- |
| a100-yolo-classification | 1 | 3.10.21 | `2.6.0+cu124` | [requirements-install.txt](shared/a100-yolo-classification/requirements-install.txt) |
| clip-hqq-a100-py311 | 1 | 3.11.16 | `2.7.1+cu118` | [requirements-install.txt](shared/clip-hqq-a100-py311/requirements-install.txt) |
| g01-classification | 73 | 3.10.21 | `2.6.0+cu124` | [requirements-install.txt](shared/g01-classification/requirements-install.txt) |
| mamba2 | 2 | 3.12.3 | `2.6.0+cu126` | [requirements-install.txt](shared/mamba2/requirements-install.txt) |

YOLO and MambaVision have additional installation steps in their model READMEs. Use wheels built for the target Python and CUDA versions. With an unstable connection, populate the wheelhouse first using the instructions in the model README.
