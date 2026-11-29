[中文](README.md) | [English](README.en.md)

# A100 Runtime Environments

The model mapping in `model_environment.csv` records the Python version and shared installation manifest. From the model directory, use its standalone `requirements.txt` and the commands in the model README.

| Environment | Models | Python | PyTorch | Install manifest |
| --- | ---: | --- | --- | --- |
| g02-depth | 21 | 3.11.16 | `2.7.1+cu118` | [requirements-install.txt](shared/g02-depth/requirements-install.txt) |

YOLO and MambaVision have additional installation steps in their model READMEs. Use wheels built for the target Python and CUDA versions. With an unstable connection, populate the wheelhouse first using the instructions in the model README.
