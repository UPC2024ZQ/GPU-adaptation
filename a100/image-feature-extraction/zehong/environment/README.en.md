[中文](README.md) | [English](README.en.md)

# A100 Runtime Environments

The model mapping in `model_environment.csv` records the Python version and shared installation manifest. From the model directory, use its standalone `requirements.txt` and the commands in the model README.

| Environment | Models | Python | PyTorch | Install manifest |
| --- | ---: | --- | --- | --- |
| g03-feature5 | 25 | 3.10.22 | `2.6.0+cu124` | [requirements-install.txt](shared/g03-feature5/requirements-install.txt) |
| g04-feature4 | 54 | 3.10.22 | `2.6.0+cu124` | [requirements-install.txt](shared/g04-feature4/requirements-install.txt) |

YOLO and MambaVision have additional installation steps in their model READMEs. Use wheels built for the target Python and CUDA versions. With an unstable connection, populate the wheelhouse first using the instructions in the model README.
