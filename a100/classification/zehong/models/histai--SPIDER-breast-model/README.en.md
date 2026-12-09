[中文](README.md) | [English](README.en.md)

# SPIDER-breast-model

## Assets and environment

Model source information follows. https://huggingface.co/histai/SPIDER-breast-model

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/config.json`, `weights/configuration_spider.py`, `weights/model.safetensors`, `weights/modeling_spider.py`, `weights/preprocessor_config.json`
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

From this model directory, download the files below at the listed revision using the Hugging Face CLI. Request access to the model first and run `hf auth login`. [Published files](https://huggingface.co/histai/SPIDER-breast-model/tree/b9d9d570f067b352b8966b2aba918983175e45fc)

```bash
hf download histai/SPIDER-breast-model config.json configuration_spider.py model.safetensors modeling_spider.py preprocessor_config.json \
  --revision b9d9d570f067b352b8966b2aba918983175e45fc --local-dir weights
```


| Input option | Default location relative to this model |
| --- | --- |
| `--weights` | `weights` |
| `--hf-cache` | `weights/.runtime_cache` |
| `--dataset-root` | `../../../../dataset/SPIDER-breast/SPIDER-breast` |


Prepare the matching dataset and the histai/hibou-L snapshot under weights/.runtime_cache as listed in assets.json.

## Build and activate the environment

Use Python 3.10.21 and PyTorch `2.6.0+cu124` with an NVIDIA driver compatible with CUDA 12.4. Run these commands from the model directory.

```bash
conda create --override-channels -c conda-forge -n model-runtime python=3.10.21 pip -y
conda activate model-runtime
python -m pip install -r requirements.txt
python -m pip check
```

This environment uses the GUI build of OpenCV. The host must provide its system libraries, including `libGL.so.1`.

## Install from wheels

On a machine with the same platform and Python version, download the pinned wheels. Copy the wheelhouse to the target machine and install inside the activated environment.

```bash
python -m pip download --only-binary=:all: --dest ./wheelhouse -r requirements.txt
python -m pip install --no-index --find-links ./wheelhouse -r requirements.txt
```

## Inference

Activate the corresponding environment and run from this model directory.

```bash
python -B inference.py --output-root result/run_001
```

The default output is result/run_001. Existing run directories are rejected. Use --output-root result/run_002 for another run. See python inference.py --help for model-specific options.

Omit --max-samples to process the declared complete split. Use --max-samples 1 for a functional check.

## Evaluation

Run the task-level evaluator from this model directory.

```bash
python ../../../evaluate.py --run-dir "$PWD/result/run_001"
```

Inference produces inference_output.json and scoring_bundle. The evaluator writes evaluation_summary.json and metrics.json inside the bundle. Dataset splits and label mappings follow the model implementation. See assets.json and inference/ for the model-specific protocol.
