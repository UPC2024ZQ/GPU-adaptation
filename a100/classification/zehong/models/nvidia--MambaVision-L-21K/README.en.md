[中文](README.md) | [English](README.en.md)

# MambaVision-L-21K

## Assets and environment

Model source information follows. See assets.json for recorded source information and revision status.

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/config.json`, `weights/configuration_mambavision.py`, `weights/model.safetensors`, `weights/modeling_mambavision.py`
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

| Input option | Default location relative to this model |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset/ILSVRC___imagenet-1k` |


## Build and activate the environment

Use Python 3.12.3 and PyTorch `2.6.0+cu126` with an NVIDIA driver compatible with CUDA 12.6. Run these commands from the model directory.

```bash
conda create --override-channels -c conda-forge -n model-runtime python=3.12.3 pip -y
conda activate model-runtime
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0+cu126 torchvision==0.21.0+cu126 torchaudio==2.6.0+cu126
python -m pip install setuptools==78.1.0 wheel==0.48.0 ninja==1.13.2 packaging==26.3
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
```

Place CUDA extension wheels matching Python, PyTorch and the platform ABI in `wheelhouse/` when available. For source builds, set `CUDA_HOME` and `PATH` for a compatible CUDA Toolkit with `nvcc`.

## Install from wheels

After installing PyTorch and build tools as shown above, place matching CUDA extension wheels in wheelhouse and run the following command.

```bash
python -m pip install --find-links ./wheelhouse --no-build-isolation -r requirements.txt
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
