[中文](README.md) | [English](README.en.md)

# vit_tiny_patch16_224.augreg_in21k

## Assets and environment

Model source information follows. https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/config.json`, `weights/model.safetensors`, `weights/source.json`
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

| Input option | Default location relative to this model |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset/ILSVRC___imagenet-1k` |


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

This model retains all 21,843 output classes. The current alternative protocol maps ImageNet-1K validation labels to the 21K WordNet synsets and ranks the complete logits. Samples of the missing synset n04399382 remain in evaluation and count as errors. This protocol does not establish native ImageNet-21K test accuracy or independence from pretraining data.
