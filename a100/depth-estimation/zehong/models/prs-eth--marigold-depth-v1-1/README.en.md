[中文](README.md) | [English](README.en.md)

# marigold-depth-v1-1

## Assets and environment

Model source information follows. https://huggingface.co/prs-eth/marigold-depth-v1-1

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/model_index.json`, `weights/scheduler`, `weights/text_encoder`, `weights/tokenizer`, `weights/unet`, `weights/vae`
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

From this model directory, download the files below at the listed revision using the Hugging Face CLI. [Published files](https://huggingface.co/prs-eth/marigold-depth-v1-1/tree/9571e7123e258cf052b4e54241f17971c290e9a8)

```bash
hf download prs-eth/marigold-depth-v1-1 model_index.json \
  --revision 9571e7123e258cf052b4e54241f17971c290e9a8 --local-dir weights
```


| Input option | Default location relative to this model |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset` |


## Build and activate the environment

Use Python 3.11.16 and PyTorch `2.7.1+cu118` with an NVIDIA driver compatible with CUDA 11.8. Run these commands from the model directory.

```bash
conda create --override-channels -c conda-forge -n model-runtime python=3.11.16 pip -y
conda activate model-runtime
python -m pip install -r requirements.txt
python -m pip check
```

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

The evaluator reads saved depth predictions and ground truth and reports AbsRel, RMSE, Log10 and delta metrics. Scale alignment, cropping and depth limits follow the declared prediction type and dataset protocol. See the task README for details.
