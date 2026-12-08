[中文](README.md) | [English](README.en.md)

# granite-geospatial-land-surface-temperature

## Assets and environment

Model source information follows. https://huggingface.co/ibm-granite/granite-geospatial-land-surface-temperature

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/LST_model.ckpt`, `weights/config.yaml`
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

From this model directory, download the files below at the listed revision using the Hugging Face CLI. [Published files](https://huggingface.co/ibm-granite/granite-geospatial-land-surface-temperature/tree/d45655ca6530289dde73be24895dad5a19c1a591)

```bash
hf download ibm-granite/granite-geospatial-land-surface-temperature LST_model.ckpt config.yaml \
  --revision d45655ca6530289dde73be24895dad5a19c1a591 --local-dir weights
```


| Input option | Default location relative to this model |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/granite_biomass_bundle` |


## Build and activate the environment

Use Python 3.10.22 and PyTorch `2.6.0+cu124` with an NVIDIA driver compatible with CUDA 12.4. Run these commands from the model directory.

```bash
conda create --override-channels -c conda-forge -n model-runtime python=3.10.22 pip -y
conda activate model-runtime
python -m pip install -r requirements.txt
python -m pip check
```

## Inference

Activate the corresponding environment and run from this model directory.

```bash
python -B inference.py --output-root result/run_001
```

The default output is result/run_001. Existing run directories are rejected. Use --output-root result/run_002 for another run. See python inference.py --help for model-specific options.

Omit --max-samples to process the declared complete split. Use --max-samples 1 for a functional check.

## Cross-device output comparison

Run the task-level evaluator from this model directory.

```bash
python ../../../evaluate.py /path/to/a100/run /path/to/candidate/run --output-root "$PWD/result/comparison_001"
```

The first path is the A100 baseline run and the second is the candidate-device run. Both must be accessible on the evaluation machine. Use matching checkpoints, original samples and feature definitions. See the [task README](../../../README.en.md) for directory contents and path organization. The report includes cosine similarity and numerical errors.

This entry compares outputs for multispectral remote-sensing inputs. Biomass, canopy height and land-surface temperature use regression outputs. UKI uses segmentation outputs. The common feature evaluator measures cross-device numerical differences. Task accuracy requires the corresponding ground truth and evaluation protocol.
