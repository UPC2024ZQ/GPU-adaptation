[中文](README.md) | [English](README.en.md)

# RADIO

## Assets and environment

Model source information follows. https://huggingface.co/nvidia/RADIO

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/adaptor_base.py`, `weights/adaptor_generic.py`, `weights/adaptor_mlp.py`, `weights/adaptor_registry.py`, `weights/cls_token.py`, `weights/common.py`, `weights/config.json`, `weights/enable_cpe_support.py`, `weights/enable_spectral_reparam.py`, `weights/eradio_model.py`, `weights/extra_timm_models.py`, `weights/hf_model.py`, `weights/input_conditioner.py`, `weights/model.py`, `weights/model.safetensors`, `weights/open_clip_adaptor.py` See assets.json for the remaining files.
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

From this model directory, download the files below at the listed revision using the Hugging Face CLI. [Published files](https://huggingface.co/nvidia/RADIO/tree/10f0448935988a74dd59b4969ac520dbcd7db293)

```bash
hf download nvidia/RADIO adaptor_base.py adaptor_generic.py adaptor_mlp.py adaptor_registry.py cls_token.py common.py config.json enable_cpe_support.py enable_spectral_reparam.py eradio_model.py extra_timm_models.py hf_model.py input_conditioner.py model.py model.safetensors open_clip_adaptor.py preprocessor_config.json pytorch_model.bin radio_model.py vit_patch_generator.py vitdet.py \
  --revision 10f0448935988a74dd59b4969ac520dbcd7db293 --local-dir weights
```


| Input option | Default location relative to this model |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/imagenet_1k_feature_bundle_1000` |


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
