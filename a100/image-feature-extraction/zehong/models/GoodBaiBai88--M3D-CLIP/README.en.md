[中文](README.md) | [English](README.en.md)

# M3D-CLIP

## Assets and environment

Model source information follows. https://huggingface.co/GoodBaiBai88/M3D-CLIP

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/config.json`, `weights/configuration_m3d_clip.py`, `weights/model.safetensors`, `weights/modeling_m3d_clip.py`, `weights/pretrained_ViT.bin`, `weights/special_tokens_map.json`, `weights/tokenizer_config.json`
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

From this model directory, download the files below at the listed revision using the Hugging Face CLI. [Published files](https://huggingface.co/GoodBaiBai88/M3D-CLIP/tree/ae091d89a0ef38b533ecc4ed21426f7658853963)

```bash
hf download GoodBaiBai88/M3D-CLIP config.json configuration_m3d_clip.py model.safetensors modeling_m3d_clip.py pretrained_ViT.bin special_tokens_map.json tokenizer_config.json \
  --revision ae091d89a0ef38b533ecc4ed21426f7658853963 --local-dir weights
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
