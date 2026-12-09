[中文](README.md) | [English](README.en.md)

# aimv2-3b-patch14-448

## Assets and environment

Model source information follows. https://huggingface.co/apple/aimv2-3B-patch14-448

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/config.json`, `weights/configuration_aimv2.py`, `weights/model.safetensors`, `weights/modeling_aimv2.py`, `weights/preprocessor_config.json`
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

From this model directory, download the files below at the listed revision using the Hugging Face CLI. [Published files](https://huggingface.co/apple/aimv2-3B-patch14-448/tree/70810b618e4456b724bacc8ef4d2d038060ceda6)

```bash
hf download apple/aimv2-3B-patch14-448 config.json configuration_aimv2.py model.safetensors modeling_aimv2.py preprocessor_config.json \
  --revision 70810b618e4456b724bacc8ef4d2d038060ceda6 --local-dir weights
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

For a one-image check, create a bundle from the first manifest record and run inference with it.

```bash
python - <<'PY'
import json
import shutil
from pathlib import Path

source = Path("../../../../dataset/imagenet_1k_feature_bundle_1000")
target = Path("result/sample_bundle_001")
target.mkdir(parents=True)
with (source / "input_manifest.jsonl").open(encoding="utf-8") as manifest:
    row = next(line for line in manifest if line.strip())
relative = Path(json.loads(row)["relative_path"])
(target / relative).parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(source / relative, target / relative)
(target / "input_manifest.jsonl").write_text(row, encoding="utf-8")
PY
python -B inference.py --bundle result/sample_bundle_001 --output-root result/env_test
```
## Cross-device output comparison

Run the task-level evaluator from this model directory.

```bash
python ../../../evaluate.py /path/to/a100/run /path/to/candidate/run --output-root "$PWD/result/comparison_001"
```

The first path is the A100 baseline run and the second is the candidate-device run. Both must be accessible on the evaluation machine. Use matching checkpoints, original samples and feature definitions. See the [task README](../../../README.en.md) for directory contents and path organization. The report includes cosine similarity and numerical errors.
