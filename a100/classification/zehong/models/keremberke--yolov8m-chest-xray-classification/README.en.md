[中文](README.md) | [English](README.en.md)

# yolov8m-chest-xray-classification

## Assets and environment

Model source information follows. https://huggingface.co/keremberke/yolov8m-chest-xray-classification

Prepare the checkpoint and configuration files in this model directory. Required files include `weights/SHA256SUMS`, `weights/best.pt`, `weights/config.json`
Weights, datasets, and run outputs are prepared separately. See [assets.json](assets.json) for the complete asset description.

| Input option | Default location relative to this model |
| --- | --- |
| `--weights` | `weights` |
| `--dataset-root` | `../../../../dataset/chest-xray-classification` |


## Build and activate the environment

Use Python 3.10.21 and PyTorch `2.6.0+cu124` with an NVIDIA driver compatible with CUDA 12.4. Run these commands from the model directory.

```bash
conda create --override-channels -c conda-forge -n model-runtime python=3.10.21 pip -y
conda activate model-runtime
python -m pip install --no-deps -r requirements.txt
python -c "import cv2, torch; print(cv2.__version__, torch.cuda.is_available())"
```

The pinned list uses headless OpenCV. Use `--no-deps` so pip does not add the GUI build declared by Ultralytics.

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

[A100 YOLO environment setup](../../environment/shared/a100-yolo-classification/README.md)
