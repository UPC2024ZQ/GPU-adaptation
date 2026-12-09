# A100 图像分类

所有模型共用一份环境包。使用 NVIDIA A100 和 NVIDIA PyTorch `25.06-py3` 容器，保留 `classification/zhangqiao/models/` 下的模型目录结构，并在各模型的 `weights/` 下准备权重。

## 1. 还原共享环境

在 Bash 中进入本 README 所在目录，即 `classification/zhangqiao/`。以下步骤在同一个终端中执行。已有共享环境时会跳过解压。

```bash
OWNER_DIR="$(pwd -P)"
TASK_DIR="$(dirname "$OWNER_DIR")"
DATA_ROOT="${DATA_ROOT:-$TASK_DIR/../dataset}"
VENV_ROOT="${VENV_ROOT:-$HOME/.venvs}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/zhangqiao-classification}"
PYTHON="$VENV_ROOT/zhangqiao-classification-a100/bin/python"

if [ ! -x "$PYTHON" ]; then
  mkdir -p "$VENV_ROOT"
  tar -xzf "$OWNER_DIR/environment/classification-a100-ngc25.06-py312.tar.gz" -C "$VENV_ROOT"
fi

"$PYTHON" -c 'import torch; print(torch.cuda.get_device_name(0))'
```

数据挂载在其他位置时，在执行前设置 `DATA_ROOT`。已有数据缓存或虚拟环境时，可通过 `CACHE_ROOT` 和 `VENV_ROOT` 指定所在目录。

## 2. 小样本推理与评测

下例选 ResNet-18。换模型只需改 `MODEL` 的目录名，换卡时改 `DEVICE`。ImageNet-1K 和蘑菇模型第一次运行会准备本地缓存，后续自动复用。缓存目录需要可以写入。

```bash
MODEL="microsoft--resnet18"
DEVICE="cuda:0"

run_classification() (
  set -euo pipefail
  phase="$1"
  model_dir="$OWNER_DIR/models/$MODEL"
  limit=()
  extra=()
  if [ "$phase" = smoke ]; then
    limit=(--limit 8)
  fi

  case "$MODEL" in
    aaraki--vit-base-patch16-224-in21k-finetuned-cifar10|nateraw--vit-base-patch16-224-cifar10)
      dataset="$DATA_ROOT/cifar-10-batches-py"
      extra=(--workers 4 --warmup 1 --progress-every 100)
      ;;
    apple--mobilevitv2-1.0-imagenet1k-256|microsoft--swinv2-tiny-patch4-window8-256)
      dataset="$CACHE_ROOT/imagenet-1k/val"
      extra=(--manifest "$CACHE_ROOT/imagenet-1k/hf_labels.csv"
             --synsets "$DATA_ROOT/imagenet-1k/imagenet1k_synsets.txt"
             --workers 4 --warmup 1 --progress-every 100)
      ;;
    *)
      dataset_name="$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["dataset_name"])' \
        "$model_dir/inference/model_config.json")"
      case "$dataset_name" in
        ImageNet2012)
          dataset="$CACHE_ROOT/imagenet-1k"
          ;;
        Mushroom-Species)
          dataset="$CACHE_ROOT/mushroom-species"
          if [ ! -d "$dataset" ]; then
            mkdir -p "$CACHE_ROOT"
            stage="$(mktemp -d "$CACHE_ROOT/mushroom-species.XXXXXX")"
            find "$DATA_ROOT/Mushroom-Species/dataset" -mindepth 1 -maxdepth 1 -type d -print0 |
              xargs -0 -P 8 -I '{}' cp -R '{}' "$stage/"
            test "$(find "$stage" -type f | wc -l)" -eq 77382
            mv -T "$stage" "$dataset"
          fi
          ;;
        *)
          dataset="$DATA_ROOT/$dataset_name"
          ;;
      esac
      ;;
  esac

  if [[ "$dataset" == "$CACHE_ROOT/imagenet-1k" || "$dataset" == "$CACHE_ROOT/imagenet-1k/val" ]]; then
    if [ ! -f "$CACHE_ROOT/imagenet-1k/cache_complete.json" ]; then
      "$PYTHON" -B "$model_dir/inference/stage_imagenet.py" \
        --source "$DATA_ROOT/imagenet-1k" --cache-root "$CACHE_ROOT"
    fi
  fi

  run="$model_dir/result/${phase}_$(date +%Y%m%d_%H%M%S_%N)"
  "$PYTHON" -B "$model_dir/inference.py" --dataset "$dataset" \
    --device "$DEVICE" --runtime native --phase "$phase" --batch-size 32 \
    --output-root "$run" "${limit[@]}" "${extra[@]}"
  "$PYTHON" -B "$TASK_DIR/evaluate.py" --run-dir "$run"
  printf 'Results: %s\n' "$run"
)

run_classification smoke
```

## 3. 全量推理与评测

```bash
run_classification full
```

结果写入所选模型的 `result/`。在 `evaluation_summary.json` 中查看评分目录及 Top-1，在 `forward_timing.json` 或 `summary.json` 中查看前向耗时（ms/图）。AugReg ViT 会分别生成 `global-21843` 和 `restricted-999` 两套评分。

<details>
<summary>模型与数据集索引</summary>

数据源路径相对于 `DATA_ROOT`。ImageNet-1K 模型使用 50,000 张验证图，CIFAR-10 模型使用 10,000 张测试图。

| 模型目录 | 数据源 |
|---|---|
| Devarshi--Brain_Tumor_Classification | `Brain-Tumor-Classification/` |
| EdBianchi_vit-fire-detection | `SmokeFire/` |
| Illia56--Illia56-Military-Aircraft-Detection | `Military-Aircraft-Detection/` |
| RavenOnur--Sign-Language | `Sign_Language_MNIST/` |
| aaraki--vit-base-patch16-224-in21k-finetuned-cifar10 | `cifar-10-batches-py/` |
| amrul-hzz--watermark_detector | `scenery_watermarks/` |
| apple--coreml-FastViT-MA36 | `imagenet-1k/` |
| apple--mobileclip_s0_timm | `imagenet-1k/` |
| apple--mobilevitv2-1.0-imagenet1k-256 | `imagenet-1k/` |
| dima806--mushrooms_image_detection | `Mushroom-Species/dataset/` |
| facebook--convnextv2-huge-22k-512 | `imagenet-1k/` |
| facebook--deit-small-patch | `imagenet-1k/` |
| microsoft--resnet101 | `imagenet-1k/` |
| microsoft--resnet152 | `imagenet-1k/` |
| microsoft--resnet18 | `imagenet-1k/` |
| microsoft--resnet34 | `imagenet-1k/` |
| microsoft--resnet50 | `imagenet-1k/` |
| microsoft--swinv2-tiny-patch4-window8-256 | `imagenet-1k/` |
| nateraw--vit-base-patch16-224-cifar10 | `cifar-10-batches-py/` |
| nickmuchi--vit-finetuned-chest-xray-pneumonia | `chest-xray-pneumonia/chest_xray/` |
| rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224 | `Human_Action_Recognition/` |
| strangerguardhf--nsfw-image-detection | `NSFW-MultiDomain-Classification/` |
| timm--vit_base_patch16_224.augreg_in21k | `imagenet-1k/` |

</details>
