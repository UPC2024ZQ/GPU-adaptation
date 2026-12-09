# 王旭的 A100 图像分类

本说明覆盖 `classification/wangxu/models/` 下已归档的 31 个项目。下方索引列出各项目实际读取的数据、样本范围和镜像。权重、配置与校验清单在各模型的 `weights/`。数据在仓库根目录的 `dataset/`。模型版本、预处理和标签映射见对应模型 README 的 A100 运行章节。

## 1. 导入镜像

在能访问 `shenligong` 挂载且支持 NVIDIA GPU 容器的 A100 Linux 主机上，使用 Bash 执行。31 个模型共用镜像 `wangxu-classification-a100:ngc25.06-v1`。镜像基于 NVIDIA PyTorch 25.06，包含已归档的 `wangxu-a100` 环境。原运行基线为 Python 3.12.3、CUDA 12.9、PyTorch `2.8.0a0+5228986c39.nv25.06`、Transformers `4.57.6`。权重和数据由挂载提供。

首次导入需要 [镜像包](environment/wangxu-classification-a100-ngc25.06-v1.tar.gz) 和 [SHA-256 文件](environment/wangxu-classification-a100-ngc25.06-v1.tar.gz.sha256)。管理员迁移镜像时一起携带这两个文件。现有 A100 实例若已经运行在同版 NVIDIA PyTorch 25.06 基础容器内、终端没有 Docker，按本节末的办法从离线环境快照恢复。

```bash
cd '/data/model inference for GPU adaptation' || return 2 2>/dev/null || exit 2
PROJECT="$(realpath -- .)"
findmnt -T "$PROJECT" && df -hT "$PROJECT"
```

确认上一步显示的是 `shenligong`。挂载点有变更时，替换 `cd` 的路径。下面各段在同一个 Bash 终端执行。若镜像已导入，可复用该镜像，仍需定义 `DOCKER`、`IMAGE`、`GPU` 和 `wx_run`。

```bash
[[ "$(findmnt -n -o SOURCE -T "$PROJECT")" == shenligong ]] || { echo '请先挂载 shenligong'; return 2 2>/dev/null || exit 2; }
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  DOCKER=(sudo docker)
fi
IMAGE='wangxu-classification-a100:ngc25.06-v1'
IMAGE_DIR="$PROJECT/classification/wangxu/environment"
ARCHIVE='wangxu-classification-a100-ngc25.06-v1.tar.gz'
(
  cd "$IMAGE_DIR" &&
  sha256sum -c "$ARCHIVE.sha256" &&
  "${DOCKER[@]}" image load -i "$ARCHIVE" &&
  "${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}}'
)
```

用 `nvidia-smi -L` 确认 GPU 编号，下例选主机上的第 0 张卡。容器只看见所选 GPU，模型入口中的 `--device 0` 指容器内的 `cuda:0`。第一次运行先核对 GPU 和依赖，再启动模型。

```bash
nvidia-smi -L
GPU=0
wx_run() {
  "${DOCKER[@]}" run --rm -i --gpus "device=$GPU" --shm-size=8g \
    --network none --mount "type=bind,src=$PROJECT,dst=/wx-project" \
    --workdir /wx-project -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    "$IMAGE" "$@"
}
wx_run python -B - <<'PY'
from importlib.metadata import version
from pathlib import Path
from packaging.requirements import Requirement
import torch
import torchvision
import transformers

for line in Path('classification/wangxu/environment/wangxu_a100.txt').read_text().splitlines():
    value = line.partition('#')[0].strip()
    if value:
        requirement = Requirement(value)
        actual = version(requirement.name)
        if not requirement.specifier.contains(actual, prereleases=True):
            raise SystemExit(f'{requirement.name}: installed {actual}, expected {requirement.specifier}')
gpu = torch.cuda.get_device_name(0)
if 'A100' not in gpu or (torch.ones(1, device='cuda:0') + 1).item() != 2:
    raise SystemExit('A100 CUDA check failed')
print(f'A100 ready | {gpu} | torch={torch.__version__} | CUDA={torch.version.cuda} | transformers={transformers.__version__}')
PY
```

**已有同版 NVIDIA 基础容器时**，可从 `shenligong` 桶根下的 `wangxu-a100-runtime/` 恢复同一份离线环境快照。该路径在桶根挂载为 `/data` 时对应 `/data/wangxu-a100-runtime/`。看到 `A100 ready` 后，在当前终端继续执行下文。此方式的 GPU 由实例分配，默认使用实例内 `cuda:0`。

```bash
if source /data/wangxu-a100-runtime/activate.sh && cd "$PROJECT"; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  wx_run() { "$@"; }
fi
```

## 2. 小样本推理

下例使用 `microsoft_resnet-18`。按文末索引修改 `MODEL`。标为 `--limit` 的入口可用同一段命令试跑 32 张。脚本仍会按原协议检查输入和权重，ImageNet 在对象存储挂载上的准备阶段可能较慢。标为“帮助检查”的模型可执行 `wx_run python -B "$MODEL/inference.py" --help` 检查入口，真实推理使用第 3 节。

```bash
MODEL='classification/wangxu/models/microsoft_resnet-18'
RUN="$MODEL/result/smoke_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
wx_run python -u -B "$MODEL/inference.py" --device 0 --limit 32 --output-dir "$RUN" &&
wx_run python -u -B classification/evaluate.py --run-dir "$RUN"
```

## 3. 全量推理与评测

将 `MODEL` 的最后一段改成索引中的模型目录名。默认按该模型归档的样本划分和顺序运行。沿用 FP32、eager、batch 32、4 个 DataLoader workers、CPU intra-op/inter-op 各 1、1 批预热、关闭 AMP 和 TF32。同步计时覆盖每批 GPU 前向。命令为每次实验分配一个新的 `result/<run-id>/`。

```bash
MODEL='classification/wangxu/models/microsoft_resnet-18'
RUN="$MODEL/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
wx_run python -u -B "$MODEL/inference.py" --device 0 --output-dir "$RUN" &&
case "${MODEL##*/}" in
  fancyfeast_joytag|Camais03_camie-tagger|Camais03_camie-tagger-v2)
    printf '模型内多标签评分已完成，结果目录 %s\n' "$RUN"
    ;;
  *)
    wx_run python -u -B classification/evaluate.py --run-dir "$RUN"
    ;;
esac
```

单标签项目由公共评分器读取该次 `inference_output.json`，结果写入 `evaluation_summary.json` 和 `standardized_classification/metrics.json`。平均前向耗时见 `summary.json`。需要单独复核已有单标签预测时，先把 `RUN` 设为已有运行目录，再执行 `wx_run python -u -B classification/evaluate.py --run-dir "$RUN"`。评分会写入该运行目录。

## 4. 特殊项目

- **JoyTag 和两版 Camie** 在各自的 `inference.py` 内完成多标签推理和评分，输出 mAP、Micro-F1、Macro-F1 与平均前向耗时。JoyTag 分数在 `metrics.json`，两版 Camie 在 `standardized_multilabel/metrics.json`。三者复用 Danbooru2022 固定分片 `data-0001.zip` 的全部 5,000 对图像和标签。Camie 分片与作者另外发布的验证划分各有独立口径。
- **BEiT 22K** 在 ImageNet-1K 验证集全部 50,000 张上保留完整 21,841 类排名。真实标签映射到原输出位置，缺少对应输出的 50 张 teddy bear 保留在分母并计错。
- **MambaVision** 使用模型目录内的 PyTorch selective scan 实现，在 CUDA 上执行。**ResNet-50 A1** 使用模型权重指定的 288×288 测试预处理。
- **二分类** 使用公共评分包的 Accuracy（Top-1），Precision 与 Recall 按各模型 README 指定的正类读取。AADB 的 TestNew 同时需要原图目录 `AADB_newtest_originalSize/` 和 `AADBinfo.mat`，`aesthetic` 标签使用原约定的 0.5 阈值。

<details>
<summary>31 个模型的镜像与数据索引</summary>

表中 `ngc25.06-v1` 指第 1 节的统一镜像。共享输入路径均相对于仓库根目录，模型名链接指向各自的 README。

| 模型目录 | 镜像 | 共享输入 | 正式范围 | 小样本或入口检查 |
|---|---|---|---|---|
| [AdamCodd_vit-base-nsfw-detector](models/AdamCodd_vit-base-nsfw-detector/README.md) | `ngc25.06-v1` | `dataset/MV-VDB-photos-small/` | 11,000 张 | 帮助检查 |
| [apple_mobilevit-small](models/apple_mobilevit-small/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [Ateeqq_ai-vs-human-image-detector](models/Ateeqq_ai-vs-human-image-detector/README.md) | `ngc25.06-v1` | `dataset/CIFAKE/test-00000-of-00001.parquet` | test 20,000 张 | 帮助检查 |
| [cafeai_cafe_aesthetic](models/cafeai_cafe_aesthetic/README.md) | `ngc25.06-v1` | `dataset/AADB/` | TestNew 1,000 张 | 帮助检查 |
| [Camais03_camie-tagger](models/Camais03_camie-tagger/README.md) | `ngc25.06-v1` | `dataset/danbooru2022/data/data-0001.zip` | 固定分片 5,000 张 | 帮助检查 |
| [Camais03_camie-tagger-v2](models/Camais03_camie-tagger-v2/README.md) | `ngc25.06-v1` | `dataset/danbooru2022/data/data-0001.zip` | 固定分片 5,000 张 | 帮助检查 |
| [dima806_facial_emotions_image_detection](models/dima806_facial_emotions_image_detection/README.md) | `ngc25.06-v1` | `dataset/FER2013/fer2013.csv` | PrivateTest 3,589 张 | `--limit` |
| [dima806_fairface_age_image_detection](models/dima806_fairface_age_image_detection/README.md) | `ngc25.06-v1` | `dataset/FairFace/val.pt` | validation 10,954 张 | `--limit` |
| [Falconsai_nsfw_image_detection](models/Falconsai_nsfw_image_detection/README.md) | `ngc25.06-v1` | `dataset/MV-VDB-photos-small/` | 11,000 张 | 帮助检查 |
| [fancyfeast_joytag](models/fancyfeast_joytag/README.md) | `ngc25.06-v1` | `dataset/danbooru2022/data/data-0001.zip` | 固定分片 5,000 张 | 帮助检查 |
| [giacomoarienti_nsfw-classifier](models/giacomoarienti_nsfw-classifier/README.md) | `ngc25.06-v1` | `dataset/NSFW-MultiDomain-Classification/` | 26,483 张 | 帮助检查 |
| [google_mobilenet_v2_1.0_224](models/google_mobilenet_v2_1.0_224/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [Marqo_nsfw-image-detection-384](models/Marqo_nsfw-image-detection-384/README.md) | `ngc25.06-v1` | `dataset/MV-VDB-photos-small/` | 11,000 张 | 帮助检查 |
| [microsoft_beit-base-patch16-224-pt22k-ft22k](models/microsoft_beit-base-patch16-224-pt22k-ft22k/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | 帮助检查 |
| [microsoft_resnet-18](models/microsoft_resnet-18/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [microsoft_resnet-50](models/microsoft_resnet-50/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [microsoft_swin-tiny-patch4-window7-224](models/microsoft_swin-tiny-patch4-window7-224/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [nateraw_food](models/nateraw_food/README.md) | `ngc25.06-v1` | `dataset/Food-101/` | validation 25,250 张 | 帮助检查 |
| [nateraw_vit-age-classifier](models/nateraw_vit-age-classifier/README.md) | `ngc25.06-v1` | `dataset/FairFace/val.pt` | validation 10,954 张 | `--limit` |
| [nvidia_MambaVision-L3-512-21K](models/nvidia_MambaVision-L3-512-21K/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [Organika_sdxl-detector](models/Organika_sdxl-detector/README.md) | `ngc25.06-v1` | `dataset/CIFAKE/test-00000-of-00001.parquet` | test 20,000 张 | 帮助检查 |
| [rizvandwiki_gender-classification](models/rizvandwiki_gender-classification/README.md) | `ngc25.06-v1` | `dataset/FairFace/val.pt` | validation 10,954 张 | 帮助检查 |
| [timm_mobilenetv3_small_100.lamb_in1k](models/timm_mobilenetv3_small_100.lamb_in1k/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [timm_resnet50.a1_in1k](models/timm_resnet50.a1_in1k/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [trpakov_vit-face-expression](models/trpakov_vit-face-expression/README.md) | `ngc25.06-v1` | `dataset/FER2013/fer2013.csv` | PrivateTest 3,589 张 | `--limit` |
| [umm-maybe_AI-image-detector](models/umm-maybe_AI-image-detector/README.md) | `ngc25.06-v1` | `dataset/CIFAKE/test-00000-of-00001.parquet` | test 20,000 张 | 帮助检查 |
| [vit-base-patch16-224](models/vit-base-patch16-224/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [vit-base-patch16-384](models/vit-base-patch16-384/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [vit-base-patch32-384](models/vit-base-patch32-384/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [vit-large-patch16-224](models/vit-large-patch16-224/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |
| [vit-large-patch16-384](models/vit-large-patch16-384/README.md) | `ngc25.06-v1` | `dataset/imagenet-1k/` | 验证集 50,000 张 | `--limit` |

</details>
