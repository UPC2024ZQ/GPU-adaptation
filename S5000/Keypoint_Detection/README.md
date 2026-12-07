# S5000 关键点检测

在项目根目录使用 Bash。验收机需要 MTT S5000、兼容 MUSA SDK 5.2 的驱动、Docker 和 MT Container Toolkit。准备模型的 `weights/`、对应数据集和离线镜像。将统一镜像包s5000-keypoint-1.0.tar.gz及其s5000-keypoint-1.0.tar.gz.sha256 校验文件放在 Keypoint_Detection/zhangqiao/environment/
## 1. 导入镜像

```bash
PROJECT="$(pwd -P)"
IMAGE_DIR="$PROJECT/Keypoint_Detection/zhangqiao/environment"
IMAGE_ARCHIVE=s5000-keypoint-1.0.tar.gz
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  DOCKER=(sudo docker)
fi
(
  cd "$IMAGE_DIR" &&
  sha256sum -c "$IMAGE_ARCHIVE.sha256" &&
  "${DOCKER[@]}" image load -i "$IMAGE_ARCHIVE"
)
```

统一镜像为 `zhangqiao-keypoint-s5000:1.0`，已导入时可直接进入下一步。

## 2. 小样本推理

下例使用 ViTPose Base Simple。用 `mthreads-gmi` 查看空闲物理 GPU。人体姿态模型传入 `dataset/coco2017`，图像特征匹配模型传入 `dataset/hpatches-sequences-release`。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Keypoint_Detection/zhangqiao/models/usyd-community_vitpose-base-simple"
DATASET="$PROJECT/dataset/coco2017"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET" "$GPU" smoke
```

## 3. 全量推理与评测

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET" "$GPU" full
```

脚本在推理完成后调用公共 `Keypoint_Detection/evaluate.py`，并将结果写入所选模型的 `result/`。人体姿态查看 OKS AP 和前向 ms/人，特征匹配查看单应性 AUC@5 px 和前向 ms/对。评分文件为 `metrics.json` 和 `evaluation_summary.json`。

<details>
<summary>模型索引与评测口径</summary>

| 模型 | 任务 | 数据集 | 全量范围 | 原有 S5000 结果 |
|---|---|---|---|---|
| [ETH-CVG_lightglue_disk](zhangqiao/models/ETH-CVG_lightglue_disk/README.md) | 图像特征匹配 | `hpatches-sequences-release` | 108 序列 / 540 对 | [评测指标](zhangqiao/models/ETH-CVG_lightglue_disk/result/run_001/metrics.json) |
| [ETH-CVG_lightglue_superpoint](zhangqiao/models/ETH-CVG_lightglue_superpoint/README.md) | 图像特征匹配 | `hpatches-sequences-release` | 108 序列 / 540 对 | [评测指标](zhangqiao/models/ETH-CVG_lightglue_superpoint/result/run_001/metrics.json) |
| [magic-leap-community_superpoint](zhangqiao/models/magic-leap-community_superpoint/README.md) | 图像特征匹配 | `hpatches-sequences-release` | 108 序列 / 540 对 | [评测指标](zhangqiao/models/magic-leap-community_superpoint/result/run_001/metrics.json) |
| [qualcomm_LiteHRNet](zhangqiao/models/qualcomm_LiteHRNet/README.md) | 人体姿态估计 | `coco2017` | 5,000 图 / 6,352 人 · 17 点 | [评测指标](zhangqiao/models/qualcomm_LiteHRNet/result/run_001/metrics.json) |
| [qualcomm_MediaPipe-Pose-Estimation](zhangqiao/models/qualcomm_MediaPipe-Pose-Estimation/README.md) | 人体姿态估计 | `coco2017` | 5,000 图 / 6,352 人 · 上半身 13 点 | [评测指标](zhangqiao/models/qualcomm_MediaPipe-Pose-Estimation/result/run_001/metrics.json) |
| [usyd-community_vitpose-base-simple](zhangqiao/models/usyd-community_vitpose-base-simple/README.md) | 人体姿态估计 | `coco2017` | 5,000 图 / 6,352 人 · 17 点 | [评测指标](zhangqiao/models/usyd-community_vitpose-base-simple/result/run_001/metrics.json) |
| [usyd-community_vitpose-plus-base](zhangqiao/models/usyd-community_vitpose-plus-base/README.md) | 人体姿态估计 | `coco2017` | 5,000 图 / 6,352 人 · 17 点 | [评测指标](zhangqiao/models/usyd-community_vitpose-plus-base/result/run_001/metrics.json) |
| [usyd-community_vitpose-plus-huge](zhangqiao/models/usyd-community_vitpose-plus-huge/README.md) | 人体姿态估计 | `coco2017` | 5,000 图 / 6,352 人 · 17 点 | [评测指标](zhangqiao/models/usyd-community_vitpose-plus-huge/result/run_001/metrics.json) |

COCO 使用 GT 人框、单尺度、无翻转和无 pose NMS。MediaPipe 使用上半身 13 点的 OKS 口径。HPatches 使用 108 个既有序列、540 对图像和原单应矩阵协议。

</details>
