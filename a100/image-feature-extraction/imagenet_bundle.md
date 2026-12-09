# 复建 ImageNet-1K 特征评测输入包

本项目用 ImageNet-1K validation 的 1,000 张固定样本做跨设备输出比较。每类一张，覆盖全部类别，同时控制特征推理、写盘和传输开销。对比两端时使用同一输入包。

先登录 Hugging Face 并接受 ILSVRC 数据访问条款。下载修订 `49e2ee26f3810fb5a7536bbf732a7b07389a47b5` 下的 14 个 validation Parquet 分片。 [ILSVRC 数据页](https://huggingface.co/datasets/ILSVRC/imagenet-1k)

```bash
hf download ILSVRC/imagenet-1k --repo-type dataset \
  --revision 49e2ee26f3810fb5a7536bbf732a7b07389a47b5 \
  --include "data/validation-*.parquet" --local-dir /path/to/imagenet
```

脚本读取仓库提供的选样索引，按分片和行号提取原始编码字节，并检查标签和逐图 SHA-256。

在 `a100/image-feature-extraction` 目录运行。输入目录应直接包含 `validation-00000-of-00014.parquet` 等文件。准备脚本可在独立 Python 3.10 或 3.11 环境中执行。若该环境没有 PyArrow，先运行 `python -m pip install pyarrow==25.0.1`。

```bash
python prepare_imagenet_bundle.py \
  --shards /path/to/imagenet/data \
  --manifest imagenet_validation_selection.jsonl \
  --output /path/to/new/imagenet_1k_feature_bundle_1000
```

将生成的目录传给模型推理命令的 `--bundle`。目录包含原始图片和 `input_manifest.jsonl`，请整体用于两端推理。
