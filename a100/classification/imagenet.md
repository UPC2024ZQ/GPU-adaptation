# ImageNet-1K 分类评测数据

按 [ImageNet 下载说明](../image-feature-extraction/imagenet_bundle.md) 获取固定修订的 14 个 validation Parquet 分片。分类全量评测使用 **50,000 张**验证图，不做特征评测所用的抽样。

如果模型入口读取 Arrow，在已安装 Hugging Face Datasets 和 PyArrow 的分类环境中，从本任务目录运行以下命令。

```bash
python -B prepare_imagenet.py /path/to/imagenet/data /path/to/imagenet-arrow \
  --cache-dir /path/to/imagenet-cache
```

把新建的 `/path/to/imagenet-arrow` 传给模型的 `--dataset-root`。该目录仅包含这次转换生成的 `validation/` 分片。转换脚本检查验证图和类别数量。模型文档中指定的标签映射仍适用。
