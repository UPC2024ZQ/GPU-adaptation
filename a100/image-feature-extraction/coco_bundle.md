# COCO 特征比较输入包

使用 `coco_val_bundle_1000` 的模型以 COCO 2017 验证集中的固定 1,000 张原图衡量跨设备特征差异。固定样本覆盖多种场景，同时控制两端完整特征的保存和传输量。选样索引由本项目发布，两端使用同一个生成包。COCO 官方验证集包含 5,000 张图。[COCO 官方下载说明](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm)

下载 `val2017.zip`。从 `a100/` 运行下列命令即可生成默认位置的输入包，准备脚本只用到 Python 标准库。

```bash
python image-feature-extraction/prepare_coco_bundle.py \
  --archive /path/to/val2017.zip \
  --output dataset/coco_val_bundle_1000
```

脚本按图名从压缩包读取原始 JPEG 字节，逐图验证内容的 SHA-256，再写入 `images/` 和 `input_manifest.jsonl`。输出目录需是新目录。模型默认读取这个数据包，也可用 `--bundle` 指定其实际位置。
