# CRC-VAL-HE-7K 特征比较输入包

使用 `crc_val_he_7k_bundle` 的模型取 CRC-VAL-HE-7K 验证集中的 1,000 张组织病理图像。固定子集限制两端特征生成、保存和传输的规模。按同一份索引从发布方的验证图像重建，两端使用同一个包。 [Zenodo 数据发布](https://zenodo.org/records/1214456) · [固定选样索引](data/crc_validation_selection.jsonl)

解压发布页的 `CRC-VAL-HE-7K.zip`。从 `a100/` 执行，`--source` 指向直接包含 `ADI/`、`BACK/` 等类别子目录的解压路径。

```bash
python image-feature-extraction/prepare_selected_images.py \
  --source /path/to/CRC-VAL-HE-7K \
  --selection /path/to/authorized/crc_validation_selection.jsonl \
  --output dataset/crc_val_he_7k_bundle
```

脚本逐图验证原始 TIFF 的 SHA-256，生成 `images/` 和 `input_manifest.jsonl`。模型支持使用 `--bundle` 指定生成目录。
