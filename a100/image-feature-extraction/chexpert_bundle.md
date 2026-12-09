# CheXpert 特征比较输入包

RAD-DINO 模型使用 CheXpert-v1.0-small 的完整 validation 数据进行跨设备特征比较。输入包包含 `valid.csv` 指向的 234 张原始影像。模型推理阶段再执行缩放与归一化。按发布方的条款获取并解压数据。 [Stanford CheXpert 数据页](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays)

从 `a100/` 运行下列命令。`--source` 指向同时包含 `valid.csv` 和 `valid/` 的解压目录。

```bash
python image-feature-extraction/prepare_chexpert_bundle.py \
  --source /path/to/CheXpert-v1.0-small \
  --output dataset/rad_dino_chexpert_valid_bundle
```

脚本原样复制验证集文件，从官方 CSV 生成输入清单，并核对清单与参考评测的 SHA-256。两端使用同一个生成包。模型的 `--bundle` 参数可以指定其他位置。
