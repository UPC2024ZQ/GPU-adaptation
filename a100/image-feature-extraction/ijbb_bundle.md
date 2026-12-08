# IJB-B 特征比较输入

LVFace 使用 IJB-B 的 1,000 张人脸裁剪图比较不同设备的嵌入输出。固定子集限制生成及传输特征的数量。按模型作者的入口获取测试数据，解包后选择 `IJBB/loose_crop/`。 [LVFace 测试数据和模型条款](https://huggingface.co/bytedance-research/LVFace/blob/b12702ab1f5c721748e054a66dc90e1edd1f0724/README.md)

先准备获准使用的本地选样清单，再从 `a100/` 执行。清单采用 JSON Lines，每行包含 `sample_id`、`source_relative_path`、`relative_path` 和 `image_sha256`。其中 `relative_path` 采用 `images/<sample_id>.image`，`source_relative_path` 相对于输入目录。使用双方约定的同一份清单构建评测包。

```bash
python image-feature-extraction/prepare_selected_images.py \
  --source /path/to/ijb/IJBB/loose_crop \
  --selection /path/to/authorized/ijbb_selection.jsonl \
  --output dataset/LVdataset/ijbb_bundle_1000
```

脚本校验逐图哈希并保存参考索引。两端使用同一个包。验收采用相同图片嵌入的余弦相似度和误差。
