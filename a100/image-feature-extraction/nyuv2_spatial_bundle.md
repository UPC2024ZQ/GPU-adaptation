# NYUv2 特征比较输入包

PE-Spatial-G14-448 使用来自 NYUv2 的 1,000 张 PNG 比较不同设备的特征输出。固定输入包含 train 和 test 中的原始 RGB、depth 和 filled 文件，覆盖多类输入，同时限制特征存储和传输量。选样范围由项目的固定清单给出。[样本选择索引](data/nyuv2_spatial_selection.jsonl)

下载并解包 `nyu_labeled_extracted.tar`。从 `a100/` 执行，`--source` 指向同时包含 `train/` 和 `test/` 的解压目录。 [Marigold NYUv2 发布归档](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/nyuv2/)

```bash
python image-feature-extraction/prepare_selected_images.py \
  --source /path/to/nyu_labeled_extracted \
  --selection image-feature-extraction/data/nyuv2_spatial_selection.jsonl \
  --output dataset/NYUv2_bundle_1000
```

脚本按选样清单逐项验证原始 PNG 的哈希，生成 `input_manifest.jsonl` 和 `images/`。在两端使用同一个包，也可以通过模型的 `--bundle` 指定生成目录。指标衡量跨设备特征一致性。深度估计任务的 NYUv2 test 真值评分另见[深度数据准备](../depth-estimation/nyuv2.md)。
