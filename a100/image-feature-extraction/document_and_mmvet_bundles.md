# 文档和多模态特征比较输入

## DocVQA

文档视觉特征比较使用 DocVQA validation 的 1,000 条固定图像输入。不同问题可以对应同一张图，因此保留每条记录自己的样本 ID。固定输入控制两端生成和传输特征的数量。使用下列固定版本的六个 validation Parquet。 [DocVQA 数据发布](https://site.docvqa.org/datasets/docvqa) · [已核对的 Parquet 版本](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e/DocVQA)

在对应模型的 Python 环境中，从 `a100/` 执行。

```bash
hf download lmms-lab-encoder/DocVQA --repo-type dataset \
  --revision 539088ef8a8ada01ac8e2e6d4e372586748a265e \
  --include 'DocVQA/validation-*-of-00006.parquet' --local-dir dataset/docvqa-source
python image-feature-extraction/prepare_docvqa_bundle.py \
  --source dataset/docvqa-source/DocVQA --output dataset/docvqa/docvqa_bundle_1000
```

准备脚本根据问题 ID 和全局行号定位样本，必要时重新保存为 PNG，并验证图像字节与参考清单一致。PE-Lang 默认使用该输出目录。MoonViT 推理时传 `--bundle` 指向同一生成包。MoonViT 原有的 `infovqa_bundle_1000` 目录名对应的参考输入也来自 DocVQA validation。

## MM-Vet

ShareGPT4V 的视觉特征比较使用 MM-Vet v1 的 200 张原图。从发布页下载 `mm-vet.zip` 并解包。 [MM-Vet v1](https://github.com/yuweihao/MM-Vet/releases/tag/v1)

```bash
python image-feature-extraction/prepare_selected_images.py \
  --source /path/to/mm-vet/images \
  --selection image-feature-extraction/data/mmvet_selection.jsonl \
  --output dataset/mm-vet/mmvet_bundle
```

比较使用 `input_manifest.jsonl` 指定的同一批图。验收读取项目特征评分器的相似度和误差指标。
