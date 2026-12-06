# S5000 零样本图像分类

在项目根目录使用 Bash。准备模型的 `weights/`、对应数据集及 MTT S5000 的 MUSA 5.2 驱动、Docker 和 MT Container Toolkit。交付代码应保留 `Zero-shot-classification/zhangqiao/` 下的共享源码、索引和运行依赖。

## 1. 导入镜像

```bash
PROJECT="$(pwd -P)"
IMAGE_DIR="$PROJECT/Zero-shot-classification/zhangqiao/environment"
IMAGE_ARCHIVE=s5000-classification-unified-1.0.tar.gz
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

镜像为 `zhangqiao-classification-s5000-unified:1.0`。已导入时可直接进行下一步。

## 2. 小样本推理

以 MobileCLIP-S2 为例。更换模型时修改 `MODEL_DIR`，根据模型索引准备所需数据子目录。`DATASET_ROOT` 指向项目的共享数据根目录。用 `mthreads-gmi` 确认物理卡空闲。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Zero-shot-classification/zhangqiao/models/apple__MobileCLIP-S2-OpenCLIP"
DATASET_ROOT="$PROJECT/dataset"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" smoke
```

## 3. 全量推理与评测

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" full
```

启动脚本通过公共 `Zero-shot-classification/evaluate.py` 调用对应模型的评分流程。每次运行在模型的 `result/` 下创建独立目录，精度见 `metrics.json`，前向耗时见 `forward_timing.json` 或 `inference_summary.json`。

<details>
<summary>模型与数据集索引</summary>

| 模型 | S5000 全量评测数据 | `dataset/` 下的目录 | 样本数 | 历史 S5000 结果 |
|---|---|---|---:|---|
| [apple__MobileCLIP-S2-OpenCLIP](zhangqiao/models/apple__MobileCLIP-S2-OpenCLIP/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/apple__MobileCLIP-S2-OpenCLIP/result/run_001/metrics.json) |
| [BAAI__AltCLIP](zhangqiao/models/BAAI__AltCLIP/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/BAAI__AltCLIP/result/run_001/metrics.json) |
| [Bingsu__clip-vit-large-patch14-ko](zhangqiao/models/Bingsu__clip-vit-large-patch14-ko/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/Bingsu__clip-vit-large-patch14-ko/result/run_001/metrics.json) |
| [facebook__metaclip-2-worldwide-huge-quickgelu](zhangqiao/models/facebook__metaclip-2-worldwide-huge-quickgelu/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/facebook__metaclip-2-worldwide-huge-quickgelu/result/run_001/metrics.json) |
| [facebook__metaclip-b32-400m](zhangqiao/models/facebook__metaclip-b32-400m/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/facebook__metaclip-b32-400m/result/run_002/metrics.json) |
| [facebook__metaclip-h14-fullcc2.5b](zhangqiao/models/facebook__metaclip-h14-fullcc2.5b/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/facebook__metaclip-h14-fullcc2.5b/result/run_001/metrics.json) |
| [facebook__PE-Core-G14-448](zhangqiao/models/facebook__PE-Core-G14-448/README.md) | ImageNet-A test | `imagenet-a` | 7,500 | [指标](zhangqiao/models/facebook__PE-Core-G14-448/result/run_001/metrics.json) |
| [facebook__PE-Core-L14-336](zhangqiao/models/facebook__PE-Core-L14-336/README.md) | ImageNet-A test | `imagenet-a` | 7,500 | [指标](zhangqiao/models/facebook__PE-Core-L14-336/result/run_001/metrics.json) |
| [flaviagiammarino__pubmed-clip-vit-base-patch32](zhangqiao/models/flaviagiammarino__pubmed-clip-vit-base-patch32/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/flaviagiammarino__pubmed-clip-vit-base-patch32/result/run_001/metrics.json) |
| [flax-community__clip-rsicd-v2](zhangqiao/models/flax-community__clip-rsicd-v2/README.md) | RSICD 有标签测试子集 | `rsicd` | 1,027 | [指标](zhangqiao/models/flax-community__clip-rsicd-v2/result/run_001/metrics.json) |
| [geolocal__StreetCLIP](zhangqiao/models/geolocal__StreetCLIP/README.md) | Country211 · MMEB test | `country211` | 1,000 | [指标](zhangqiao/models/geolocal__StreetCLIP/result/run_001/metrics.json) |
| [google__medsiglip-448](zhangqiao/models/google__medsiglip-448/README.md) | PatchCamelyon test | `pcam_test` | 32,768 | [指标](zhangqiao/models/google__medsiglip-448/result/run_002/metrics.json) |
| [google__siglip-base-patch16-224](zhangqiao/models/google__siglip-base-patch16-224/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-base-patch16-224/result/run_002/metrics.json) |
| [google__siglip-base-patch16-256-multilingual](zhangqiao/models/google__siglip-base-patch16-256-multilingual/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-base-patch16-256-multilingual/result/run_002/metrics.json) |
| [google__siglip-base-patch16-512](zhangqiao/models/google__siglip-base-patch16-512/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-base-patch16-512/result/run_002/metrics.json) |
| [google__siglip-so400m-patch14-224](zhangqiao/models/google__siglip-so400m-patch14-224/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-so400m-patch14-224/result/run_001/metrics.json) |
| [google__siglip-so400m-patch14-384](zhangqiao/models/google__siglip-so400m-patch14-384/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-so400m-patch14-384/result/run_001/metrics.json) |
| [google__siglip-so400m-patch16-256-i18n](zhangqiao/models/google__siglip-so400m-patch16-256-i18n/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-so400m-patch16-256-i18n/result/run_001/metrics.json) |
| [google__siglip2-base-patch16-224](zhangqiao/models/google__siglip2-base-patch16-224/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-base-patch16-224/result/run_001/metrics.json) |
| [google__siglip2-base-patch16-512](zhangqiao/models/google__siglip2-base-patch16-512/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-base-patch16-512/result/run_001/metrics.json) |
| [google__siglip2-base-patch16-naflex](zhangqiao/models/google__siglip2-base-patch16-naflex/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-base-patch16-naflex/result/run_001/metrics.json) |
| [google__siglip2-base-patch32-256](zhangqiao/models/google__siglip2-base-patch32-256/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-base-patch32-256/result/run_001/metrics.json) |
| [google__siglip2-giant-opt-patch16-384](zhangqiao/models/google__siglip2-giant-opt-patch16-384/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-giant-opt-patch16-384/result/run_001/metrics.json) |
| [google__siglip2-large-patch16-512](zhangqiao/models/google__siglip2-large-patch16-512/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-large-patch16-512/result/run_001/metrics.json) |
| [google__siglip2-so400m-patch14-384](zhangqiao/models/google__siglip2-so400m-patch14-384/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-so400m-patch14-384/result/run_001/metrics.json) |
| [google__siglip2-so400m-patch16-512](zhangqiao/models/google__siglip2-so400m-patch16-512/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-so400m-patch16-512/result/run_001/metrics.json) |
| [google__siglip2-so400m-patch16-naflex](zhangqiao/models/google__siglip2-so400m-patch16-naflex/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-so400m-patch16-naflex/result/run_001/metrics.json) |
| [google__tipsv2-b14](zhangqiao/models/google__tipsv2-b14/README.md) | ImageNet-1K validation · 训练集参考向量 20-NN | `imagenet-1k/tipsv2_reference 及同级数据` | 50,000 | [指标](zhangqiao/models/google__tipsv2-b14/result/run_001/metrics.json) |
| [google__tipsv2-g14](zhangqiao/models/google__tipsv2-g14/README.md) | ImageNet-1K validation · 训练集参考向量 20-NN | `imagenet-1k/tipsv2_reference 及同级数据` | 50,000 | [指标](zhangqiao/models/google__tipsv2-g14/result/run_001/metrics.json) |
| [google__tipsv2-l14](zhangqiao/models/google__tipsv2-l14/README.md) | ImageNet-1K validation · 训练集参考向量 20-NN | `imagenet-1k/tipsv2_reference 及同级数据` | 50,000 | [指标](zhangqiao/models/google__tipsv2-l14/result/run_001/metrics.json) |
| [HuggingFaceM4__siglip-so400m-14-980-flash-attn2-navit](zhangqiao/models/HuggingFaceM4__siglip-so400m-14-980-flash-attn2-navit/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/HuggingFaceM4__siglip-so400m-14-980-flash-attn2-navit/result/run_001/metrics.json) |
| [imageomics__bioclip](zhangqiao/models/imageomics__bioclip/README.md) | Meta-Album 七个子集 | `bioclip_meta_album` | 16,200 | [指标](zhangqiao/models/imageomics__bioclip/result/run_001/metrics.json) |
| [imageomics__bioclip-2](zhangqiao/models/imageomics__bioclip-2/README.md) | Meta-Album 七个子集 | `bioclip_meta_album` | 16,200 | [指标](zhangqiao/models/imageomics__bioclip-2/result/run_001/metrics.json) |
| [intfloat__mmE5-mllama-11b-instruct](zhangqiao/models/intfloat__mmE5-mllama-11b-instruct/README.md) | Country211 · MMEB test | `country211` | 1,000 | [指标](zhangqiao/models/intfloat__mmE5-mllama-11b-instruct/result/run_001/metrics.json) |
| [kakaobrain__align-base](zhangqiao/models/kakaobrain__align-base/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/kakaobrain__align-base/result/run_001/metrics.json) |
| [laion__CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup](zhangqiao/models/laion__CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/result/run_001/metrics.json) |
| [laion__CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup](zhangqiao/models/laion__CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup/result/run_001/metrics.json) |
| [laion__CLIP-ViT-B-16-laion2B-s34B-b88K](zhangqiao/models/laion__CLIP-ViT-B-16-laion2B-s34B-b88K/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-B-16-laion2B-s34B-b88K/result/run_001/metrics.json) |
| [laion__CLIP-ViT-B-32-laion2B-s34B-b79K](zhangqiao/models/laion__CLIP-ViT-B-32-laion2B-s34B-b79K/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-B-32-laion2B-s34B-b79K/result/run_001/metrics.json) |
| [laion__CLIP-ViT-bigG-14-laion2B-39B-b160k](zhangqiao/models/laion__CLIP-ViT-bigG-14-laion2B-39B-b160k/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-bigG-14-laion2B-39B-b160k/result/run_001/metrics.json) |
| [laion__CLIP-ViT-g-14-laion2B-s34B-b88K](zhangqiao/models/laion__CLIP-ViT-g-14-laion2B-s34B-b88K/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-g-14-laion2B-s34B-b88K/result/run_001/metrics.json) |
| [laion__CLIP-ViT-H-14-laion2B-s32B-b79K](zhangqiao/models/laion__CLIP-ViT-H-14-laion2B-s32B-b79K/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-H-14-laion2B-s32B-b79K/result/run_001/metrics.json) |
| [laion__CLIP-ViT-L-14-DataComp.XL-s13B-b90K](zhangqiao/models/laion__CLIP-ViT-L-14-DataComp.XL-s13B-b90K/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-L-14-DataComp.XL-s13B-b90K/result/run_001/metrics.json) |
| [laion__CLIP-ViT-L-14-laion2B-s32B-b82K](zhangqiao/models/laion__CLIP-ViT-L-14-laion2B-s32B-b82K/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-L-14-laion2B-s32B-b82K/result/run_001/metrics.json) |
| [lyua1225__clip-huge-zh-75k-steps-bs4096](zhangqiao/models/lyua1225__clip-huge-zh-75k-steps-bs4096/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/lyua1225__clip-huge-zh-75k-steps-bs4096/result/run_002/metrics.json) |
| [Marqo__marqo-fashionCLIP](zhangqiao/models/Marqo__marqo-fashionCLIP/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/Marqo__marqo-fashionCLIP/result/run_002/metrics.json) |
| [Marqo__marqo-fashionSigLIP](zhangqiao/models/Marqo__marqo-fashionSigLIP/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/Marqo__marqo-fashionSigLIP/result/run_001/metrics.json) |
| [microsoft__BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](zhangqiao/models/microsoft__BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/README.md) | PatchCamelyon test | `pcam_test` | 32,768 | [指标](zhangqiao/models/microsoft__BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/result/run_001/metrics.json) |
| [microsoft__LLM2CLIP-EVA02-L-14-336](zhangqiao/models/microsoft__LLM2CLIP-EVA02-L-14-336/README.md) | ImageNet-1K validation | `imagenet-1k-parquet` | 50,000 | [指标](zhangqiao/models/microsoft__LLM2CLIP-EVA02-L-14-336/result/s5000_full_20261206T043609773730Z/metrics.json) |
| [OFA-Sys__chinese-clip-vit-base-patch16](zhangqiao/models/OFA-Sys__chinese-clip-vit-base-patch16/README.md) | Chinese CLIP 六个测试集 | `chinese_clip_*、voc2007` | 55,353 | [指标](zhangqiao/models/OFA-Sys__chinese-clip-vit-base-patch16/result/run_002/metrics.json) |
| [OFA-Sys__chinese-clip-vit-huge-patch14](zhangqiao/models/OFA-Sys__chinese-clip-vit-huge-patch14/README.md) | Chinese CLIP 六个测试集 | `chinese_clip_*、voc2007` | 55,353 | [指标](zhangqiao/models/OFA-Sys__chinese-clip-vit-huge-patch14/result/run_002/metrics.json) |
| [OFA-Sys__chinese-clip-vit-large-patch14](zhangqiao/models/OFA-Sys__chinese-clip-vit-large-patch14/README.md) | Chinese CLIP 六个测试集 | `chinese_clip_*、voc2007` | 55,353 | [指标](zhangqiao/models/OFA-Sys__chinese-clip-vit-large-patch14/result/run_002/metrics.json) |
| [OFA-Sys__chinese-clip-vit-large-patch14-336px](zhangqiao/models/OFA-Sys__chinese-clip-vit-large-patch14-336px/README.md) | Chinese CLIP 六个测试集 | `chinese_clip_*、voc2007` | 55,353 | [指标](zhangqiao/models/OFA-Sys__chinese-clip-vit-large-patch14-336px/result/run_002/metrics.json) |
| [openai__clip-vit-base-patch16](zhangqiao/models/openai__clip-vit-base-patch16/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/openai__clip-vit-base-patch16/result/run_001/metrics.json) |
| [openai__clip-vit-base-patch32](zhangqiao/models/openai__clip-vit-base-patch32/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/openai__clip-vit-base-patch32/result/run_001/metrics.json) |
| [openai__clip-vit-large-patch14](zhangqiao/models/openai__clip-vit-large-patch14/README.md) | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/openai__clip-vit-large-patch14/result/run_002/metrics.json) |
| [openai__clip-vit-large-patch14-336](zhangqiao/models/openai__clip-vit-large-patch14-336/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/openai__clip-vit-large-patch14-336/result/run_001/metrics.json) |
| [OysterQAQ__DanbooruCLIP](zhangqiao/models/OysterQAQ__DanbooruCLIP/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/OysterQAQ__DanbooruCLIP/result/run_001/metrics.json) |
| [patrickjohncyh__fashion-clip](zhangqiao/models/patrickjohncyh__fashion-clip/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/patrickjohncyh__fashion-clip/result/run_001/metrics.json) |
| [philschmid__clip-zero-shot-image-classification](zhangqiao/models/philschmid__clip-zero-shot-image-classification/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/philschmid__clip-zero-shot-image-classification/result/run_001/metrics.json) |
| [q-future__one-align](zhangqiao/models/q-future__one-align/README.md) | LIVE-Challenge MOS 五分类 | `onealign` | 1,169 | [指标](zhangqiao/models/q-future__one-align/result/s5000_full_20261206T043434813976Z/metrics.json) |
| [qihoo360__fg-clip2-base](zhangqiao/models/qihoo360__fg-clip2-base/README.md) | BoxClass-CN validation | `fgclip_box` | 66,258 | [指标](zhangqiao/models/qihoo360__fg-clip2-base/result/s5000_full_20261206T034923737485Z/metrics.json) |
| [timm__ViT-B-16-SigLIP](zhangqiao/models/timm__ViT-B-16-SigLIP/README.md) | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/timm__ViT-B-16-SigLIP/result/run_001/metrics.json) |
| [timm__ViT-L-16-SigLIP-384](zhangqiao/models/timm__ViT-L-16-SigLIP-384/README.md) | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/timm__ViT-L-16-SigLIP-384/result/run_001/metrics.json) |
| [timm__ViT-SO400M-14-SigLIP](zhangqiao/models/timm__ViT-SO400M-14-SigLIP/README.md) | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/timm__ViT-SO400M-14-SigLIP/result/run_001/metrics.json) |
| [timm__ViT-SO400M-14-SigLIP-384](zhangqiao/models/timm__ViT-SO400M-14-SigLIP-384/README.md) | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/timm__ViT-SO400M-14-SigLIP-384/result/run_001/metrics.json) |
| [UCSC-VLAA__ViT-L-16-HTxt-Recap-CLIP](zhangqiao/models/UCSC-VLAA__ViT-L-16-HTxt-Recap-CLIP/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/UCSC-VLAA__ViT-L-16-HTxt-Recap-CLIP/result/run_001/metrics.json) |
| [vinid__plip](zhangqiao/models/vinid__plip/README.md) | Kather CRC 验证集 | `kather_crc_val_he_7k` | 7,180 | [指标](zhangqiao/models/vinid__plip/result/run_003/metrics.json) |
| [wisdomik__QuiltNet-B-32](zhangqiao/models/wisdomik__QuiltNet-B-32/README.md) | PatchCamelyon test | `pcam_test` | 32,768 | [指标](zhangqiao/models/wisdomik__QuiltNet-B-32/result/run_002/metrics.json) |
| [woweenie__open-clip-vit-h-nsfw-finetune](zhangqiao/models/woweenie__open-clip-vit-h-nsfw-finetune/README.md) | Cashbox NSFW v6 | `nsfw_cashbox_v6` | 40,928 | [指标](zhangqiao/models/woweenie__open-clip-vit-h-nsfw-finetune/result/run_001/metrics.json) |
| [yuvalkirstain__PickScore_v1](zhangqiao/models/yuvalkirstain__PickScore_v1/README.md) | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/yuvalkirstain__PickScore_v1/result/run_002/metrics.json) |
| [zer0int__CLIP-GmP-ViT-L-14](zhangqiao/models/zer0int__CLIP-GmP-ViT-L-14/README.md) | ObjectNet-MVT 50 类诊断集 | `objectnet_mvt/extracted/data_release_2023` | 4,771 | [指标](zhangqiao/models/zer0int__CLIP-GmP-ViT-L-14/result/run_001/metrics.json) |
| [zer0int__CLIP-SAE-ViT-L-14](zhangqiao/models/zer0int__CLIP-SAE-ViT-L-14/README.md) | ObjectNet-MVT 50 类诊断集 | `objectnet_mvt/extracted/data_release_2023` | 4,771 | [指标](zhangqiao/models/zer0int__CLIP-SAE-ViT-L-14/result/run_001/metrics.json) |
| [zer0int__LongCLIP-GmP-ViT-L-14](zhangqiao/models/zer0int__LongCLIP-GmP-ViT-L-14/README.md) | ObjectNet-MVT 50 类诊断集 | `objectnet_mvt/extracted/data_release_2023` | 4,771 | [指标](zhangqiao/models/zer0int__LongCLIP-GmP-ViT-L-14/result/run_001/metrics.json) |
| [zer0int__LongCLIP-SAE-ViT-L-14](zhangqiao/models/zer0int__LongCLIP-SAE-ViT-L-14/README.md) | ObjectNet-MVT 50 类诊断集 | `objectnet_mvt/extracted/data_release_2023` | 4,771 | [指标](zhangqiao/models/zer0int__LongCLIP-SAE-ViT-L-14/result/run_001/metrics.json) |

</details>
