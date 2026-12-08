# A100 图像分类模型

[任务页](../README.md) · [环境解包](environment/README.md)

在 Linux x86_64 的 A100 容器中，按模型页设置 PROJECT_ROOT、DATA_ROOT 和结果路径。首次运行按[环境解包说明](environment/README.md)部署对应环境。

从下表打开模型，核对权重和数据集，激活对应环境后执行模型 README 的推理、评分命令。

公共评分器 `evaluate.py` 的相对 `--run-dir` 与 `--bundle` 以分类任务目录的上一级为基准。两个 CheXpert 专用评分器的相对路径以当前工作目录为基准。模型说明使用绝对结果路径，可从任意挂载位置运行评分。

| 模型 | 环境 |
| --- | --- |
| [DunnBC22/vit-base-patch16-224-in21k_vegetables_clf](models/DunnBC22--vit-base-patch16-224-in21k_vegetables_clf/README.md) | `g01-classification` |
| [ProjectPersonal/GenderClassifier](models/ProjectPersonal--GenderClassifier/README.md) | `g01-classification` |
| [SeyedAli/Remote-Sensing-UAV-image-classification](models/SeyedAli--Remote-Sensing-UAV-image-classification/README.md) | `g01-classification` |
| [Sumsub/Sumsub-ffs-synthetic-1.0_mj_5](models/Sumsub--Sumsub-ffs-synthetic-1.0_mj_5/README.md) | `g01-classification` |
| [Sumsub/Sumsub-ffs-synthetic-1.0_sd_200](models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/README.md) | `g01-classification` |
| [aspis/swin-finetuned-food101](models/aspis--swin-finetuned-food101/README.md) | `g01-classification` |
| [codewithdark/vit-chest-xray](models/codewithdark--vit-chest-xray/README.md) | `g01-classification` |
| [dima806/bird_species_image_detection](models/dima806--bird_species_image_detection/README.md) | `g01-classification` |
| [dima806/chest_xray_pneumonia_detection](models/dima806--chest_xray_pneumonia_detection/README.md) | `g01-classification` |
| [dima806/clothes_image_detection](models/dima806--clothes_image_detection/README.md) | `g01-classification` |
| [dima806/face_obstruction_image_detection](models/dima806--face_obstruction_image_detection/README.md) | `g01-classification` |
| [dima806/fairface_gender_image_detection](models/dima806--fairface_gender_image_detection/README.md) | `g01-classification` |
| [dima806/fruit_100_types_image_detection](models/dima806--fruit_100_types_image_detection/README.md) | `g01-classification` |
| [dima806/hair_type_image_detection](models/dima806--hair_type_image_detection/README.md) | `g01-classification` |
| [edadaltocg/resnet18_cifar100](models/edadaltocg--resnet18_cifar100/README.md) | `g01-classification` |
| [eslamxm/vit-base-food101](models/eslamxm--vit-base-food101/README.md) | `g01-classification` |
| [espejelomar/fastai-pet-breeds-classification](models/espejelomar--fastai-pet-breeds-classification/README.md) | `g01-classification` |
| [facebook/convnext-base-384-22k-1k](models/facebook--convnext-base-384-22k-1k/README.md) | `g01-classification` |
| [facebook/convnext-small-224](models/facebook--convnext-small-224/README.md) | `g01-classification` |
| [facebook/convnext-xlarge-384-22k-1k](models/facebook--convnext-xlarge-384-22k-1k/README.md) | `g01-classification` |
| [facebook/convnextv2-base-1k-224](models/facebook--convnextv2-base-1k-224/README.md) | `g01-classification` |
| [facebook/convnextv2-huge-22k-384](models/facebook--convnextv2-huge-22k-384/README.md) | `g01-classification` |
| [facebook/convnextv2-large-22k-384](models/facebook--convnextv2-large-22k-384/README.md) | `g01-classification` |
| [facebook/convnextv2-tiny-22k-224](models/facebook--convnextv2-tiny-22k-224/README.md) | `g01-classification` |
| [facebook/convnextv2-tiny-22k-384](models/facebook--convnextv2-tiny-22k-384/README.md) | `g01-classification` |
| [facebook/data2vec-vision-large-ft1k](models/facebook--data2vec-vision-large-ft1k/README.md) | `g01-classification` |
| [facebook/levit-128S](models/facebook--levit-128S/README.md) | `g01-classification` |
| [gianlab/swin-tiny-patch4-window7-224-finetuned-plantdisease](models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/README.md) | `g01-classification` |
| [google/bit-50](models/google--bit-50/README.md) | `g01-classification` |
| [google/efficientnet-b2](models/google--efficientnet-b2/README.md) | `g01-classification` |
| [google/mobilenet_v2_1.4_224](models/google--mobilenet_v2_1.4_224/README.md) | `g01-classification` |
| [histai/SPIDER-breast-model](models/histai--SPIDER-breast-model/README.md) | `g01-classification` |
| [histai/SPIDER-skin-model](models/histai--SPIDER-skin-model/README.md) | `g01-classification` |
| [histai/SPIDER-thorax-model](models/histai--SPIDER-thorax-model/README.md) | `g01-classification` |
| [itsomk/chexpert-densenet121](models/itsomk--chexpert-densenet121/README.md) | `g01-classification` |
| [jazzmacedo/fruits-and-vegetables-detector-36](models/jazzmacedo--fruits-and-vegetables-detector-36/README.md) | `g01-classification` |
| [keremberke/yolov8m-chest-xray-classification](models/keremberke--yolov8m-chest-xray-classification/README.md) | `a100-yolo-classification` |
| [microsoft/beit-base-patch16-384](models/microsoft--beit-base-patch16-384/README.md) | `g01-classification` |
| [microsoft/swin-large-patch4-window12-384](models/microsoft--swin-large-patch4-window12-384/README.md) | `g01-classification` |
| [microsoft/swinv2-base-patch4-window12-192-22k](models/microsoft--swinv2-base-patch4-window12-192-22k/README.md) | `g01-classification` |
| [microsoft/swinv2-large-patch4-window12to16-192to256-22kto1k-ft](models/microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft/README.md) | `g01-classification` |
| [microsoft/swinv2-large-patch4-window12to24-192to384-22kto1k-ft](models/microsoft--swinv2-large-patch4-window12to24-192to384-22kto1k-ft/README.md) | `g01-classification` |
| [mobiuslabsgmbh/CLIP-ViT-H-14-laion2B-2bit_g16_s128-HQQ](models/mobiuslabsgmbh--CLIP-ViT-H-14-laion2B-2bit_g16_s128-HQQ/README.md) | `clip-hqq-a100-py311` |
| [nateraw/vit-base-food101](models/nateraw--vit-base-food101/README.md) | `g01-classification` |
| [naver-ai/rdnet_tiny.nv_in1k](models/naver-ai--rdnet_tiny.nv_in1k/README.md) | `g01-classification` |
| [nickmuchi/vit-base-xray-pneumonia](models/nickmuchi--vit-base-xray-pneumonia/README.md) | `g01-classification` |
| [nvidia/MambaVision-L-1K](models/nvidia--MambaVision-L-1K/README.md) | `mamba2` |
| [nvidia/MambaVision-L-21K](models/nvidia--MambaVision-L-21K/README.md) | `mamba2` |
| [nvidia/mit-b1](models/nvidia--mit-b1/README.md) | `g01-classification` |
| [prithivMLmods/Age-Classification-SigLIP2](models/prithivMLmods--Age-Classification-SigLIP2/README.md) | `g01-classification` |
| [prithivMLmods/Fire-Detection-Siglip2](models/prithivMLmods--Fire-Detection-Siglip2/README.md) | `g01-classification` |
| [syntheticbot/clip-face-expression](models/syntheticbot--clip-face-expression/README.md) | `g01-classification` |
| [timm/convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384](models/timm--convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384/README.md) | `g01-classification` |
| [timm/convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320](models/timm--convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320/README.md) | `g01-classification` |
| [timm/convnext_xxlarge.clip_laion2b_soup_ft_in1k](models/timm--convnext_xxlarge.clip_laion2b_soup_ft_in1k/README.md) | `g01-classification` |
| [timm/convnextv2_nano.fcmae_ft_in22k_in1k](models/timm--convnextv2_nano.fcmae_ft_in22k_in1k/README.md) | `g01-classification` |
| [timm/convnextv2_tiny.fcmae_ft_in22k_in1k_384](models/timm--convnextv2_tiny.fcmae_ft_in22k_in1k_384/README.md) | `g01-classification` |
| [timm/efficientformer_l1.snap_dist_in1k](models/timm--efficientformer_l1.snap_dist_in1k/README.md) | `g01-classification` |
| [timm/efficientnet_b3.ra2_in1k](models/timm--efficientnet_b3.ra2_in1k/README.md) | `g01-classification` |
| [timm/efficientvit_b0.r224_in1k](models/timm--efficientvit_b0.r224_in1k/README.md) | `g01-classification` |
| [timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k](models/timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k/README.md) | `g01-classification` |
| [timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k](models/timm--eva02_tiny_patch14_336.mim_in22k_ft_in1k/README.md) | `g01-classification` |
| [timm/maxvit_xlarge_tf_512.in21k_ft_in1k](models/timm--maxvit_xlarge_tf_512.in21k_ft_in1k/README.md) | `g01-classification` |
| [timm/mobilenetv2_100.ra_in1k](models/timm--mobilenetv2_100.ra_in1k/README.md) | `g01-classification` |
| [timm/mobilenetv4_conv_small_050.e3000_r224_in1k](models/timm--mobilenetv4_conv_small_050.e3000_r224_in1k/README.md) | `g01-classification` |
| [timm/mobilenetv4_hybrid_large.ix_e600_r384_in1k](models/timm--mobilenetv4_hybrid_large.ix_e600_r384_in1k/README.md) | `g01-classification` |
| [timm/tf_efficientnetv2_m.in21k_ft_in1k](models/timm--tf_efficientnetv2_m.in21k_ft_in1k/README.md) | `g01-classification` |
| [timm/tf_efficientnetv2_xl.in21k_ft_in1k](models/timm--tf_efficientnetv2_xl.in21k_ft_in1k/README.md) | `g01-classification` |
| [timm/vit_base_patch16_clip_384.laion2b_ft_in12k_in1k](models/timm--vit_base_patch16_clip_384.laion2b_ft_in12k_in1k/README.md) | `g01-classification` |
| [timm/vit_base_patch16_clip_384.laion2b_ft_in1k](models/timm--vit_base_patch16_clip_384.laion2b_ft_in1k/README.md) | `g01-classification` |
| [timm/vit_base_patch32_clip_448.laion2b_ft_in12k_in1k](models/timm--vit_base_patch32_clip_448.laion2b_ft_in12k_in1k/README.md) | `g01-classification` |
| [timm/vit_base_patch8_224.augreg2_in21k_ft_in1k](models/timm--vit_base_patch8_224.augreg2_in21k_ft_in1k/README.md) | `g01-classification` |
| [timm/vit_base_r50_s16_384.orig_in21k_ft_in1k](models/timm--vit_base_r50_s16_384.orig_in21k_ft_in1k/README.md) | `g01-classification` |
| [timm/vit_small_patch16_224.augreg_in21k_ft_in1k](models/timm--vit_small_patch16_224.augreg_in21k_ft_in1k/README.md) | `g01-classification` |
| [timm/vit_tiny_patch16_224.augreg_in21k](models/timm--vit_tiny_patch16_224.augreg_in21k/README.md) | `g01-classification` |
| [timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k](models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/README.md) | `g01-classification` |
| [wargoninnovation/wargon-clothing-classifier](models/wargoninnovation--wargon-clothing-classifier/README.md) | `g01-classification` |
