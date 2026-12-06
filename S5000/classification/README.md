# S5000 图像分类

在项目根目录使用 Bash，准备所选模型的 `weights/`、对应数据集和统一镜像包。模型的数据路径及单独运行命令见文末模型索引。

## 1. 导入镜像

使用 `classification/zhangqiao/environment/` 里的离线镜像包。在同一终端依次执行以下步骤。镜像已导入时可跳过第一步。

```bash
PROJECT="$(pwd -P)"
IMAGE_DIR="$PROJECT/classification/zhangqiao/environment"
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

## 2. 小样本推理

用 `mthreads-gmi` 查看空闲 GPU。以下以 ResNet-34 为例，换模型时按模型索引调整目录名和数据路径。

```bash
MODEL_DIR="$PROJECT/classification/zhangqiao/models/microsoft_resnet-34"
DATASET="$PROJECT/dataset/imagenet-1k"
GPU=6
LAUNCHER=run-s5000.sh
bash "$MODEL_DIR/$LAUNCHER" "$DATASET" "$GPU" smoke
```

DeiT-small 使用其模型目录内的 `run-deit-small.sh`。

## 3. 全量推理与评测

```bash
bash "$MODEL_DIR/$LAUNCHER" "$DATASET" "$GPU" full
```

启动脚本会调用公共 `classification/evaluate.py`，并在模型目录的 `result/` 下生成本次运行的 `evaluation_summary.json`。单独运行推理和评测的命令及前向耗时文件见对应模型 README。

<details>
<summary>模型索引与评测协议</summary>

## 模型表

模型名称按目录排序，点击名称查看权重、数据划分、手动运行命令和既有结果。第三列列出模型实际读取的数据目录，第二列是传给启动脚本的相对路径。

| 模型目录 | 传给脚本的数据路径 | 数据集或子目录 |
|---|---|---|
| [Bazaar__cv_solar_panel_defect_detection](zhangqiao/models/Bazaar__cv_solar_panel_defect_detection/README.md) | `dataset` | `elpv/` |
| [Devarshi--Brain_Tumor_Classification](zhangqiao/models/Devarshi--Brain_Tumor_Classification/README.md) | `dataset/Brain-Tumor-Classification/Testing` | `Brain-Tumor-Classification/Testing/` |
| [Dewa__dog_emotion_v3](zhangqiao/models/Dewa__dog_emotion_v3/README.md) | `dataset` | `dewa_dog_emotion/` |
| [EdBianchi_vit-fire-detection](zhangqiao/models/EdBianchi_vit-fire-detection/README.md) | `dataset/SmokeFire` | `SmokeFire/` |
| [Ganesh-KSV__vit-face-recognition-1](zhangqiao/models/Ganesh-KSV__vit-face-recognition-1/README.md) | `dataset` | `kaggle_celebrity_face/` |
| [Illia56_Illia56-Military-Aircraft-Detection](zhangqiao/models/Illia56_Illia56-Military-Aircraft-Detection/README.md) | `dataset/Military-Aircraft-Detection` | `Military-Aircraft-Detection/` |
| [InfoBayAI__resnet18-mri-anatomy-classifier](zhangqiao/models/InfoBayAI__resnet18-mri-anatomy-classifier/README.md) | `dataset` | `infobay_mri/` |
| [JuanMa360__room-classification](zhangqiao/models/JuanMa360__room-classification/README.md) | `dataset` | `indoor_scene/` |
| [OSCF__TrapperAI-v02.2024](zhangqiao/models/OSCF__TrapperAI-v02.2024/README.md) | `dataset` | `animal15/` |
| [Parveshiiii__breast-cancer-detector](zhangqiao/models/Parveshiiii__breast-cancer-detector/README.md) | `dataset` | `breast_external_benchmark/` |
| [RavenOnur--Sign-Language](zhangqiao/models/RavenOnur--Sign-Language/README.md) | `dataset/Sign_Language_MNIST` | `Sign_Language_MNIST/` |
| [ShimaGh__Brain-Tumor-Detection](zhangqiao/models/ShimaGh__Brain-Tumor-Detection/README.md) | `dataset` | `brain_tumor_binary/` |
| [SixAILab__nepa-base-patch14-224-sft](zhangqiao/models/SixAILab__nepa-base-patch14-224-sft/README.md) | `dataset` | `imagenet_1k_val/` |
| [Sumsub__Sumsub-ffs-synthetic-1.0_sd_5](zhangqiao/models/Sumsub__Sumsub-ffs-synthetic-1.0_sd_5/README.md) | `dataset` | `sd_faces/` |
| [Vishaltiwari2019__food_classifier_one](zhangqiao/models/Vishaltiwari2019__food_classifier_one/README.md) | `dataset` | `indian_food/` |
| [aaraki_vit-base-patch16-224-in21k-finetuned-cifar10](zhangqiao/models/aaraki_vit-base-patch16-224-in21k-finetuned-cifar10/README.md) | `dataset/cifar-10-batches-py` | `cifar-10-batches-py/` |
| [amrul-hzz--watermark_detector](zhangqiao/models/amrul-hzz--watermark_detector/README.md) | `dataset/scenery_watermarks` | `scenery_watermarks/` |
| [apple_coreml-FastViT-MA36](zhangqiao/models/apple_coreml-FastViT-MA36/README.md) | `dataset/imagenet-1k` | `imagenet-1k/` |
| [apple_mobileclip_s0_timm](zhangqiao/models/apple_mobileclip_s0_timm/README.md) | `dataset/imagenet-1k` | `imagenet-1k/` |
| [apple_mobilevitv2-1.0-imagenet1k-256](zhangqiao/models/apple_mobilevitv2-1.0-imagenet1k-256/README.md) | `dataset/imagenet-1k` | `imagenet-1k/` |
| [ashduino101__furry-species-classification](zhangqiao/models/ashduino101__furry-species-classification/README.md) | `dataset` | `animal15/` |
| [ashish-001__deepfake-detection-using-ViT](zhangqiao/models/ashish-001__deepfake-detection-using-ViT/README.md) | `dataset` | `deepfake-and-real-images/` |
| [asyafalni__arabichar-v3](zhangqiao/models/asyafalni__arabichar-v3/README.md) | `dataset` | `ahcd/` |
| [boluobobo__ItsNotAI-ai-detector-v2](zhangqiao/models/boluobobo__ItsNotAI-ai-detector-v2/README.md) | `dataset` | `cifake/` |
| [capcheck__ai-image-detection](zhangqiao/models/capcheck__ai-image-detection/README.md) | `dataset` | `cifake/` |
| [cledoux42__GenderNew_v002](zhangqiao/models/cledoux42__GenderNew_v002/README.md) | `dataset` | `cledoux_gender/` |
| [dima806__animal_151_types_image_detection](zhangqiao/models/dima806__animal_151_types_image_detection/README.md) | `dataset` | `animals141/` |
| [dima806__farm_insects_image_detection](zhangqiao/models/dima806__farm_insects_image_detection/README.md) | `dataset` | `dangerous_insects/` |
| [dima806__smoker_image_classification](zhangqiao/models/dima806__smoker_image_classification/README.md) | `dataset` | `smoking/` |
| [dima806__vehicle_10_types_image_detection](zhangqiao/models/dima806__vehicle_10_types_image_detection/README.md) | `dataset` | `vehicle_classification/` |
| [dima806__yoga_pose_image_classification](zhangqiao/models/dima806__yoga_pose_image_classification/README.md) | `dataset` | `yoga_pose/` |
| [dima806_mushrooms_image_detection](zhangqiao/models/dima806_mushrooms_image_detection/README.md) | `dataset/Mushroom-Species/dataset` | `Mushroom-Species/dataset/` |
| [edadaltocg--resnet18_cifar100](zhangqiao/models/edadaltocg--resnet18_cifar100/README.md) | `dataset/cifar100_set` | `cifar100_set/` |
| [facebook--convnext-base-384-22k-1k](zhangqiao/models/facebook--convnext-base-384-22k-1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--convnext-small-224](zhangqiao/models/facebook--convnext-small-224/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--convnext-xlarge-384-22k-1k](zhangqiao/models/facebook--convnext-xlarge-384-22k-1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--convnextv2-base-1k-224](zhangqiao/models/facebook--convnextv2-base-1k-224/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--convnextv2-huge-22k-384](zhangqiao/models/facebook--convnextv2-huge-22k-384/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--convnextv2-large-22k-384](zhangqiao/models/facebook--convnextv2-large-22k-384/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--convnextv2-tiny-22k-224](zhangqiao/models/facebook--convnextv2-tiny-22k-224/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--convnextv2-tiny-22k-384](zhangqiao/models/facebook--convnextv2-tiny-22k-384/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--data2vec-vision-large-ft1k](zhangqiao/models/facebook--data2vec-vision-large-ft1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook--levit-128S](zhangqiao/models/facebook--levit-128S/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [facebook_convnextv2-huge-22k-512](zhangqiao/models/facebook_convnextv2-huge-22k-512/README.md) | `dataset/imagenet-1k` | `imagenet-1k/` |
| [facebook_deit-small-patch16-224](zhangqiao/models/facebook_deit-small-patch16-224/README.md) | `dataset/imagenet-1k` | `imagenet-1k/` |
| [flatmoon102__fruits_and_vegetables_image_classification](zhangqiao/models/flatmoon102__fruits_and_vegetables_image_classification/README.md) | `dataset` | `fruit_vegetable/` |
| [glazzova__body_complexion](zhangqiao/models/glazzova__body_complexion/README.md) | `dataset` | `body_shape_v2/` |
| [google--bit-50](zhangqiao/models/google--bit-50/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [google--efficientnet-b2](zhangqiao/models/google--efficientnet-b2/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [google--mobilenet_v2_1.4_224](zhangqiao/models/google--mobilenet_v2_1.4_224/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [gtfintechlab__ipomine-yolov8-classifier](zhangqiao/models/gtfintechlab__ipomine-yolov8-classifier/README.md) | `dataset` | `ipo_images_v2/` |
| [gxl97714__real-estate-classifier-Gab](zhangqiao/models/gxl97714__real-estate-classifier-Gab/README.md) | `dataset` | `indoor_scene/` |
| [hungdang1610__gender](zhangqiao/models/hungdang1610__gender/README.md) | `dataset` | `utkface/` |
| [ianpan__mammoscreen](zhangqiao/models/ianpan__mammoscreen/README.md) | `dataset` | `rsna_breast_subset/` |
| [imatag__stable-signature-bzh-detector-resnet18](zhangqiao/models/imatag__stable-signature-bzh-detector-resnet18/README.md) | `dataset` | `cifake/` |
| [jameslahm__lsnet_b](zhangqiao/models/jameslahm__lsnet_b/README.md) | `dataset` | `imagenet_1k_val/` |
| [kawaimasa__kawai-aesthetic-scorer-convnextv2](zhangqiao/models/kawaimasa__kawai-aesthetic-scorer-convnextv2/README.md) | `dataset` | `anime_aesthetic/` |
| [microsoft--beit-base-patch16-384](zhangqiao/models/microsoft--beit-base-patch16-384/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [microsoft--swin-large-patch4-window12-384](zhangqiao/models/microsoft--swin-large-patch4-window12-384/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [microsoft--swinv2-base-patch4-window12-192-22k](zhangqiao/models/microsoft--swinv2-base-patch4-window12-192-22k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft](zhangqiao/models/microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [microsoft--swinv2-large-patch4-window12to24-192to384-22kto1k-ft](zhangqiao/models/microsoft--swinv2-large-patch4-window12to24-192to384-22kto1k-ft/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [microsoft_resnet-34](zhangqiao/models/microsoft_resnet-34/README.md) | `dataset/imagenet-1k` | `imagenet-1k/` |
| [microsoft_swinv2-tiny-patch4-window8-256](zhangqiao/models/microsoft_swinv2-tiny-patch4-window8-256/README.md) | `dataset/imagenet-1k` | `imagenet-1k/` |
| [nateraw--vit-base-patch16-224-cifar10](zhangqiao/models/nateraw--vit-base-patch16-224-cifar10/README.md) | `dataset/cifar-10-batches-py` | `cifar-10-batches-py/` |
| [nickmuchi_vit-finetuned-chest-xray-pneumonia](zhangqiao/models/nickmuchi_vit-finetuned-chest-xray-pneumonia/README.md) | `dataset/chest-xray-pneumonia/chest_xray/test` | `chest-xray-pneumonia/chest_xray/test/` |
| [nvidia--MambaVision-L-1K](zhangqiao/models/nvidia--MambaVision-L-1K/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [nvidia--MambaVision-L-21K](zhangqiao/models/nvidia--MambaVision-L-21K/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [nvidia--mit-b1](zhangqiao/models/nvidia--mit-b1/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [nvidia__MambaVision-L2-512-21K](zhangqiao/models/nvidia__MambaVision-L2-512-21K/README.md) | `dataset` | `imagenet_1k_val/` |
| [ongkn__attraction-classifier](zhangqiao/models/ongkn__attraction-classifier/README.md) | `dataset` | `scut_fbp5500/` |
| [onnx-community__age-gender-prediction-ONNX](zhangqiao/models/onnx-community__age-gender-prediction-ONNX/README.md) | `dataset` | `utkface/` |
| [prithivMLmods__AI-vs-Deepfake-vs-Real-v2.0](zhangqiao/models/prithivMLmods__AI-vs-Deepfake-vs-Real-v2.0/README.md) | `dataset` | `ai_deepfake_real/` |
| [prithivMLmods__AIorNot-SigLIP2](zhangqiao/models/prithivMLmods__AIorNot-SigLIP2/README.md) | `dataset` | `aiornot/` |
| [prithivMLmods__Augmented-Waste-Classifier-SigLIP2](zhangqiao/models/prithivMLmods__Augmented-Waste-Classifier-SigLIP2/README.md) | `dataset` | `waste10/` |
| [prithivMLmods__Bird-Species-Classifier-526](zhangqiao/models/prithivMLmods__Bird-Species-Classifier-526/README.md) | `dataset` | `birds525/` |
| [prithivMLmods__Bone-Fracture-Detection](zhangqiao/models/prithivMLmods__Bone-Fracture-Detection/README.md) | `dataset` | `bone_fracture/` |
| [prithivMLmods__Deepfake-Detect-Siglip2](zhangqiao/models/prithivMLmods__Deepfake-Detect-Siglip2/README.md) | `dataset` | `deepfake_vs_real/` |
| [prithivMLmods__Deepfake-Detection-Exp-02-22](zhangqiao/models/prithivMLmods__Deepfake-Detection-Exp-02-22/README.md) | `dataset` | `deepfake_vs_real/` |
| [prithivMLmods__Fashion-Mnist-SigLIP2](zhangqiao/models/prithivMLmods__Fashion-Mnist-SigLIP2/README.md) | `dataset` | `_fashion_mnist/` |
| [prithivMLmods__Mnist-Digits-SigLIP2](zhangqiao/models/prithivMLmods__Mnist-Digits-SigLIP2/README.md) | `dataset` | `_mnist/` |
| [prithivMLmods__Multilabel-GeoSceneNet](zhangqiao/models/prithivMLmods__Multilabel-GeoSceneNet/README.md) | `dataset` | `multilabel_geoscenenet/` |
| [prithivMLmods__Trash-Net](zhangqiao/models/prithivMLmods__Trash-Net/README.md) | `dataset` | `_trashnet/` |
| [prithivMLmods__open-scene-detection](zhangqiao/models/prithivMLmods__open-scene-detection/README.md) | `dataset` | `open_scene/` |
| [rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224](zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224/README.md) | `dataset/Human_Action_Recognition` | `Human_Action_Recognition/` |
| [strangerguardhf_nsfw-image-detection](zhangqiao/models/strangerguardhf_nsfw-image-detection/README.md) | `dataset/NSFW-MultiDomain-Classification` | `NSFW-MultiDomain-Classification/` |
| [subh71__medical](zhangqiao/models/subh71__medical/README.md) | `dataset` | `chest_ct/` |
| [timm--convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384](zhangqiao/models/timm--convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320](zhangqiao/models/timm--convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--convnext_xxlarge.clip_laion2b_soup_ft_in1k](zhangqiao/models/timm--convnext_xxlarge.clip_laion2b_soup_ft_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--convnextv2_nano.fcmae_ft_in22k_in1k](zhangqiao/models/timm--convnextv2_nano.fcmae_ft_in22k_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--convnextv2_tiny.fcmae_ft_in22k_in1k_384](zhangqiao/models/timm--convnextv2_tiny.fcmae_ft_in22k_in1k_384/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--efficientformer_l1.snap_dist_in1k](zhangqiao/models/timm--efficientformer_l1.snap_dist_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--efficientnet_b3.ra2_in1k](zhangqiao/models/timm--efficientnet_b3.ra2_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--efficientvit_b0.r224_in1k](zhangqiao/models/timm--efficientvit_b0.r224_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k](zhangqiao/models/timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--eva02_tiny_patch14_336.mim_in22k_ft_in1k](zhangqiao/models/timm--eva02_tiny_patch14_336.mim_in22k_ft_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--maxvit_xlarge_tf_512.in21k_ft_in1k](zhangqiao/models/timm--maxvit_xlarge_tf_512.in21k_ft_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--mobilenetv2_100.ra_in1k](zhangqiao/models/timm--mobilenetv2_100.ra_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--mobilenetv4_conv_small_050.e3000_r224_in1k](zhangqiao/models/timm--mobilenetv4_conv_small_050.e3000_r224_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--mobilenetv4_hybrid_large.ix_e600_r384_in1k](zhangqiao/models/timm--mobilenetv4_hybrid_large.ix_e600_r384_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--tf_efficientnetv2_m.in21k_ft_in1k](zhangqiao/models/timm--tf_efficientnetv2_m.in21k_ft_in1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [timm--tf_efficientnetv2_xl.in21k_ft_in1k](zhangqiao/models/timm--tf_efficientnetv2_xl.in21k_ft_in1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [timm--vit_base_patch16_clip_384.laion2b_ft_in1k](zhangqiao/models/timm--vit_base_patch16_clip_384.laion2b_ft_in1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [timm--vit_base_patch32_clip_448.laion2b_ft_in12k_in1k](zhangqiao/models/timm--vit_base_patch32_clip_448.laion2b_ft_in12k_in1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [timm--vit_base_patch8_224.augreg2_in21k_ft_in1k](zhangqiao/models/timm--vit_base_patch8_224.augreg2_in21k_ft_in1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [timm--vit_base_r50_s16_384.orig_in21k_ft_in1k](zhangqiao/models/timm--vit_base_r50_s16_384.orig_in21k_ft_in1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [timm--vit_small_patch16_224.augreg_in21k_ft_in1k](zhangqiao/models/timm--vit_small_patch16_224.augreg_in21k_ft_in1k/README.md) | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| [timm--vit_tiny_patch16_224.augreg_in21k](zhangqiao/models/timm--vit_tiny_patch16_224.augreg_in21k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k](zhangqiao/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/README.md) | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| [timm__inception_v4.tf_in1k](zhangqiao/models/timm__inception_v4.tf_in1k/README.md) | `dataset` | `imagenet_1k_val/` |
| [timm__mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k](zhangqiao/models/timm__mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k/README.md) | `dataset` | `imagenet_1k_val/` |
| [timm__naflexvit_base_patch16_par_gap.e300_s576_in1k](zhangqiao/models/timm__naflexvit_base_patch16_par_gap.e300_s576_in1k/README.md) | `dataset` | `imagenet_1k_val/` |
| [timm__vit_base_patch16_rope_reg1_gap_256.sbb_in1k](zhangqiao/models/timm__vit_base_patch16_rope_reg1_gap_256.sbb_in1k/README.md) | `dataset` | `imagenet_1k_val/` |
| [timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k](zhangqiao/models/timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k/README.md) | `dataset` | `imagenet_1k_val/` |
| [timm_vit_base_patch16_224.augreg_in21k](zhangqiao/models/timm_vit_base_patch16_224.augreg_in21k/README.md) | `dataset/imagenet-1k` | `imagenet-1k/` |
| [touchtech__fashion-images-gender-age](zhangqiao/models/touchtech__fashion-images-gender-age/README.md) | `dataset` | `utkface/` |
| [ufal__vit-historical-page](zhangqiao/models/ufal__vit-historical-page/README.md) | `dataset` | `historical-page-public-sample/` |
| [valentinocc__dog-breed-classifier](zhangqiao/models/valentinocc__dog-breed-classifier/README.md) | `dataset` | `stanford_dogs/` |
| [varun1505__face-characteristics](zhangqiao/models/varun1505__face-characteristics/README.md) | `dataset` | `facial_skin_conditions_v2/` |
| [whizystems__NSFW-filterization](zhangqiao/models/whizystems__NSFW-filterization/README.md) | `dataset` | `decent_scan/` |

## 公共单标签评测

在仓库根目录使用模型环境说明中指定的环境。推理入口负责数据准备、预处理、模型前向、结果转换及 `inference_output.json` 写入。

```bash
model='classification/wangxu/models/<model-name>'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认入口首次全量运行使用 `result/run_001/`。该目录已存在时自动分配新的 `full_s5000_*` 目录。指定 `--output-dir` 时使用该目录，路径已存在即报错。公共评分命令使用本次推理打印的目录。

`inference_output.json` 的 `task` 为 `classification`，成功时 `state` 为 `completed`，`bundles` 为相对路径列表。每个单标签评分包包含 `annotations.json`、`predictions.json` 和 `protocol.json`，协议为 `model-eval/score-classification/v1`。评测入口校验输入散列、样本覆盖和预测排列，写入各包的 `metrics.json` 和运行目录的 `evaluation_summary.json`。



<!-- joytag-project-scoring-exception -->
`classification/wangxu/models/fancyfeast_joytag/` 采用项目内专属多标签评分方案。
该项目的 `inference.py` 负责准备、推理、输出转换，并调用
`inference/evaluate_multilabel.py` 完成多标签评分。
这是用户批准的 JoyTag 项目约定，允许该项目使用专属评测模块。
项目仍须维护统一推理入口、权重目录、结果目录、README 和环境映射。

<!-- camie-project-scoring-exception -->
## Camie 多标签评分例外

用户明确批准 `Camais03/camie-tagger`、`Camais03/camie-tagger-v2` 沿用模型内多标签评分方案。
统一 inference.py 负责准备、推理、转换并调用 inference/camie_benchmark.py 的 score_run 评分。
结果格式为 standardized_multilabel/，验收报告 mAP、Micro-F1、Macro-F1、平均前向耗时。
这一例外不宣称公共单标签 classification/evaluate.py 能读取多标签结果；其余单标签模型仍使用公共入口。
两版当前均使用 Danbooru2022 固定分片全部 5,000 张，分别记录完整词表、标签映射、阈值与宏平均范围。


<!-- shared-multilabel-protocol -->
## 公共多标签评测

classification/evaluate.py 同时支持原有单标签协议和 model-eval/score-multilabel/v1。多标签 bundle 含 annotations.json、scores.npy、protocol.json；协议固定类别、样本顺序、标签范围、阈值及文件哈希。mAP 与 Macro-F1 对范围内至少一个正例的标签平均，Micro-F1 对指定的所有标签计算。调用方式与单标签相同：python -I -B classification/evaluate.py --run-dir <运行目录>。具体数据标签缺失、映射及排除范围由模型 protocol.json 记录。


<!-- scalar-regression-protocol -->
## 双任务模型的标量回归评分

公共 evaluate.py 支持 model-eval/score-regression/v1，与现有单标签、多标签协议共用 --run-dir 和 --bundle。标量回归 bundle 包含 annotations.json（samples 中 sample_id/value）、predictions.json（sample_id/prediction）及 protocol.json（输入哈希、单位、完成样本）；输出 MAE 和 RMSE。age-gender-prediction 同次推理生成性别分类及两种年龄回归 bundle，不重跑模型。现有分类评分路径不变。

</details>
