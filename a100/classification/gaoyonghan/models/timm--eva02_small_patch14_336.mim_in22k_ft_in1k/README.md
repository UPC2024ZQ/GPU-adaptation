# timm/eva02_small_patch14_336.mim_in22k_ft_in1k

- 任务：classification
- 权重：`weights/model.safetensors`（timm 原生格式）
- 数据集：`dataset/imagenet-1k-parquet`（项目共享目录）
- 环境：`e07`（见 `../../environment/`）
- 输出类数：1000
- 结果目录：`result/run_20261129/`

## 运行和评测

从项目根目录运行；再次运行时，评测使用推理打印的新目录。已有全量记录保存在 `result/run_20261129/`。

```bash
source /opt/model-envs/e07/bin/activate
python classification/gaoyonghan/models/timm--eva02_small_patch14_336.mim_in22k_ft_in1k/inference.py
python classification/evaluate.py --run-dir classification/gaoyonghan/models/timm--eva02_small_patch14_336.mim_in22k_ft_in1k/result/run_001
```

小样本验证在推理命令后加 `--phase smoke`。

## 已知限制

- 单中心裁剪，无 TTA、无多裁剪；fp32。
- ImageNet-1k 官方 val，50,000 张。
