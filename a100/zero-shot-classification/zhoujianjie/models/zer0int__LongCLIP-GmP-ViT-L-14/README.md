# zer0int/LongCLIP-GmP-ViT-L-14

原生评测入口保存在 [evaluate_zer0int_remaining_mvt_diagnostic.py](inference/source/evaluate_zer0int_remaining_mvt_diagnostic.py)。
历史启动信息见 [native_launch.json](inference/native_launch.json)，依赖见 [环境清单](../../environments/zeroshot-main.txt)。

ObjectNet-MVT 2023 的原固定图像、human_responses.csv、同一权重变体和原始评测辅助文件。原 A100 已有对应诊断结果。

可用以下命令检查资源路径。独立推理入口仍待接入，原生脚本保留了原评测工程的布局及依赖。

```bash
python inference.py --check-inputs --weights /实际权重目录 --dataset-root /实际dataset目录
```

评测与代码交付状态见 [模型状态表](../../environments/delivery77_status.csv)。
