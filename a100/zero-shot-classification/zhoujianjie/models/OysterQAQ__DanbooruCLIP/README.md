# OysterQAQ/DanbooruCLIP

原生评测入口保存在 [evaluate_danbooru_recent_tags_diagnostic.py](inference/source/evaluate_danbooru_recent_tags_diagnostic.py)。
历史启动信息见 [native_launch.json](inference/native_launch.json)，依赖见 [环境清单](../../environments/zeroshot-main.txt)。

Danbooru 原固定划分、检索文本、图像和标签。已有 ImageNet-1k 分类诊断，Danbooru 原流程待恢复。

可用以下命令检查资源路径。独立推理入口仍待接入，原生脚本保留了原评测工程的布局及依赖。

```bash
python inference.py --check-inputs --weights /实际权重目录 --dataset-root /实际dataset目录
```

评测与代码交付状态见 [模型状态表](../../environments/delivery77_status.csv)。
