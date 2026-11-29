# microsoft/LLM2CLIP-EVA02-L-14-336

原生评测入口保存在 [evaluate_llm2clip_original_urban1k.py](inference/source/evaluate_llm2clip_original_urban1k.py)。
历史启动信息见 [native_launch.json](inference/native_launch.json)，依赖见 [环境清单](../../environments/zeroshot-llm2clip.txt)。

Urban1K 原始文本和图像、视觉权重、匹配的 Llama/LLM2Vec 权重与配置，以及 LLM2CLIP 原始实现和专用环境。原 A100 已完成 Urban1K 检索。

可用以下命令检查资源路径。独立推理入口仍待接入，原生脚本保留了原评测工程的布局及依赖。

```bash
python inference.py --check-inputs --weights /实际权重目录 --dataset-root /实际dataset目录
```

评测与代码交付状态见 [模型状态表](../../environments/delivery77_status.csv)。
