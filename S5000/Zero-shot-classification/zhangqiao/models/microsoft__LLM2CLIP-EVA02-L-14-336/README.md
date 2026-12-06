# microsoft/LLM2CLIP-EVA02-L-14-336

## S5000 容器部署

按[总 README](../../../README.md)导入统一镜像。权重位于本模型的 `weights/`，共享数据根目录需包含 `imagenet-1k-parquet`。本模型的 S5000 全量评测使用 **ImageNet-1K validation，50,000 个样本**。

在项目根目录运行。用 `mthreads-gmi` 查看空闲卡后替换示例卡号。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Zero-shot-classification/zhangqiao/models/microsoft__LLM2CLIP-EVA02-L-14-336"
DATASET_ROOT="$PROJECT/dataset"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" smoke
```

小样本通过后，再运行全量推理与评测。

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" full
```

启动脚本在推理后自动调用公共评测。精度和前向耗时保存在本次的 `result/` 子目录。[历史全量指标](result/s5000_full_20261206T043609773730Z/metrics.json)。

如果要分开执行推理和评测，先将启动脚本的最后一个参数改为 `shell` 进入容器，然后执行：

```bash
RUN="$MODEL/result/manual_$(date -u '+%Y%m%dT%H%M%S%NZ')"
bash "$ZERO_SHOT_RUNTIME/infer.sh" "$MODEL" full "$RUN"
python -B /workspace/Zero-shot-classification/evaluate.py --run-dir "$RUN"
```

<details>
<summary>原运行说明、对比口径与结果记录</summary>

本目录集中存放该模型的 A100 运行代码、结果和来源索引。

运行入口为 `inference/s5000/run_llm2clip_imagenet_a100.py`。最新结果为 `result/a100_final_six/metrics.json`。
`inference/s5000/sources.json` 将任务、脚本与结果逐项对应，路径以当前模型目录为基准。

ImageNet-1K 分类工程基线使用 50,000 张验证图像，历史 Top-1 为 71.0%。
该基线缺少同 checkpoint、同协议的官方 Top-1 参考值，验收类型为 `engineering_baseline`。
预测明细为 `result/a100_final_six/predictions.jsonl`，预检为同目录 `preflight.json`。
Urban1K 原生检索入口为 `inference/s5000/run_urban1k.py`，对应结果为 `result/native_apex_fallback_20261129T075853Z/metrics.json`。
完整视觉 checkpoint、配套 Llama 文本 checkpoint 和官方代码由 `environment_setup` 提供，具体位置见 `inference/llm2clip_native.py` 的路径常量。
兼容运行库入口为 `cache/torch_runtime`。新分类结果默认输出到 `result/imagenet1k_top1_run/`，可通过 `A100_RUN_DIR` 设置输出目录。

## A100 环境中的运行方式

在已配置的 A100 环境中，使用 `/data/zhoujianjie` 作为工作目录。
脚本使用该机器的 `.venvs/` 和 `environment_setup/` 共享环境，数据集统一位于主项目的 `dataset/raw/`。

```bash
cd /data/zhoujianjie
python model_inference_for_GPU_adaptation/zero-shot-classification/zhoujianjie/models/microsoft__LLM2CLIP-EVA02-L-14-336/inference/s5000/run_llm2clip_imagenet_a100.py
```

运行入口保留 checkpoint、数据集、协议与参考值的预检。本次归并完成文件对应、路径和 Python 语法检查，运行验证状态为 `static_checks_only`。

`result/a100_final_six/` 保存已有运行的指标、预测及原始证据。其中原始证据里的路径记录执行时的位置，当前入口和结果对应关系以 `inference/s5000/sources.json` 为准。
通用 `inference.py` 的交付状态可在 `model_config.json` 查看，本次归并的专用入口记录在 `a100_delivery` 字段。

</details>
