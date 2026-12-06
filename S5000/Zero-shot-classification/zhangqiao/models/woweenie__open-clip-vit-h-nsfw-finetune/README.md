# woweenie/open-clip-vit-h-nsfw-finetune

## S5000 容器部署

按[总 README](../../../README.md)导入统一镜像。权重位于本模型的 `weights/`，共享数据根目录需包含 `nsfw_cashbox_v6`。本模型的 S5000 全量评测使用 **Cashbox NSFW v6，40,928 个样本**。

在项目根目录运行。用 `mthreads-gmi` 查看空闲卡后替换示例卡号。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Zero-shot-classification/zhangqiao/models/woweenie__open-clip-vit-h-nsfw-finetune"
DATASET_ROOT="$PROJECT/dataset"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" smoke
```

小样本通过后，再运行全量推理与评测。

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" full
```

启动脚本在推理后自动调用公共评测。精度和前向耗时保存在本次的 `result/` 子目录。[历史全量指标](result/run_001/metrics.json)。

如果要分开执行推理和评测，先将启动脚本的最后一个参数改为 `shell` 进入容器，然后执行：

```bash
RUN="$MODEL/result/manual_$(date -u '+%Y%m%dT%H%M%S%NZ')"
bash "$ZERO_SHOT_RUNTIME/infer.sh" "$MODEL" full "$RUN"
python -B /workspace/Zero-shot-classification/evaluate.py --run-dir "$RUN"
```

<details>
<summary>原运行说明、对比口径与结果记录</summary>

权重：本目录 weights/，实际文件，无外部挂载依赖。
数据：项目根 dataset/；索引：原生协议待迁移。
状态：catalogued_native_protocol_port_pending。入口已通过路径与语法检查，迁移后的完整 GPU 推理待验证。

从项目父目录 /data/model inference for GPU adaptation 执行：
```bash
python zero-shot-classification/zhoujianjie/models/woweenie__open-clip-vit-h-nsfw-finetune/inference.py
python zero-shot-classification/zhoujianjie/models/woweenie__open-clip-vit-h-nsfw-finetune/inference.py --check-inputs
```
默认命令运行模型配置中的评测路线。使用 --check-inputs 查看入口、依赖及历史结果映射。
输出：result/<时间戳>/ 下的预测、真值、运行信息、评分包和指标；历史证据在result/history/。
环境：../../environment/model_environment.csv；A100兼容性尚未验证。

## S5000 Cashbox v6

| Platform | Top-1 | Mean forward ms/image |
|---|---:|---:|
| S5000 | 85.672% | 2.321751 |

<!-- latest-result -->

[最新运行结果](result/run_001/a100_comparison.json)

</details>
