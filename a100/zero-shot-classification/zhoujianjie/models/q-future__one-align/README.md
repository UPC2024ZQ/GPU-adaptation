# q-future/one-align

原 A100 全量评测：completed；本提交副本验证状态见 ../../environments/delivery77_status.csv。
原生任务：image_quality。独立入口和所需源码位于本模型目录，不调用旧工程中央启动器。

依赖：../../environments/zeroshot-onealign.txt；权重和固定测试数据不随代码提交。

从仓库 a100/ 运行（实际资源路径由使用者指定）：

```bash
python zero-shot-classification/zhoujianjie/models/q-future__one-align/inference.py --help
ZERO_SHOT_WEIGHTS_ROOT=/实际共享模型目录 python zero-shot-classification/zhoujianjie/models/q-future__one-align/inference.py --smoke --max-images 8 --weights /实际权重目录 --dataset-root /实际dataset目录 --output-root result/delivery_smoke_001
```

少量样本只验证交付链路，不能当作官方精度验证。默认不传 --smoke 时保留原全量流程；本轮没有重新执行全量评测。
多模型共用的辅助权重可通过 ZERO_SHOT_WEIGHTS_ROOT 指定包含组织__模型/weights 的目录。
评测保留原生指标，结果由模型入口写入运行目录。
配置、Prompt、类别映射与预处理沿用原生代码；环境重建尚未验证全新安装。

原生图像质量评分需要 raw/onealign 下与原评测相同的固定标注 JSON 和图像。
本次完成静态和命令行检查。独立 GPU 验证待完成。

随附的 Q-Align 源码使用其上游 [S-Lab License](inference/native/reference_code/Q-Align/LICENSE)。
