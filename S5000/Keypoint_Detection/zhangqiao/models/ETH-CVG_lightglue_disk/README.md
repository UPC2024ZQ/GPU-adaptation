# ETH-CVG_lightglue_disk

## S5000 容器部署

按[任务总 README](../../../README.md)导入共享镜像。权重位于本模型的 `weights/`。本模型用于图像特征匹配，使用 `dataset/hpatches-sequences-release`，原全量范围为 **108 序列 / 540 对**。

在项目根目录运行。用 `mthreads-gmi` 确认示例 GPU 空闲，或改用其他空闲卡。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Keypoint_Detection/zhangqiao/models/ETH-CVG_lightglue_disk"
DATASET="$PROJECT/dataset/hpatches-sequences-release"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET" "$GPU" smoke
```

小样本通过后，使用同一组变量运行全量推理与公共评测。

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET" "$GPU" full
```

每次运行创建新的 `result/` 子目录。单应性 AUC@5 px 和前向耗时见 `metrics.json`，耗时单位为 ms/对。 [历史全量指标](result/run_001/metrics.json)。

### 分步推理与评测

在宿主机把启动脚本最后一个参数改成 `shell`，进入容器后运行：

```bash
RUN="$MODEL/result/manual_$(date -u '+%Y%m%dT%H%M%S%NZ')"
python -B "$MODEL/inference.py" --dataset "$KEYPOINT_DATASET" --device musa:0 \
  --runtime native --phase full --output-root "$RUN"
python -B /workspace/Keypoint_Detection/evaluate.py --run-dir "$RUN" \
  --task matching --dataset "$KEYPOINT_DATASET"
```

<details>
<summary>原运行说明、模型协议与历史记录</summary>

S5000 模型部署，推理方法为 DISK + LightGlue。环境见 [environment/README.md](../../environment/README.md)，入口为 inference.py，权重位于 weights/。

数据集使用 /home/ecs-user/model inference for GPU adaptation/dataset/hpatches-sequences-release。沿用 MLU590 的固定排除列表，从116序列中排除8个，评测108序列、540对。所有模型的图片、原始尺寸、单应矩阵与坐标转换协议共用。

输入长边最多1024，保持纵横比且不上采样，PIL bilinear，每图最多1024特征点，FP32，batch size为1图像对。CPU预处理、设备输入输出传输、文件IO、CPU单应性估计排除在前向计时外，预热5对，完整计时定义见 protocol.json。

LightGlue 使用 eager attention，关闭动态深度和宽度剪枝，保留原 filter_threshold。本地 musa_compat.py 在最大值归约前连续化得分矩阵，修正当前 MUSA 的步幅索引问题。

DISK NMS 保留5×5窗口及原阈值，使用显式四维池化保证当前 MUSA 输出形状正确。Kornia 采用兼容 Python 3.10 的0.8.2版本。

在本模型目录按顺序运行。默认物理GPU 1 映射为逻辑 musa:0，可在 bash 前加 MUSA_CARD=2 选择其他物理卡。

~~~bash
bash ../../environment/run-musa.sh python inference.py --device musa:0 --runtime native --phase full --output-root result/run_001
bash ../../environment/run-musa.sh python ../../../evaluate.py --run-dir "$PWD/result/run_001" --task matching --dataset "/home/ecs-user/model inference for GPU adaptation/dataset/hpatches-sequences-release"
~~~

小样本检查改用 --max-pairs 2 --output-root result/integration_check，省略 --phase full。成功运行后更新指定结果目录，失败保留已有成功结果，同一模型有并发运行锁。

正式结果位于 result/run_001/，小样本位于 result/integration_check/。predictions.jsonl 保存逐对预测，manifest.json 保存图片与单应性文件哈希，completion.json 保存前向计时和完整性记录，inference_output.json 对接统一 evaluate.py 的 matching 分支。评分生成 metrics.json、pair_metrics.json 和 evaluation_summary.json。

全量推理与统一评分已完成，范围为108序列、540对。

| 指标 | 结果 |
|---|---|
| 匹配精度@3px（微平均） | 90.5626% |
| 单应性 AUC@5px | 55.9333% |
| mean_forward_ms_per_pair | 88.928423 |
| mean_forward_ms_per_image_equivalent | 44.464211 |

</details>
