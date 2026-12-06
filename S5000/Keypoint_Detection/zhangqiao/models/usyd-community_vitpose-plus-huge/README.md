# usyd-community_vitpose-plus-huge

## S5000 容器部署

按[任务总 README](../../../README.md)导入共享镜像。权重位于本模型的 `weights/`。本模型用于人体姿态估计，使用 `dataset/coco2017`，原全量范围为 **5,000 图 / 6,352 人 · 17 点**。

在项目根目录运行。用 `mthreads-gmi` 确认示例 GPU 空闲，或改用其他空闲卡。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Keypoint_Detection/zhangqiao/models/usyd-community_vitpose-plus-huge"
DATASET="$PROJECT/dataset/coco2017"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET" "$GPU" smoke
```

小样本通过后，使用同一组变量运行全量推理与公共评测。

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET" "$GPU" full
```

每次运行创建新的 `result/` 子目录。OKS AP 见 `metrics.json`，前向耗时见 `forward_timing.json`，单位为 ms/人。 [历史全量指标](result/run_001/metrics.json)。

### 分步推理与评测

在宿主机把启动脚本最后一个参数改成 `shell`，进入容器后运行：

```bash
RUN="$MODEL/result/manual_$(date -u '+%Y%m%dT%H%M%S%NZ')"
python -B "$MODEL/inference.py" --dataset "$KEYPOINT_DATASET" --device musa:0 \
  --runtime native --phase full --output-root "$RUN"
python -B /workspace/Keypoint_Detection/evaluate.py --run-dir "$RUN" \
  --task pose --dataset "$KEYPOINT_DATASET"
```

<details>
<summary>原运行说明、模型协议与历史记录</summary>

S5000 已接入的 COCO 姿态模型。权重在 weights/，推理和预处理在 inference/。

使用 COCO val2017 的 GT 人框，全量范围为 5,000 图、6,352 人，输出 17 个关节。数据集为 /home/ecs-user/model inference for GPU adaptation/dataset/coco2017。

环境与重建步骤见 [environment/README.md](../../environment/README.md)。在本模型目录按顺序运行。

~~~bash
bash ../../environment/run-musa.sh python inference.py --device musa:0 --runtime native --phase full --output-root result/review
bash ../../environment/run-musa.sh python ../../../evaluate.py --run-dir "$PWD/result/review" --task pose --dataset "/home/ecs-user/model inference for GPU adaptation/dataset/coco2017"
~~~

默认选择物理 GPU 1，映射为逻辑 musa:0。换卡可加 MUSA_CARD=2。小样本推理改用 --phase smoke --max-images 10 和不同的结果目录。

同一模型同时只运行一个进程。成功运行后发布指定结果目录，失败保留已有成功结果。result/review 可由后续成功运行更新。

batch size 默认32，FP32，单尺度、无翻转、无 pose NMS。计时保留 MLU 原流程口径，包含首批前向和设备同步，无额外预热，以 mean_forward_ms_per_person 报告。

小样本核对记录位于 ../../records/mlu_smoke_comparison.json，全量结果位于 result/run_001/。status.json、inference_output.json、protocol.json、predictions.json、forward_timing.json、metrics.json 和 evaluation_summary.json 保留推理与评分证据。

权重校验值位于 weights/model_files.sha256。


全量验证已完成，AP=80.9498%，AP50=94.3971%，平均前向 19.216905 ms/人。

上传权重哈希与 MLU590 一致，共同19人小样本的最大坐标差异约0.2222像素。核对记录见 ../../records/mlu_smoke_comparison.json。

</details>
