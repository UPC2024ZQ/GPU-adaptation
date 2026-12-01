# SuperPoint + LightGlue · A100 推理与评测

## 1. 还原共享环境

使用 NVIDIA PyTorch `25.06-py3` 容器。先进入模型目录，再从共享目录还原环境。已有环境时会跳过解压。

```bash
cd "/data/model inference for GPU adaptation/keypoint-detection/zhangqiao/models/ETH-CVG--lightglue_superpoint"

if [ ! -x /opt/venvs/zhangqiao-keypoint-a100/bin/python ]; then
  mkdir -p /opt/venvs
  tar -xzf "/data/model inference for GPU adaptation/keypoint-detection/zhangqiao/environment/keypoint-a100-ngc25.06-py312.tar.gz" -C /opt/venvs
fi
/opt/venvs/zhangqiao-keypoint-a100/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

## 2. 运行全量推理

沿用项目已有的 HPatches 评测范围，共 108 个序列、540 对图像。
```bash
RUN="/data/model inference for GPU adaptation/keypoint-detection/zhangqiao/models/ETH-CVG--lightglue_superpoint/result/full_$(date +%Y%m%d_%H%M%S)"
/opt/venvs/zhangqiao-keypoint-a100/bin/python -B \
  "/data/model inference for GPU adaptation/keypoint-detection/zhangqiao/models/ETH-CVG--lightglue_superpoint/inference.py" \
  --dataset "/data/model inference for GPU adaptation/dataset/hpatches-sequences-release" \
  --device cuda:0 --runtime native --batch-size 1 --phase full --output-root "$RUN"
```

推理结果写入 `$RUN`。`predictions.jsonl` 保存匹配结果，`completion.json` 保存前向耗时（ms/图像对）。

## 3. 运行评测

```bash
/opt/venvs/zhangqiao-keypoint-a100/bin/python -B \
  "/data/model inference for GPU adaptation/keypoint-detection/evaluate.py" \
  --dataset "/data/model inference for GPU adaptation/dataset/hpatches-sequences-release" \
  --run-dir "$RUN" --task matching
```
