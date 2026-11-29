[中文](README.md) | [English](README.en.md)

# aimv2-3b-patch14-448

## 资产与环境

模型来源为 https://huggingface.co/apple/aimv2-3B-patch14-448

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/configuration_aimv2.py`, `weights/model.safetensors`, `weights/modeling_aimv2.py`, `weights/preprocessor_config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/imagenet_1k_feature_bundle_1000` |


## 创建并激活环境

使用 Python 3.10.22、PyTorch `2.6.0+cu124` 及支持 CUDA 12.4 的 NVIDIA 驱动。在模型目录执行以下命令。

```bash
conda create -n model-runtime python=3.10.22 pip -y
conda activate model-runtime
python -m pip install -r requirements.txt
python -m pip check
```

## 推理

激活对应环境后，从本模型目录运行。

```bash
python -B inference.py --output-root result/run_001
```

默认结果为 result/run_001，已有目录不会覆盖。可用 --output-root result/run_002 选择新目录。完整参数见 python inference.py --help。

单图检查时，从输入清单取第一条记录生成单图数据包，再执行推理。

```bash
python - <<'PY'
import json
import shutil
from pathlib import Path

source = Path("../../../../dataset/imagenet_1k_feature_bundle_1000")
target = Path("result/sample_bundle_001")
target.mkdir(parents=True)
with (source / "input_manifest.jsonl").open(encoding="utf-8") as manifest:
    row = next(line for line in manifest if line.strip())
relative = Path(json.loads(row)["relative_path"])
(target / relative).parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(source / relative, target / relative)
(target / "input_manifest.jsonl").write_text(row, encoding="utf-8")
PY
python -B inference.py --bundle result/sample_bundle_001 --output-root result/env_test
```
## 跨设备输出比较

在本模型目录执行。两份结果须来自相同权重、输入清单和特征定义。 两个路径分别为 A100 基准 run 和候选设备 run，均须在评分机器上可读。目录内容和组织示例见[任务说明](../../../README.md#两个输入结果目录)。

```bash
python ../../../evaluate.py /path/to/a100/run /path/to/candidate/run --output-root "$PWD/result/comparison_001"
```

公共评分器比较同一样本的特征，指标含余弦相似度和数值误差。准备的数据包与模型特征语义见 assets.json 和 inference/ 中的实现。
