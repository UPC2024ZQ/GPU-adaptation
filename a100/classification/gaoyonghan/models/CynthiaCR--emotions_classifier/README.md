# CynthiaCR/emotions_classifier

任务为单标签图像分类，贡献者为 zyk，MX 测评记录表编号为 208。模型声明 8 个类别。本 README 的指标按本次提供的 MX 卡测评记录表填写。

## 运行环境

使用已配置沐曦 MX-C500 设备映射的 Linux Docker 容器及 MX PyTorch 环境。运行前确认 torch.cuda.is_available() 为 True。

MX 侧使用 PyTorch、Transformers、NumPy、Pillow、safetensors。交付版在 e07 内完成预处理，直接加载 weights/converted_pt/ 中已核验的 PyTorch 权重。 统一评测依赖 scikit-learn。环境创建和激活方法见 [环境说明](../../environment/README.md)，模型与环境对应关系见 [环境映射](../../environment/model_environment.csv)。

本次记录表未提供完整软件版本和实际运行精度，归档时以同次运行的环境记录为准。e07 名称本身不能确定版本和精度。

## 权重

权重随模型目录交付，放在 weights/ 下，使用离线加载。主要文件为 tf_model.h5、config.json、preprocessor_config.json。如采用分片权重，须提供索引和全部分片。上游 model card 可放在 weights/README.md。

完成 full 推理后，补丁版入口生成 weights/weight_verification.json，记录来源、逐文件 SHA-256 及 model_load_tested。交付前检查实际权重及加载验证记录。

[上游模型仓库](https://huggingface.co/CynthiaCR/emotions_classifier)

## 数据集

数据集为 **FastJobs/Visual_Emotional_Analysis**，本次记录样本数为 **160（160/800）**。共享数据位于项目根目录的 dataset/，与 classification/ 同级。

~~~text
/mnt/data/shuaige/model_inference_for_adaptation/dataset/Visual_Emotional_Analysis/Dataset
~~~

额外保存 split_manifest.json、preprocessing.json、pixel_values.npy、conversion.json。类别为 anger、contempt、disgust、fear、happy、neutral、sad、surprise，其余 640 张只登记在划分清单中。

## 推理全流程

源码依据为 cynthia_cy_eva_mx_160.ipynb。统一推理入口为本模型目录内的 inference.py。

核验 800 张、8 类、每类 100 张及路径清单哈希。使用种子 42，按 SHA-256(seed + ':' + 相对路径) 在每类选前 20 张，共 160 张。e07 使用 NumPy 复现原 Keras 预处理，正式划分的 160 张输入张量已逐图比对一致。运行时核验原始及派生权重的 SHA-256，转换记录见 weights/converted_pt/conversion.json。MX GPU 按批大小 16 推理，保留 logits 原生排序，自动生成分类评分包。

推理入口负责准备、模型前向、输出转换和评分包生成。指标计算由 classification/evaluate.py 完成。

## 运行与评测

以下命令在能访问项目挂载目录、且已激活 MX Python 环境的容器内执行。

从项目根目录预检路径：

~~~bash
cd /project
source /opt/model-envs/e07/bin/activate
python classification/gaoyonghan/models/CynthiaCR--emotions_classifier/inference.py --phase preflight --data dataset/Visual_Emotional_Analysis/Dataset
~~~

执行少量图片的链路测试：

~~~bash
python classification/gaoyonghan/models/CynthiaCR--emotions_classifier/inference.py --phase smoke --data dataset/Visual_Emotional_Analysis/Dataset
~~~

执行正式范围的推理：

~~~bash
python classification/gaoyonghan/models/CynthiaCR--emotions_classifier/inference.py --phase full --data dataset/Visual_Emotional_Analysis/Dataset
~~~

根据推理打印的实际 run-dir 调用共用评测入口。下面的 run_001 为示例，需替换为本次完整运行目录：

~~~bash
python classification/evaluate.py \
  --run-dir classification/gaoyonghan/models/CynthiaCR--emotions_classifier/result/run_001
~~~

也可直接指定已有评分包：

~~~bash
python classification/evaluate.py \
  --bundle classification/gaoyonghan/models/CynthiaCR--emotions_classifier/result/run_001/score_classification
~~~

补丁版入口向 inference_output.json 写入 task、state、status 和相对 bundles。旧入口如果缺少 state/task，使用 --bundle 读取已经生成的标准包。

## 输出与来源验证

正式运行写入本模型 result/run_NNN/，测试写入 result/smoke_NNN/。编号以实际运行输出为准。

~~~text
result/run_NNN/
├── inference_output.json
├── status.json
├── results.json
├── score_classification/
│   ├── annotations.json
│   ├── predictions.json
│   ├── protocol.json
│   └── metrics.json
└── <模型原始输出与专用记录>
~~~

protocol.json 保存评分政策、输入哈希和样本覆盖。metrics.json 在评分成功后生成。以 --run-dir 评分还会生成 evaluation_summary.json。补丁版入口另保存 reproducibility.json，记录 Python、主要依赖版本、输入路径及类别数量。

推理状态须为 full/completed，且统一评测成功生成 metrics.json。weights/weight_verification.json 和模型专用记录用于核对来源与执行情况。

## 实测结果

以下为记录表第 208 行。正式归档时，将该记录与实际 full 运行目录绑定，并用同次 metrics.json 核对。JSON 指标通常是 0–1 小数，本表用百分比展示。

| 项目 | 记录值 |
| --- | ---: |
| 数据集 | FastJobs/Visual_Emotional_Analysis |
| 样本数 | 160（160/800） |
| Top-1 accuracy | 40.6250% |
| 作者报告 Top-1 | 26.87% |
| Balanced accuracy | 40.6250% |
| Macro-F1 | 31.6700% |
| Top-5 accuracy | 100.0000% |

统一评分器的 Balanced accuracy 是评测真值出现类别的平均 recall，Macro-F1 对同一类别范围求平均。作者报告列按提供的记录表转录。

本次表格未包含完整耗时、吞吐量、峰值显存和实际精度。补充这些数据时，读取相同运行目录的 results.json、reproducibility.json，并注明计时范围和显存统计口径。

## 已知限制

- 原 NV 随机划分的成员未确认，本次固定 160 张与作者评测图片是否一致尚未核实。
- 模型训练数据与评测图片的重叠情况未知。
- 作者报告 26.87% 与本次 40.6250% 的评测条件尚未确认一致。
- CPU 预处理、转换和 MX 前向的计时范围需要分别说明。

smoke 使用少量样本验证链路。与本表比较时须采用相同的正式样本、权重、标签映射、预处理及软件环境。
