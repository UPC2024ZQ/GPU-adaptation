# Sumsub/Sumsub-ffs-synthetic-1.0_mj_200

提供者为 gaoyonghan，任务为单标签图像分类，目标为 NVIDIA A100。

## 环境

激活本项目原有 environment/ 配置的解释器后运行。环境的创建、激活和依赖定义统一以 [原环境说明](../../environment/README.md) 及原有模型环境映射为准。

本整理工具仅安装模型入口与辅助代码。模型代码不安装依赖、不创建虚拟环境、不修改项目的环境配置，也不调用自带的评测器。缺少依赖时应由原environment维护者统一处理。此README未假定环境名为a100或e07。

Cynthia 默认使用当前解释器执行CPU辅助步骤；如果原environment维护了独立转换环境，通过CY_CPU_PYTHON传入该环境的解释器路径。所需TensorFlow、tf-keras和Transformers由原environment提供。

## 权重与数据

完整离线权重及配置放weights/。入口登记的必需文件为 config.json, midjourney200M.pt, pipeline.py, midjourney200M.py，另须保留实际权重、索引与全部分片。原上游README位于weights/README.md。

默认共享数据为项目根dataset/COCO2017/val2017.zip，可用--data明确指定其他路径。

## 推理流程

COCO val2017 5000张，全部by human；保留作者pipeline标签/分数映射，批大小1。

inference.py完成数据准备、模型前向和标准评分包生成。推理过程使用当前已激活环境，脚本按自身位置定位项目目录。实际权重来源及哈希在成功full运行后记录。

## 运行

从项目根目录，使用原environment提供的Python命令。以下python代表已经激活的解释器：

~~~bash
python classification/gaoyonghan/models/Sumsub--Sumsub-ffs-synthetic-1.0_mj_200/inference.py --phase smoke
python classification/gaoyonghan/models/Sumsub--Sumsub-ffs-synthetic-1.0_mj_200/inference.py --phase full
~~~

若原项目提供run-环境名.sh等wrapper，也可通过原wrapper调用同一inference.py。

正式评分统一交给项目原有顶层evaluate.py。根据其实际--help接口调用；若支持--run-dir，命令为：

~~~bash
python classification/evaluate.py --run-dir classification/gaoyonghan/models/Sumsub--Sumsub-ffs-synthetic-1.0_mj_200/result/run_001
~~~

run_001需替换为本次实际打印的运行目录。入口写入task、state、status和相对bundles字段；如原共用评测器的字段契约不同，需要按原接口确认。

## 输出与实测

result/run_NNN/保存full推理原始预测、真值、状态、inference.log、results.json、reproducibility.json及score_classification/。smoke使用独立smoke_NNN。由原evaluate.py评分后读取metrics.json。

当前README未填入A100实测数值。应绑定实际full运行目录后补充样本数、Top-1、Balanced accuracy、Macro-F1、Top-5、耗时和显存，不能把MX或作者报告分数当作本次A100测量。

## 已知限制

COCO val2017 5000张，全部by human；保留作者pipeline标签/分数映射，批大小1。

smoke仅为少量图片链路测试。正式结果需核验权重、数据、标签映射、预处理及原environment版本。该工具未在实际服务器A100上完成全量验证。
