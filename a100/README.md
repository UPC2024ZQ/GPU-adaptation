# A100 模型推理与评测

选择任务，再进入模型说明查看环境、所需权重、数据划分、运行命令和验收指标。

| 任务 | 模型数 | 入口 | 环境 |
| --- | ---: | --- | --- |
| 图像分类 | 77 | [任务说明](classification/README.md) · [模型索引](classification/zehong/README.md) | [安装和模型映射](classification/zehong/environment/README.md) |
| 深度估计 | 22 | [任务说明](depth-estimation/README.md) · [模型索引](depth-estimation/zehong/README.md) | [安装和模型映射](depth-estimation/zehong/environment/README.md) |
| 图像特征提取 | 79 | [任务说明](image-feature-extraction/README.md) · [模型索引](image-feature-extraction/zehong/README.md) | [安装和模型映射](image-feature-extraction/zehong/environment/README.md) |

共 178 个模型入口。

如果项目来自 GitHub，`PROJECT_ROOT` 指向克隆仓库中的 `a100/`。有环境归档时，将模型页的 `ARCHIVE` 指向另行取得的归档文件。也可以按模型说明使用 `requirements.txt` 创建环境。权重和数据分别准备，`WEIGHTS` 与 `DATA_ROOT` 可指向独立挂载路径。

## 复现顺序

1. 选择模型和评测范围，确认评分入口。
2. 按模型环境映射定位依赖说明，在 A100 Linux 环境创建并激活对应环境。
3. 按模型页准备权重和评测数据。Hugging Face 资产使用 `hf` 下载，有访问要求的模型或数据集需先在上游页面申请权限。项目生成的评测输入按各任务的说明重建。 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
4. 先运行小样本并确认输出，再用新目录运行全量。把本轮推理产物交给模型页指定的评分器，按验收说明读取指标。

评测使用的原始样本及逐样本参考清单由使用者从获准的数据源另行准备。需要固定输入的评测，两端共用同一份本地输入包。
