# A100 特征提取

[A100 项目首页](../README.md)

## zehong 模型验收

从模型索引选择模型，按照其 README 填写挂载路径、解包并激活环境、做单样本检查，再按实际数据范围评分。模型页使用同一个运行目录传递推理与评分结果。 [模型索引](zehong/README.md) · [环境解包](zehong/environment/README.md) · [facebook--dinov2-small 快速开始](zehong/models/facebook--dinov2-small/README.md)

跨设备评分读取同一模型的两份特征结果。仅有一份结果时，可按模型页的「自比快速开始」检查评分流程。完整运行目录需和清单、配置及特征一起复制或挂载。

## 验收与登记

先在比较目录的 comparison_summary.json 核对 matched_images 与预期样本数一致、invalid_images 为 0。默认状态 measured 表示已算出实测值；若验收方约定逐样本余弦下限，可传 --min-cosine，检查 passed 或 threshold_failed。逐样本结果见 image_similarity.csv。

设 x 为 A100 特征，y 为候选特征。评分器将每个样本的完整特征展开为向量，用 float64 计算，再对有效样本取算术平均。

| 登记项 | comparison_summary.json 字段 | 解释 |
| --- | --- | --- |
| 余弦相似度 | metrics.cosine.mean | 方向一致时接近 1 |
| 绝对 L2 误差 | metrics.l2_error.mean | 差向量的 L2 范数，受特征尺度和维数影响 |
| 相对 L2 误差 | metrics.relative_l2.mean | 绝对 L2 除以该样本 A100 特征的 L2 范数，越小越接近 |
| 平均前向耗时（ms/图） | performance.baseline.forward_mean_ms_per_image 和 performance.candidate.forward_mean_ms_per_image | 分别取自两端推理的 summary.json 中 performance.forward_mean_ms_per_image |

前三项实测均值直接填入登记表的“910B差距”。耗时分别填入 A100 和 910B 列，差距按（A100 耗时 − 910B 耗时）/ A100 耗时计算并显示为百分数。比较耗时前核对 batch、预热和计时边界，可查看 performance.recorded_condition_differences。
