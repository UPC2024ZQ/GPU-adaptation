# NYUv2 测试数据

使用 654 张 NYUv2 test 图像及对应深度真值。原始数据由 NYU 发布。当前入口读取 Marigold 公开评测包中的 PNG 布局，并使用 Lotus 项目的 654 行清单。已核对 Lotus 清单与 A100 实际读取的文件逐字节一致。 [NYU 官方数据](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [Marigold 评测包](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/nyuv2/) · [Lotus 清单](https://github.com/EnVision-Research/Lotus/blob/main/datasets/eval/depth/data_split/nyu/labeled/filename_list_test.txt)

1. 下载 `nyu_labeled_extracted.tar` 并解包。将其中包含 `test/` 的数据根放在 `DATA_ROOT/NYUv2/`。
2. 从 Lotus 下载 `filename_list_test.txt` 到同一根目录。每行前两列对应 RGB 图像和深度真值的相对路径。
3. 运行模型 README 的命令，给 `--dataset-root` 传入 `DATA_ROOT`，并指定 `--dataset NYUv2`。

```bash
curl -fL https://raw.githubusercontent.com/EnVision-Research/Lotus/main/datasets/eval/depth/data_split/nyu/labeled/filename_list_test.txt \
  -o "$DATA_ROOT/NYUv2/filename_list_test.txt"
printf '%s  %s\n' d9a47a1568b7d70a737a4bc75a49e66827b8e354219e9eee332676dbaee34a69 \
  "$DATA_ROOT/NYUv2/filename_list_test.txt" | sha256sum -c -
```

预期可定位 `NYUv2/test/kitchen_0004/rgb_0001.png` 和 `NYUv2/test/kitchen_0004/depth_0001.png`。其他数据集或评分协议以模型说明为准。
