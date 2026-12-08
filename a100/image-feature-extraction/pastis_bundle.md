# PASTIS-HD 特征比较输入

UniverSat 使用 PASTIS-HD 第 1 折的 SPOT 影像裁剪。固定选取 1,000 个 320×320 窗口，保留原始像素与地理坐标，控制两端特征保存和传输量。选样索引含源影像编号、内容哈希和裁剪坐标。归一化参数随项目提供。 [PASTIS-HD 数据版本](https://huggingface.co/datasets/IGNF/PASTIS-HD/tree/094ef818db3e826ac5ed611cd2ca11106fac7ed3) · [固定窗口索引](data/pastis_selection.jsonl)

在 UniverSat 的环境中，从 `a100/` 执行。

```bash
hf download IGNF/PASTIS-HD --repo-type dataset \
  --revision 094ef818db3e826ac5ed611cd2ca11106fac7ed3 \
  --include 'DATA_SPOT/PASTIS_SPOT6_RVB_1M00_2019/*.tif' \
  --local-dir dataset/pastis-source
python image-feature-extraction/prepare_pastis_bundle.py \
  --source dataset/pastis-source/DATA_SPOT/PASTIS_SPOT6_RVB_1M00_2019 \
  --output dataset/pastis_spot_bundle_1000
```

复建脚本核对源文件的哈希并为本次生成的 TIFF 写入清单。不同压缩库可能生成不同编码字节。两端使用同一个生成包，按模型页启动推理，然后比较这两次运行的特征。
