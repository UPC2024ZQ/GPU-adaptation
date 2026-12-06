#!/usr/bin/env python3
"""Offline FP32 watermark classification on fixed uploaded Parquet shards."""

import argparse
import hashlib
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inference"))
sys.path.insert(0, str(ROOT / "inference/vendor"))
sys.path.insert(0, str(ROOT.parents[2]))
for name in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[name] = "1"
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"
)

WEIGHT_HASHES = {
    "config.json": "3633f1d5012de4bf0ec3720944c8ead7c764786fc75d945cb517c0df62a2dbfa",
    "preprocessor_config.json": "a34861a24e781942424ad790b82bc99348404a2e64ea882de88c40905851698d",
    "pytorch_model.bin": "5e2a8ede3b9568b104dbd4341d0955447fb1260edd8ef18fa1ccc5637db54532",
}


def main():
    from output_format import (
        complete_manifest,
        file_hash,
        publish,
        read,
        require,
        write,
    )

    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--dataset",
        "--data-root",
        dest="dataset",
        type=Path,
        default=ROOT.parents[3] / "dataset/scenery_watermarks",
    )
    p.add_argument(
        "--output-root",
        "--output-dir",
        dest="output",
        type=Path,
        default=ROOT / "result/run_001",
    )
    p.add_argument("--device", default="4", help="Visible MUSA device index, or musa:N")
    p.add_argument("--runtime", choices=["native"], default="native")
    p.add_argument("--phase", choices=["full", "smoke"], default="full")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", "--max-images", type=int, default=0)
    a = p.parse_args()
    if a.batch_size != 32 or a.limit < 0:
        p.error("Require batch-size=32 and nonnegative limit")
    if a.phase == "full" and a.limit:
        p.error("Use --phase smoke for limited inference")
    if a.phase == "smoke" and not a.limit:
        a.limit = 32
    try:
        card = int(a.device.removeprefix("musa:"))
        if card < 0:
            raise ValueError()
    except ValueError:
        p.error("Device must be a nonnegative index or musa:N")
    output = a.output.resolve()
    require(not output.exists(), "Output already exists; select a new run directory")
    binding = read(ROOT / "inference/dataset_binding.json")
    frozen = read(ROOT / "inference/dataset_manifest.json")
    require(binding == frozen["binding"], "Frozen dataset binding differs from MLU590")
    expected = binding["expected_images"]
    require(0 <= a.limit < expected, "Invalid smoke limit")
    target = a.limit or expected
    labels = {int(i): v for i, v in binding["labels"].items()}
    require(labels == {0: "no_watermark", 1: "watermark"}, "Unexpected class mapping")
    weights = ROOT / "weights"
    for name, digest in WEIGHT_HASHES.items():
        require(
            file_hash(weights / name) == digest,
            "Uploaded weight/config changed: " + name,
        )
    import numpy as np
    import PIL
    import pyarrow
    import pyarrow.parquet as pq
    import torch
    import torch_musa
    import transformers
    from PIL import Image
    from transformers import AutoImageProcessor, ViTForImageClassification

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(
        torch.musa.is_available() and card < torch.musa.device_count(),
        "MUSA device unavailable",
    )
    torch.musa.set_device(card)
    device = torch.device(f"musa:{card}")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    for item in binding["files"]:
        source = a.dataset / item["file"]
        require(
            file_hash(source) == item["sha256"], "Source shard changed: " + item["file"]
        )
        pf = pq.ParquetFile(source)
        require(
            pf.metadata.num_rows == item["rows"]
            and set(pf.schema_arrow.names) == {"image", "label"},
            "Parquet shape/schema mismatch",
        )
    config = read(weights / "config.json")
    require(
        config["id2label"] == {"0": "no_watermark", "1": "watermark"}
        and config["model_type"] == "vit",
        "Wrong model configuration",
    )
    processor = AutoImageProcessor.from_pretrained(
        weights, local_files_only=True, use_fast=False
    )
    model, loading = ViTForImageClassification.from_pretrained(
        weights,
        local_files_only=True,
        use_safetensors=False,
        output_loading_info=True,
        attn_implementation="eager",
    )
    require(
        not any(
            loading.get(k)
            for k in [
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            ]
        ),
        "Checkpoint loading mismatch: " + str(loading),
    )
    model = model.eval().to(device=device, dtype=torch.float32)
    require(
        not model.training
        and all(
            v.device == device and v.dtype == torch.float32 for v in model.parameters()
        ),
        "Actual model device/dtype mismatch",
    )
    predictions = []
    samples = []
    timings = []
    total = 0.0
    global_index = 0
    wall = perf_counter()
    with torch.inference_mode():
        for shard, item in enumerate(binding["files"]):
            local_index = 0
            for record in pq.ParquetFile(a.dataset / item["file"]).iter_batches(
                batch_size=32
            ):
                images = []
                batch = []
                for row in record.to_pylist():
                    raw = row["image"]["bytes"]
                    sample = dict(
                        sample_id=f"train/shard_{shard:05d}/{local_index:06d}",
                        label=int(row["label"]),
                        source_file=item["file"],
                        row_index=local_index,
                        global_index=global_index,
                        image_sha256=hashlib.sha256(raw).hexdigest(),
                        source_image_path=row["image"].get("path"),
                    )
                    require(
                        sample == frozen["samples"][global_index],
                        "Independent MLU590 sample/GT/hash mismatch",
                    )
                    require(sample["label"] in labels and raw, "Invalid image/label")
                    if global_index < target:
                        with Image.open(io.BytesIO(raw)) as im:
                            images.append(im.convert("RGB"))
                        batch.append(sample)
                    local_index += 1
                    global_index += 1
                if not batch:
                    continue
                inputs = processor(images=images, return_tensors="pt").to(device)
                require(
                    inputs["pixel_values"].shape == (len(batch), 3, 224, 224),
                    "Preprocessing shape mismatch",
                )
                torch.musa.synchronize(card)
                tick = perf_counter()
                logits = model(**inputs).logits
                torch.musa.synchronize(card)
                elapsed = perf_counter() - tick
                total += elapsed
                require(
                    logits.shape == (len(batch), 2) and logits.device == device,
                    "Output shape/device mismatch",
                )
                require(bool(torch.isfinite(logits).all().item()), "Nonfinite logits")
                values, indices = logits.topk(2, dim=1)
                for row, rank, scores in zip(
                    batch, indices.cpu().tolist(), values.cpu().tolist(), strict=True
                ):
                    predictions.append(
                        dict(
                            sample_id=row["sample_id"],
                            prediction=rank[0],
                            topk=rank,
                            scores=scores,
                        )
                    )
                samples.extend(batch)
                timings.append(
                    dict(shard=shard, images=len(batch), forward_seconds=elapsed)
                )
                if (
                    len(samples) == len(batch)
                    or len(samples) == target
                    or len(samples) // 512 != (len(samples) - len(batch)) // 512
                ):
                    print(f"Inference {len(samples)}/{target}", flush=True)
            require(local_index == item["rows"], "Incomplete shard scan")
    require(
        global_index == expected and len(samples) == len(predictions) == target,
        "Incomplete sample coverage",
    )
    counts = dict(Counter(str(x["label"]) for x in samples))
    if not a.limit:
        require(counts == binding["class_counts"], "Class support mismatch")
    for item in binding["files"]:
        require(
            file_hash(a.dataset / item["file"]) == item["sha256"],
            "Dataset changed during inference",
        )
    for name, digest in WEIGHT_HASHES.items():
        require(file_hash(weights / name) == digest, "Weights changed during inference")
    timing = dict(
        batch_size=32,
        timed_images=target,
        forward_seconds=total,
        mean_forward_ms_per_image=total * 1000 / target,
        inference_pipeline_wall_seconds=perf_counter() - wall,
        batches=timings,
        definition="Synchronized FP32 forward only; excludes decode/preprocessing/H2D/D2H/ranking/scoring. warmup=0, first forward included. Shard tail batches are not merged.",
    )
    metadata = dict(
        model=dict(model_id="amrul-hzz/watermark_detector"),
        dataset=dict(
            id=binding["dataset_id"],
            source_split="train",
            split=binding["evaluation_split"],
            full_eval_images=expected,
        ),
        qualification="replacement_dataset_full_evaluation"
        if not a.limit
        else "smoke_subset_first_N",
        limitations=binding["limitations"],
        selection=dict(phase=a.phase, selected_images=target, expected_images=target),
        source=dict(
            frozen_dataset=binding,
            ground_truth=dict(
                kind="original_Parquet_labels_independently_matched_to_MLU590",
                source_files=binding["files"],
            ),
            model_files=WEIGHT_HASHES,
            dataset_manifest_sha256=file_hash(ROOT / "inference/dataset_manifest.json"),
            source_sha256={
                str(f.relative_to(ROOT)): file_hash(f)
                for f in [
                    ROOT / "inference.py",
                    Path(__file__),
                    ROOT / "inference/output_format.py",
                ]
            },
        ),
        preprocessing=processor.to_dict(),
        conversion=dict(ranking="native_saved_order", score_type="logits"),
        native_execution=[
            dict(
                device=str(device),
                device_name=torch.musa.get_device_name(card),
                dtype="torch.float32",
                batch_size=32,
                warmup=0,
                cpu_threads=torch.get_num_threads(),
                cpu_interop_threads=torch.get_num_interop_threads(),
                torch=torch.__version__,
                torch_musa=torch_musa.__version__,
                transformers=transformers.__version__,
                pyarrow=pyarrow.__version__,
                numpy=np.__version__,
                pillow=PIL.__version__,
                attention="eager",
                weight_loading=loading,
            )
        ],
        timing=timing,
    )
    annotation = dict(
        categories=[dict(id=i, name=labels[i]) for i in sorted(labels)],
        samples=[dict(sample_id=r["sample_id"], label=r["label"]) for r in samples],
    )
    publish(output, annotation, predictions, metadata)
    write(
        output / "dataset_manifest.json",
        dict(binding=binding, class_counts=counts, samples=samples),
    )
    write(output / "forward_timing.json", timing)
    complete_manifest(output, origin="S5000 native inference", inference_executed=True)
    write(
        output / "status.json",
        dict(
            state="completed", task="classification", images=target, device=str(device)
        ),
    )
    print(
        json.dumps({k: v for k, v in timing.items() if k != "batches"}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
