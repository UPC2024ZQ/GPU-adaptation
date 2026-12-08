"""Rebuild the project's fixed ImageNet validation subset from Parquet shards."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

MANIFEST_SHA256 = "0bb6256649fa206dcb5608112f025b21c62a8d8c515fe9b627968a5bceb41db5"


def reconstruct(shards, manifest, output):
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Selection manifest checksum mismatch")
    selected = defaultdict(dict)
    for line in raw.splitlines():
        record = json.loads(line)
        shard, row = record["source_image_id"].split(":row")
        relative = PurePosixPath(record["relative_path"])
        if Path(shard).name != shard or relative.parts != (
            "images",
            record["sample_id"] + ".image",
        ):
            raise ValueError("Invalid path in selection manifest")
        selected[shard][int(row)] = record

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".imagenet-") as temp:
        target = Path(temp) / "bundle"
        (target / "images").mkdir(parents=True)
        for shard, pending in sorted(selected.items()):
            offset = 0
            records = sorted(pending)
            for batch in pq.ParquetFile(shards / shard).iter_batches(
                batch_size=64, columns=["image", "label"]
            ):
                end = offset + batch.num_rows
                for index in records:
                    if not offset <= index < end:
                        continue
                    record = pending.pop(index)
                    image = batch.column(0)[index - offset].as_py()["bytes"]
                    label = batch.column(1)[index - offset].as_py()
                    if (
                        label != record["label"]
                        or not image
                        or hashlib.sha256(image).hexdigest() != record["image_sha256"]
                    ):
                        raise ValueError(
                            f"Image or label mismatch in {shard} at row {index}"
                        )
                    (target / record["relative_path"]).write_bytes(image)
                offset = end
                if not pending:
                    break
            if pending:
                raise ValueError(f"Missing rows in {shard}: {sorted(pending)}")
        (target / "input_manifest.jsonl").write_bytes(raw)
        if output.exists():
            raise FileExistsError(output)
        target.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reconstruct(args.shards, args.manifest, args.output)
