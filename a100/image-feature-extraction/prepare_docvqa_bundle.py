"""Rebuild the reference DocVQA feature input from six validation Parquet shards."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from PIL import Image

SELECTION = Path(__file__).resolve().parent / "data" / "docvqa_selection.jsonl"


def prepare(source, output):
    shards = [source / f"validation-{index:05d}-of-00006.parquet" for index in range(6)]
    manifest = SELECTION.read_bytes()
    pending = {}
    for line in manifest.splitlines():
        record = json.loads(line)
        pending[record["source_relative_path"]] = record
    if output.exists():
        raise FileExistsError(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        (bundle / "images").mkdir(parents=True)
        index = 0
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=16, columns=["questionId", "image"]
            ):
                for row in batch.to_pylist():
                    name = f"val_{row['questionId']}_{index}.png"
                    index += 1
                    record = pending.pop(name, None)
                    if record is None:
                        continue
                    image = row["image"]["bytes"]
                    expected = record["image_sha256"]
                    if hashlib.sha256(image).hexdigest() != expected:
                        with Image.open(BytesIO(image)) as opened, BytesIO() as png:
                            opened.save(png, format="PNG")
                            image = png.getvalue()
                    if hashlib.sha256(image).hexdigest() != expected:
                        raise ValueError(f"Reference image checksum mismatch: {name}")
                    (bundle / record["relative_path"]).write_bytes(image)
        if pending:
            raise ValueError(f"Missing {len(pending)} reference inputs")
        (bundle / "input_manifest.jsonl").write_bytes(manifest)
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
