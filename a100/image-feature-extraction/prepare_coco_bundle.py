"""Rebuild the fixed feature comparison subset from the COCO val2017 ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

SELECTION = Path(__file__).resolve().parent / "data" / "coco_validation_selection.jsonl"
SELECTION_SHA256 = "f71ac5867a0329d1ac795dc0e7cc78cc3a4f6ee925146a3bde36093a9813d622"


def prepare(archive, output):
    manifest = SELECTION.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != SELECTION_SHA256:
        raise ValueError(f"Selection checksum mismatch: {SELECTION}")
    if output.exists():
        raise FileExistsError(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source, TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        (bundle / "images").mkdir(parents=True)
        for line in manifest.splitlines():
            record = json.loads(line)
            name = record["source_relative_path"]
            image = source.read(f"val2017/{name}")
            if hashlib.sha256(image).hexdigest() != record["image_sha256"]:
                raise ValueError(f"Image checksum mismatch: {name}")
            (bundle / record["relative_path"]).write_bytes(image)
        (bundle / "input_manifest.jsonl").write_bytes(manifest)
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
