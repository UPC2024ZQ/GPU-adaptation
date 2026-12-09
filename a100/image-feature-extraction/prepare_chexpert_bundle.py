"""Prepare the feature comparison bundle from CheXpert-v1.0-small valid.csv."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

MANIFEST_SHA256 = "8a397add20e65a53e9340a134d13f5766600cf0d4bd0c9fb2d5fe4aec8e0ed9a"


def prepare(source, output):
    with (source / "valid.csv").open(newline="", encoding="utf-8-sig") as handle:
        paths = [PurePosixPath(row["Path"]) for row in csv.DictReader(handle)]
    if len(paths) != 234 or len(set(paths)) != 234:
        raise ValueError("Expected 234 unique paths in CheXpert-v1.0-small valid.csv")
    if output.exists():
        raise FileExistsError(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        (bundle / "images").mkdir(parents=True)
        records = []
        for path in paths:
            if path.parts[:2] != ("CheXpert-v1.0-small", "valid") or ".." in path.parts:
                raise ValueError(f"Invalid CheXpert validation path: {path}")
            relative = PurePosixPath(*path.parts[2:]).as_posix()
            image = (source / "valid" / relative).read_bytes()
            digest = hashlib.sha256(image).hexdigest()
            sample_id = (
                "img_"
                + hashlib.sha256(f"{relative}\n{digest}".encode()).hexdigest()[:32]
            )
            target = f"images/{sample_id}.image"
            (bundle / target).write_bytes(image)
            records.append(
                dict(
                    sample_id=sample_id,
                    relative_path=target,
                    image_sha256=digest,
                    source_relative_path=relative,
                )
            )

        records.sort(key=lambda row: (row["image_sha256"], row["source_relative_path"]))
        manifest = "".join(json.dumps(row) + "\n" for row in records).encode("utf-8")
        if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
            raise ValueError(
                "The validation image contents differ from the reference bundle"
            )
        (bundle / "input_manifest.jsonl").write_bytes(manifest)
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
