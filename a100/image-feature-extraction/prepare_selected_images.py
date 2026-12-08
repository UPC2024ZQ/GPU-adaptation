"""Copy the exact original images referenced by a fixed selection manifest."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


def prepare(source, selection, output):
    source = source.resolve(strict=True)
    if output.exists():
        raise FileExistsError(output)
    raw_manifest = selection.read_bytes()
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        (bundle / "images").mkdir(parents=True)
        for line in raw_manifest.splitlines():
            record = json.loads(line)
            image_path = (source / record["source_relative_path"]).resolve(strict=True)
            relative_output = PurePosixPath(record["relative_path"])
            if not image_path.is_relative_to(source) or relative_output.parts != (
                "images",
                f"{record['sample_id']}.image",
            ):
                raise ValueError(f"Invalid image path for sample {record['sample_id']}")
            image = image_path.read_bytes()
            if hashlib.sha256(image).hexdigest() != record["image_sha256"]:
                raise ValueError(f"Image checksum mismatch: {image_path}")
            with (bundle / relative_output.as_posix()).open("xb") as handle:
                handle.write(image)
        (bundle / "input_manifest.jsonl").write_bytes(raw_manifest)
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.selection, args.output)
