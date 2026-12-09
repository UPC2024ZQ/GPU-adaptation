"""Build the fixed PASTIS-HD SPOT input by cropping the recorded source windows."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import rasterio
from rasterio.windows import Window

DATA = Path(__file__).resolve().parent / "data"


def prepare(source, output):
    records = [
        json.loads(line)
        for line in (DATA / "pastis_selection.jsonl").read_bytes().splitlines()
    ]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    checked_patches = set()
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        (bundle / "images").mkdir(parents=True)
        for record in records:
            patch = record["source_patch_id"]
            source_file = source / f"SPOT6_RVB_1M00_2019_{patch}.tif"
            if patch not in checked_patches:
                digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
                if digest != record["source_sha256"]:
                    raise ValueError(f"Source hash mismatch: {source_file}")
                checked_patches.add(patch)
            window = Window(*record["window_xywh"])
            target = bundle / record["relative_path"]
            with rasterio.open(source_file) as image:
                profile = image.profile.copy()
                profile.pop("blockxsize", None)
                profile.pop("blockysize", None)
                profile.update(
                    width=int(window.width),
                    height=int(window.height),
                    transform=image.window_transform(window),
                    tiled=False,
                    compress="deflate",
                )
                with rasterio.open(target, "w", **profile) as destination:
                    destination.write(image.read(window=window))
            record["image_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()

        with (bundle / "input_manifest.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        (bundle / "normalization.json").write_bytes(
            (DATA / "pastis_normalization.json").read_bytes()
        )
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
