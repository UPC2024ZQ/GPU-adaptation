"""Prepare the ImageNet-1K validation Arrow dataset from release Parquet shards."""

import argparse
from pathlib import Path

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()

    validation = args.output / "validation"
    if validation.exists():
        raise FileExistsError(f"Choose a new validation output: {validation}")
    shards = [args.shards / f"validation-{i:05d}-of-00014.parquet" for i in range(14)]
    missing = [str(path) for path in shards if not path.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))

    dataset = load_dataset(
        "parquet",
        data_files={"validation": [str(path) for path in shards]},
        split="validation",
        cache_dir=str(args.cache_dir),
    )
    if len(dataset) != 50000 or len(set(dataset["label"])) != 1000:
        raise ValueError("Expected 50,000 validation images and 1,000 classes")
    dataset.save_to_disk(str(validation))
    print(f"Saved {len(dataset):,} validation images to {validation}")


if __name__ == "__main__":
    main()
