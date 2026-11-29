#!/usr/bin/env python3
"""Evaluate the released PickScore checkpoint as a non-acceptance diagnostic.

The official paper reference is a mean over three independently trained runs,
so this runner deliberately does not claim strict same-checkpoint validation.
"""

from __future__ import annotations
from model_paths import legacy as _legacy, legacy_str as _legacy_str, relative as _relative, revision as _revision, weight as _weight, result as _result

import argparse
import hashlib
import io
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


ROOT = _legacy('/data/zhoujianjie')
SPEC_PATH = _legacy('/data/zhoujianjie/environment_setup/pickscore_spec_fixed.json')
RESULT_PATH = _legacy('/data/zhoujianjie/results/pickscore_pickapic_v1_diagnostic/summary.json')


FORWARD_TIMES = {}

def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-rows-per-split", type=int)
    parser.add_argument("--output", type=Path, default=RESULT_PATH)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(path: Path) -> str:
    return _revision(str(path),status=False).strip()


def receipt(relative: str) -> dict[str, Any]:
    path = ROOT / relative / "download_receipt.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def preflight() -> tuple[dict[str, Any], dict[str, Any]]:
    import pyarrow.parquet as pq

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    manifest_path = ROOT / spec["dataset"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    for key in ("model", "processor"):
        item = spec[key]
        downloaded = receipt(item["local_dir"])
        if (downloaded.get("model_id"), downloaded.get("revision")) != (
            item["model_id"],
            item["revision"],
        ):
            errors.append(f"{key} ID/revision mismatch")

    dataset = spec["dataset"]
    if manifest.get("status") != "verified_eval_only":
        errors.append("evaluation-only dataset manifest missing or invalid")
    if manifest.get("dataset_revision") != dataset["revision"]:
        errors.append("dataset revision mismatch")
    if manifest.get("train_payload_downloaded") is not False:
        errors.append("manifest does not prove train_payload_downloaded=false")

    verified_splits: dict[str, Any] = {}
    for split in dataset["splits"]:
        split_manifest = manifest.get("splits", {}).get(split, {})
        relative_path = split_manifest.get("path")
        path = ROOT / dataset["local_root"] / str(relative_path)
        if not path.is_file():
            errors.append(f"{split} parquet missing")
            continue
        rows = pq.ParquetFile(path).metadata.num_rows
        actual_hash = sha256(path)
        if rows != dataset["rows_per_split"]:
            errors.append(f"{split} row count mismatch")
        if actual_hash != split_manifest.get("sha256"):
            errors.append(f"{split} SHA-256 mismatch")
        verified_splits[split] = {
            "path": str(_relative(path,ROOT)),
            "rows": rows,
            "sha256": actual_hash,
        }

    evaluator = spec["evaluator"]
    evaluator_root = ROOT / evaluator["local_dir"]
    actual_commit = git_head(evaluator_root) if evaluator_root.is_dir() else None
    if actual_commit != evaluator["commit"]:
        errors.append("official evaluator commit mismatch")

    model_file = ROOT / spec["model"]["local_dir"] / "model.safetensors"
    if not model_file.is_file():
        errors.append("model.safetensors missing")

    metric = spec["metrics"]["tie-aware preference accuracy"]
    if metric["same_checkpoint_reference_percent"] is not None:
        errors.append("diagnostic scope changed unexpectedly: same-checkpoint reference is present")

    mapping = {
        "evaluation_scope": "diagnostic_only_not_official_acceptance",
        "checkpoint": f"{spec['model']['model_id']}@{spec['model']['revision']}",
        "processor": f"{spec['processor']['model_id']}@{spec['processor']['revision']}",
        "dataset": f"{dataset['current_official_link']}@{dataset['revision']}",
        "splits": verified_splits,
        "protocol": spec["protocol"],
        "reference": {
            "paper_three_seed_mean_percent": metric["official_paper_reference_percent"],
            "same_checkpoint_reference_percent": None,
        },
        "strict_acceptance_eligible": False,
        "preflight_status": "PASS_DIAGNOSTIC" if not errors else "HARD_FAIL",
        "errors": errors,
    }
    print("PREFLIGHT model-to-dataset-to-reference mapping", flush=True)
    print(json.dumps(mapping, indent=2, ensure_ascii=False), flush=True)
    if errors:
        raise SystemExit(2)
    return spec, mapping


def batches(values: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def load_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    columns = ["caption", "jpg_0", "jpg_1", "label_0"]
    table = pq.read_table(path, columns=columns)
    if limit is not None:
        table = table.slice(0, limit)
    return table.to_pylist()


def labels(rows: list[dict[str, Any]]) -> list[str]:
    result = []
    for row in rows:
        if row["label_0"] == 0.5:
            result.append("tie")
        elif row["label_0"] == 1:
            result.append("0")
        else:
            result.append("1")
    return result


def accuracy(probabilities: list[tuple[float, float]], rows: list[dict[str, Any]], threshold: float) -> float:
    scores = []
    for label, (prob_0, prob_1) in zip(labels(rows), probabilities):
        if abs(prob_1 - prob_0) <= threshold:
            prediction = "tie"
        elif prob_0 > prob_1:
            prediction = "0"
        else:
            prediction = "1"
        if prediction == label:
            scores.append(1.0)
        elif "tie" in (prediction, label):
            scores.append(0.5)
        else:
            scores.append(0.0)
    return sum(scores) / len(scores)


def infer_split(rows: list[dict[str, Any]], model: Any, processor: Any, device: Any, batch_size: int, split: str) -> list[tuple[float, float]]:
    import torch
    from PIL import Image

    probabilities: list[tuple[float, float]] = []
    processed = 0
    started = time.monotonic()
    for group in batches(rows, batch_size):
        images = []
        captions = []
        for row in group:
            images.extend(
                [
                    Image.open(io.BytesIO(row["jpg_0"])).convert("RGB"),
                    Image.open(io.BytesIO(row["jpg_1"])).convert("RGB"),
                ]
            )
            captions.append(row["caption"])

        image_inputs = processor(
            images=images,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(device)
        text_inputs = processor(
            text=captions,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(device)
        torch.cuda.synchronize(); tick = time.perf_counter()
        with torch.inference_mode():
            image_features = model.get_image_features(**image_inputs)
            text_features = model.get_text_features(**text_inputs)
            image_features = image_features / torch.linalg.vector_norm(image_features, dim=-1, keepdim=True)
            text_features = text_features / torch.linalg.vector_norm(text_features, dim=-1, keepdim=True)
            paired_images = image_features.reshape(len(group), 2, -1)
            scores = model.logit_scale.exp() * torch.einsum("bd,bkd->bk", text_features, paired_images)
            batch_probabilities = torch.softmax(scores, dim=-1).float().cpu().tolist()
        torch.cuda.synchronize()
        FORWARD_TIMES[split] = FORWARD_TIMES.get(split, 0.0) + time.perf_counter()-tick
        probabilities.extend((float(pair[0]), float(pair[1])) for pair in batch_probabilities)
        processed += len(group)
        elapsed = time.monotonic() - started
        print(
            f"{split}: {processed}/{len(rows)} pairs ({processed / max(elapsed, 1e-6):.2f} pairs/s)",
            flush=True,
        )
    path = RESULT_PATH.parent / (split + '_predictions.json')
    path.write_text(json.dumps({'labels':labels(rows),'probabilities':probabilities}))
    return probabilities


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    spec, mapping = preflight()
    if args.preflight_only:
        print("Diagnostic preflight passed. No GPU evaluation started.")
        return
    if args.max_rows_per_split is None and args.output.is_file() and not args.force:
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("status") == "completed_diagnostic_only":
            print(f"SKIP completed diagnostic: {args.output}")
            return

    import torch
    from transformers import AutoModel, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the full diagnostic run")
    device = torch.device("cuda:0")
    model_dir = ROOT / spec["model"]["local_dir"]
    processor_dir = ROOT / spec["processor"]["local_dir"]
    print(f"Loading processor from {processor_dir}", flush=True)
    processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    print(f"Loading model from {model_dir}", flush=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)

    split_rows = {
        split: load_rows(
            ROOT
            / spec["dataset"]["local_root"]
            / json.loads((ROOT / spec["dataset"]["manifest"]).read_text(encoding="utf-8"))["splits"][split]["path"],
            args.max_rows_per_split,
        )
        for split in spec["dataset"]["splits"]
    }
    run_started_at = now()
    started = time.monotonic()
    validation_probabilities = infer_split(
        split_rows["validation_unique"], model, processor, device, args.batch_size, "validation_unique"
    )
    thresholds = [float(value) for value in spec["protocol"]["thresholds"]]
    validation_scores = [
        accuracy(validation_probabilities, split_rows["validation_unique"], threshold)
        for threshold in thresholds
    ]
    best_index = max(range(len(thresholds)), key=validation_scores.__getitem__)
    best_threshold = thresholds[best_index]
    test_probabilities = infer_split(
        split_rows["test_unique"], model, processor, device, args.batch_size, "test_unique"
    )
    test_score = accuracy(test_probabilities, split_rows["test_unique"], best_threshold)
    paper_mean = spec["metrics"]["tie-aware preference accuracy"]["official_paper_reference_percent"]
    measured_percent = test_score * 100.0
    result = {
        "status": "completed_diagnostic_only",
        "started_at": run_started_at,
        "completed_at": now(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "forward_seconds_by_split":FORWARD_TIMES,
        "preflight": mapping,
        "run": {
            "batch_size": args.batch_size,
            "rows_per_split": {key: len(value) for key, value in split_rows.items()},
            "device": str(device),
            "torch_version": torch.__version__,
        },
        "validation": {
            "thresholds": thresholds,
            "tie_aware_accuracy": validation_scores,
            "best_threshold": best_threshold,
            "best_accuracy_percent": round(validation_scores[best_index] * 100.0, 4),
        },
        "test": {
            "tie_aware_accuracy_percent": round(measured_percent, 4),
            "paper_three_seed_mean_percent": paper_mean,
            "diagnostic_gap_percentage_points": round(measured_percent - paper_mean, 4),
        },
        "acceptance": {
            "strict_official_acceptance": False,
            "reason": "The paper reference is a three-training-seed mean; no same-checkpoint reference is published.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
