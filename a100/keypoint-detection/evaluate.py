#!/usr/bin/env python3
"""Unified CPU evaluation: COCO human pose and HPatches feature matching.
Does not load models. Dataset adapters and inference stay inside each model.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

POSE_TASK = "coco_pose_gt_boxes"
POSE_ANNOTATION = "annotations/person_keypoints_val2017.json"
MATCH_SCHEMA = "hpatches-matching-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def selected_instances(annotation, image_ids):
    selected = set(image_ids)
    return sorted(
        (
            a
            for a in annotation["annotations"]
            if a["image_id"] in selected
            and a["category_id"] == 1
            and not a.get("iscrowd", 0)
            and a["num_keypoints"] > 0
        ),
        key=lambda a: (a["image_id"], a["id"]),
    )


def evaluate_pose(bundle, dataset):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    bundle = Path(bundle)
    protocol_path = bundle / "protocol.json"
    protocol = read(protocol_path)
    require(
        protocol["state"] == "completed" and protocol["task"] == POSE_TASK,
        "Inference is incomplete or protocol task differs",
    )
    annotation_path = Path(dataset) / POSE_ANNOTATION
    require(
        file_hash(annotation_path) == protocol["annotation"]["sha256"],
        "Annotation hash mismatch",
    )
    prediction_path = bundle / "predictions.json"
    require(
        file_hash(prediction_path) == protocol["predictions_sha256"],
        "Prediction hash mismatch",
    )
    annotation = read(annotation_path)
    image_ids = protocol["image_ids"]
    selected = set(image_ids)
    require(selected <= {i["id"] for i in annotation["images"]}, "Unknown image IDs")
    joint_indices = protocol.get("joint_indices", list(range(17)))
    require(
        joint_indices in (list(range(17)), list(range(13))), "Unsupported joint subset"
    )
    require(len(selected) == len(image_ids), "Duplicate image selection")
    expected = selected_instances(annotation, selected)
    require(
        protocol["selected_annotation_ids"] == [a["id"] for a in expected],
        "Selected GT instance IDs mismatch",
    )
    predictions = read(prediction_path)
    lookup = {a["id"]: a for a in expected}
    ids = [p["annotation_id"] for p in predictions]
    require(
        len(ids) == len(set(ids)) == len(expected) and set(ids) == set(lookup),
        "Prediction and GT instance coverage differ",
    )
    for prediction in predictions:
        target = lookup[prediction["annotation_id"]]
        require(
            prediction["image_id"] == target["image_id"]
            and prediction["category_id"] == 1,
            "Image/category mismatch",
        )
        keypoints = prediction["keypoints"]
        require(
            len(keypoints) == len(joint_indices) * 3
            and all(math.isfinite(v) for v in keypoints),
            "Expected finite keypoints in the declared joint subset",
        )
        require(math.isfinite(prediction["score"]), "Invalid instance score")
    require(
        protocol["timing"]["timed_instances"] == len(expected),
        "Timing coverage differs",
    )
    ground_truth = COCO(str(annotation_path))
    if len(joint_indices) != 17:
        for category in ground_truth.dataset["categories"]:
            if category["id"] == 1:
                category["keypoints"] = [
                    category["keypoints"][i] for i in joint_indices
                ]
                category["skeleton"] = []
        for target in ground_truth.dataset["annotations"]:
            points = target["keypoints"]
            target["keypoints"] = [
                v for i in joint_indices for v in points[3 * i : 3 * i + 3]
            ]
            target["num_keypoints"] = sum(v > 0 for v in target["keypoints"][2::3])
        ground_truth.createIndex()
    detections = ground_truth.loadRes(predictions)
    evaluator = COCOeval(ground_truth, detections, "keypoints")
    evaluator.params.imgIds = image_ids
    evaluator.params.catIds = [1]
    evaluator.params.kpt_oks_sigmas = evaluator.params.kpt_oks_sigmas[joint_indices]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = [
        "AP",
        "AP50",
        "AP75",
        "AP_medium",
        "AP_large",
        "AR",
        "AR50",
        "AR75",
        "AR_medium",
        "AR_large",
    ]
    metrics = {
        name: float(value) if value >= 0 else None
        for name, value in zip(names, evaluator.stats)
    }
    hits, count = 0, 0
    for prediction in predictions:
        target = lookup[prediction["annotation_id"]]
        scale = max(target["bbox"][2:])
        for destination, source in enumerate(joint_indices):
            tx, ty, visibility = target["keypoints"][source * 3 : source * 3 + 3]
            if visibility > 0:
                px, py, _ = prediction["keypoints"][
                    destination * 3 : destination * 3 + 3
                ]
                hits += math.hypot(px - tx, py - ty) <= 0.2 * scale
                count += 1
    metrics["PCK_bboxmax_0.2"] = hits / count if count else None
    result = dict(
        task=POSE_TASK,
        benchmark=protocol.get("benchmark", "COCO17_GT_boxes"),
        model=protocol["model"],
        metric_unit="fraction",
        metrics=metrics,
        timing=protocol["timing"],
        scope=dict(images=len(image_ids), instances=len(expected)),
        protocol_sha256=file_hash(protocol_path),
        evaluator=dict(
            name="pycocotools.COCOeval",
            version=importlib.metadata.version("pycocotools"),
        ),
        qualification=(
            "COCO upper-body13; GT-person crop plus detector alignment ROI; no flip test"
            if len(joint_indices) == 13
            else "COCO17; GT boxes; single-scale; no flip test; no pose NMS"
        ),
        limitations=["Uses GT person crops; full-scene detector quality is unmeasured."]
        + (
            [
                "Only COCO upper-body13 joints are supported; AP is not directly comparable with COCO17."
            ]
            if len(joint_indices) == 13
            else []
        ),
    )
    write(bundle / "metrics.json", result)
    return result


EXCLUDED = [
    "i_contruction",
    "i_crownnight",
    "i_dc",
    "i_pencils",
    "i_whitebuilding",
    "v_artisans",
    "v_astronautis",
    "v_talent",
]


def canonical_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def image_metadata(root, path):
    from PIL import Image

    with Image.open(path) as image:
        size = list(image.size)
    return {
        "path": str(path.relative_to(root)),
        "size": size,
        "sha256": file_hash(path),
    }


def matching_manifest(root, all_sequences=False, limit=0):
    import numpy as np

    root = Path(root)
    folders = sorted(
        path
        for path in root.iterdir()
        if path.is_dir()
        and path.name.startswith(("i_", "v_"))
        and (all_sequences or path.name not in EXCLUDED)
    )
    require(folders, f"No HPatches sequences under {root}")
    pairs = []
    for folder in folders:
        first = image_metadata(root, folder / "1.ppm")
        group = "illumination" if folder.name.startswith("i_") else "viewpoint"
        for index in range(2, 7):
            second = image_metadata(root, folder / f"{index}.ppm")
            path = folder / f"H_1_{index}"
            matrix = np.loadtxt(path).reshape(3, 3)
            require(
                np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) >= 1e-12,
                f"Invalid homography: {path}",
            )
            pairs.append(
                dict(
                    pair_id=f"{folder.name}/1-{index}",
                    sequence=folder.name,
                    group=group,
                    image0=first,
                    image1=second,
                    H_0to1=matrix.tolist(),
                    homography_sha256=file_hash(path),
                )
            )
            if len(pairs) == limit:
                return pairs

    expected = 580 if all_sequences else 540
    require(
        len(pairs) == expected,
        f"Expected {expected} pairs, found {len(pairs)}; incomplete/different HPatches dataset",
    )
    return pairs


THRESHOLDS = (1, 3, 5)
RANSAC = {
    "method": "cv2.RANSAC",
    "reprojection_threshold_px": 3.0,
    "max_iterations": 10000,
    "confidence": 0.999,
    "seed": 2026,
}


def project(points, H):
    import numpy as np

    p = np.column_stack((points, np.ones(len(points)))) @ H.T
    valid = np.isfinite(p).all(axis=1) & (np.abs(p[:, 2]) > 1e-12)
    out = np.full((len(points), 2), np.inf)
    out[valid] = p[valid, :2] / p[valid, 2, None]
    return out


def auc(errors, threshold):
    import numpy as np

    errors = np.sort(np.asarray(errors, dtype=float))
    recall = np.arange(1, len(errors) + 1, dtype=float) / len(errors)
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, recall]
    idx = np.searchsorted(errors, threshold, side="right")
    x = np.r_[errors[:idx], threshold]
    y = np.r_[recall[:idx], recall[idx - 1]]
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2) / threshold)


def validate_prediction(pred, pair):
    import numpy as np

    if pred.get("pair_id") != pair["pair_id"]:
        raise ValueError("Prediction pair order/ID mismatch")
    pts = []
    for name in ("keypoints0", "keypoints1"):
        p = np.asarray(pred[name], dtype=np.float64)
        if p.size == 0:
            p = p.reshape(0, 2)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError(f"Invalid {name}: {pair['pair_id']}")
        pts.append(p)
    raw = np.asarray(pred["matches"])
    if raw.size == 0:
        raw = raw.reshape(0, 2)
    if (
        raw.ndim != 2
        or raw.shape[1] != 2
        or (raw.size and (not np.issubdtype(raw.dtype, np.integer)))
    ):
        raise ValueError("Matches must be integer Nx2 indices")
    raw = raw.astype(np.int64)
    for i in (0, 1):
        if len(raw) and (
            (raw[:, i] < 0).any()
            or (raw[:, i] >= len(pts[i])).any()
            or len(np.unique(raw[:, i])) != len(raw)
        ):
            raise ValueError("Out-of-range or non-bijective matches")
    scores = np.asarray(pred["scores"], dtype=float)
    if (
        scores.shape != (len(raw),)
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError("Invalid match confidence scores")
    return pts[0], pts[1], raw


def score_pair(pred, pair):
    import cv2
    import numpy as np

    k0, k1, matches = validate_prediction(pred, pair)
    p0 = k0[matches[:, 0]]
    p1 = k1[matches[:, 1]]
    H = np.array(pair["H_0to1"])
    # Forward transfer error in the ORIGINAL second image pixels.
    distance = np.linalg.norm(project(p0, H) - p1, axis=1)
    correct = {str(t): int(np.count_nonzero(distance <= t)) for t in THRESHOLDS}
    error = float("inf")
    inliers = 0
    status = "insufficient_matches"
    if len(matches) >= 4:
        cv2.setRNGSeed(RANSAC["seed"])
        estimated, inlier = cv2.findHomography(
            p0,
            p1,
            cv2.RANSAC,
            RANSAC["reprojection_threshold_px"],
            maxIters=RANSAC["max_iterations"],
            confidence=RANSAC["confidence"],
        )
        if (
            estimated is not None
            and np.isfinite(estimated).all()
            and abs(np.linalg.det(estimated)) > 1e-12
        ):
            w, h = pair["image0"]["size"]
            corners = np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float
            )
            error = float(
                np.linalg.norm(
                    project(corners, estimated) - project(corners, H), axis=1
                ).mean()
            )
            status = "ok" if np.isfinite(error) else "invalid_projection"
            inliers = int(inlier.sum()) if inlier is not None else 0
        else:
            status = "homography_failed"
    return {
        "pair_id": pair["pair_id"],
        "group": pair["group"],
        "num_keypoints0": len(k0),
        "num_keypoints1": len(k1),
        "num_matches": len(matches),
        "correct_matches": correct,
        "precision": {
            str(t): correct[str(t)] / len(matches) if len(matches) else 0.0
            for t in THRESHOLDS
        },
        "homography_corner_error_px": error if np.isfinite(error) else None,
        "ransac_inliers": inliers,
        "status": status,
    }


def aggregate(rows):
    import numpy as np

    if not rows:
        raise ValueError("No pairs to aggregate")
    errors = [
        r["homography_corner_error_px"]
        if r["homography_corner_error_px"] is not None
        else float("inf")
        for r in rows
    ]
    total = sum(r["num_matches"] for r in rows)
    return {
        "num_pairs": len(rows),
        "zero_match_pairs": sum(r["num_matches"] == 0 for r in rows),
        "homography_estimation_failures": sum(r["status"] != "ok" for r in rows),
        "mean_matches_per_pair": total / len(rows),
        "matching_precision_macro": {
            str(t): float(np.mean([r["precision"][str(t)] for r in rows]))
            for t in THRESHOLDS
        },
        "matching_precision_micro": {
            str(t): sum(r["correct_matches"][str(t)] for r in rows) / total
            if total
            else 0.0
            for t in THRESHOLDS
        },
        "homography_success_rate": {
            str(t): float(np.mean(np.asarray(errors) <= t)) for t in THRESHOLDS
        },
        "homography_auc": {str(t): auc(errors, t) for t in THRESHOLDS},
    }


def evaluate_matching(run, dataset):
    import cv2

    run = Path(run)
    bundle_path = run / "manifest.json"
    bundle = read(bundle_path)
    protocol = read(run / "protocol.json")
    protocol_hash = canonical_hash(protocol)
    require(
        bundle["schema"] == MATCH_SCHEMA and bundle["protocol_sha256"] == protocol_hash,
        "Schema/protocol mismatch",
    )
    expected = matching_manifest(
        dataset, protocol["all_sequences"], protocol["limit_pairs"]
    )
    require(
        expected == bundle["pairs"],
        "Dataset content/coverage differs from inference manifest",
    )
    prediction_path = run / "predictions.jsonl"
    completion = read(run / "completion.json")
    require(
        completion["predictions_sha256"] == file_hash(prediction_path)
        and completion["manifest_sha256"] == file_hash(bundle_path),
        "Predictions/manifest changed since inference completion",
    )
    predictions = [
        json.loads(line)
        for line in prediction_path.read_text().splitlines()
        if line.strip()
    ]
    require(
        len(predictions) == completion["num_pairs"] == len(expected),
        "Missing/extra predictions; refusing to score partial inference",
    )
    cv2.setNumThreads(1)
    rows = [score_pair(pred, pair) for pred, pair in zip(predictions, expected)]
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    metrics = {
        "schema": MATCH_SCHEMA,
        "scope": "smoke" if protocol["limit_pairs"] else "full",
        "dataset": "HPatches",
        "protocol_sha256": protocol_hash,
        "metric_units": "fractions in [0,1]; multiply by 100 for percent",
        "matching_error": "forward GT homography transfer error in original image1 pixels",
        "homography_error": "mean estimated-vs-GT projected four image0 corner distance in original image1 pixels",
        "ransac": RANSAC,
        "opencv_version": cv2.__version__,
        "overall": aggregate(rows),
        "groups": {
            name: aggregate(groups[name])
            for name in ("illumination", "viewpoint")
            if name in groups
        },
        "timing": completion["timing"],
        "protocol": protocol,
    }
    write(run / "pair_metrics.json", rows)
    write(run / "metrics.json", metrics)
    return metrics


def default_dataset(task):
    project = Path(__file__).resolve().parents[1]
    if task == "pose":
        paths = ("Datasets/COCO2017", "dataset/coco2017", "dataset/COCO2017")
    else:
        paths = (
            "Datasets/hpatches-sequences-release",
            "dataset/hpatches-sequences-release",
        )
    candidates = [project / path for path in paths]
    return next((path for path in candidates if path.is_dir()), candidates[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--task", choices=("auto", "pose", "matching"), default="auto")
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()

    run = (args.run_dir or args.bundle).resolve()
    manifest = run / "inference_output.json"
    if args.run_dir:
        require(
            manifest.is_file(),
            "Missing inference_output.json; use --bundle for native legacy outputs",
        )
    output = read(manifest) if manifest.exists() else None
    if output:
        require(output.get("state") == "completed", "Incomplete inference manifest")
        require(output.get("bundles") == ["."], "Expected one model-native bundle")

    protocol = read(run / "protocol.json")
    if protocol.get("schema") == MATCH_SCHEMA:
        task, evaluate = "matching", evaluate_matching
    elif protocol.get("task") == POSE_TASK:
        task, evaluate = "pose", evaluate_pose
    else:
        raise ValueError("Unsupported evaluation protocol")
    require(args.task in ("auto", task), "Requested task differs from native protocol")
    if output:
        require(output.get("task") == task, "Manifest/native task mismatch")
    dataset = (args.dataset or default_dataset(task)).resolve()
    result = evaluate(run, dataset)
    summary = dict(
        state="completed",
        task=task,
        results=[
            dict(
                bundle=str(run),
                metrics=result.get("metrics", result.get("overall")),
                scope=result.get("scope"),
            )
        ],
        evaluator_sha256=file_hash(__file__),
    )
    write(run / "evaluation_summary.json", summary)
    print(
        json.dumps(
            dict(state="completed", task=task, result=str(run / "metrics.json")),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
