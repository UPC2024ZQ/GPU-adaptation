"""Run feature matching and export HPatches predictions."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from adapter import extract, load_model, match
from common import EXCLUDED, SCHEMA, canonical_hash, manifest, save_json, sha256
from device_runtime import (
    execution_info,
    select_device,
)
from device_runtime import (
    synchronize as device_synchronize,
)
from PIL import Image


def prepare(path, edge, device):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, edge / max(w, h))
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        if (nw, nh) != (w, h):
            im = im.resize((nw, nh), Image.Resampling.BILINEAR)
        arr = np.asarray(im.convert("L").convert("RGB")).copy()
    tensor = torch.from_numpy(arr).permute(2, 0, 1).float()[None].to(device) / 255.0
    return tensor, np.array([nw / w, nh / h], dtype=float)


def original_coordinates(points, scale):
    return (points + 0.5) / scale - 0.5


class MatchingPredictor:
    """Load one matcher and run it on two prepared image tensors."""

    def __init__(self, weights, device, max_keypoints):
        self.device = device
        self.max_keypoints = max_keypoints
        self.model, self.loading_info = load_model(weights, device)

    @torch.inference_mode()
    def predict(self, image0, image1):
        device_synchronize(self.device)
        started = time.perf_counter()
        feature0 = extract(self.model, image0, self.max_keypoints)
        feature1 = extract(self.model, image1, self.max_keypoints)
        device_synchronize(self.device)
        extracted = time.perf_counter()
        matches, scores = match(
            self.model, feature0, feature1, image0.shape[-2:], image1.shape[-2:]
        )
        device_synchronize(self.device)
        finished = time.perf_counter()
        if any(
            features.descriptors.device.type != self.device.type
            for features in (feature0, feature1)
        ):
            raise RuntimeError(
                "Feature extraction did not execute on the requested device"
            )
        return (
            feature0,
            feature1,
            matches,
            scores,
            extracted - started,
            finished - extracted,
        )


def validate_against_cpu(predictor, args, x0, x1, out):
    cpu, _ = load_model(args.model, "cpu")
    f0, f1, mi, sc, *_ = predictor.predict(x0, x1)
    c0 = extract(cpu, x0.cpu(), args.max_keypoints)
    c1 = extract(cpu, x1.cpu(), args.max_keypoints)
    cm, cs = match(cpu, c0, c1, x0.shape[-2:], x1.shape[-2:])

    def compare_features(mlu, cpu):
        mk = mlu.keypoints.cpu().numpy()
        ck = cpu.keypoints.numpy()
        lookup = {tuple(p): i for i, p in enumerate(ck)}
        common = [(i, lookup[tuple(p)]) for i, p in enumerate(mk) if tuple(p) in lookup]
        if not common:
            raise RuntimeError("CPU/device keypoints have no overlap")
        a, b = np.array(common).T
        delta = float((mlu.descriptors.cpu()[a] - cpu.descriptors[b]).abs().max())
        return {
            "mlu_keypoints": len(mk),
            "cpu_keypoints": len(ck),
            "shared_coordinate_fraction": len(common) / max(len(mk), len(ck)),
            "aligned_descriptor_max_abs_error": delta,
        }

    fcheck = [compare_features(f0, c0), compare_features(f1, c1)]

    def matched_coordinates(a, b, m):
        a = a.keypoints.cpu().numpy()
        b = b.keypoints.cpu().numpy()
        return {tuple(a[i]) + tuple(b[j]) for i, j in m.cpu().tolist()}

    ms = matched_coordinates(f0, f1, mi)
    cs_set = matched_coordinates(c0, c1, cm)
    check = {
        "features": fcheck,
        "mlu_matches": len(mi),
        "cpu_matches": len(cm),
        "matched_coordinate_jaccard": len(ms & cs_set) / max(1, len(ms | cs_set)),
    }
    save_json(out / "cpu_check.json", check)
    print("CPU_CHECK", check, flush=True)
    if any(
        c["shared_coordinate_fraction"] < 0.98
        or c["aligned_descriptor_max_abs_error"] > 0.001
        for c in fcheck
    ):
        raise RuntimeError("CPU/device aligned feature validation failed")
    if check["matched_coordinate_jaccard"] < 0.97:
        raise RuntimeError("CPU/device matched coordinate agreement below 97%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-keypoints", type=int, default=1024)
    ap.add_argument("--resize", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--all-sequences", action="store_true")
    ap.add_argument(
        "--check-cpu",
        action="store_true",
        help="Compare first pair outputs to CPU, for smoke validation only",
    )
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = select_device(args.device)
    if args.limit_pairs:
        args.check_cpu = True
    if (
        min(args.max_keypoints, args.resize) <= 0
        or args.warmup < 0
        or args.limit_pairs < 0
    ):
        raise ValueError("Invalid inference settings")
    root = Path(args.dataset)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    if device.type == "mlu":
        torch.backends.mlu.matmul.allow_tf32 = False
        torch.backends.cnnl.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(8)
    torch.manual_seed(2026)

    pairs = manifest(root, args.all_sequences, args.limit_pairs)
    predictor = MatchingPredictor(args.model, device, args.max_keypoints)
    runtime = execution_info(device)
    print(
        "Strict local SuperPoint weights loaded; mutual nearest-neighbor matcher; "
        + str(device)
        + " ready.",
        flush=True,
    )
    protocol = {
        "schema": SCHEMA,
        "model": "magic-leap-community/superpoint",
        "device": str(device),
        "dtype": "float32",
        "matmul_tf32": runtime["matmul_tf32"],
        "convolution_tf32": runtime.get("cnnl_tf32", runtime.get("cudnn_tf32")),
        "batch_size_pairs": 1,
        "max_keypoints_per_image": args.max_keypoints,
        "resize_long_edge_max": args.resize,
        "upsample": False,
        "resize_interpolation": "PIL bilinear",
        "resize_coordinate_mapping": "(resized_xy+0.5)/actual_scale-0.5",
        "color": "PIL grayscale replicated to RGB after resize; float32 [0,1]",
        "nms_radius": 4,
        "detection_threshold": 0.005,
        "border_removal_distance": 4,
        "matcher": {
            "name": "mutual_nearest_neighbor",
            "descriptor_normalization": "L2",
            "nearest_metric": "maximum cosine similarity; equivalent to minimum normalized L2 distance",
            "ratio_test": False,
            "descriptor_distance_threshold": None,
            "ties": "first descriptor index returned by torch.argmax",
            "score": "(clamp(cosine_similarity,-1,1)+1)/2; not calibrated probability",
        },
        "warmup_pairs": args.warmup,
        "all_sequences": args.all_sequences,
        "excluded_sequences": [] if args.all_sequences else EXCLUDED,
        "limit_pairs": args.limit_pairs,
        "num_sequences": len(set(p["sequence"] for p in pairs)),
        "num_pairs": len(pairs),
        "feature_caching": False,
        "timing_definition": "synchronized wall time of SuperPoint(image0)+SuperPoint(image1)+mutual nearest-neighbor matching; excludes load, CPU resize, H2D, D2H, disk I/O, CPU homography estimation",
        "weights_sha256": sha256(Path(args.model) / "model.safetensors"),
        "config_sha256": sha256(Path(args.model) / "config.json"),
        "preprocessor_config_sha256": sha256(
            Path(args.model) / "preprocessor_config.json"
        ),
        "weight_loading": predictor.loading_info,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device_runtime": runtime,
            "transformers": transformers.__version__,
        },
        "implementation_sha256": {
            n: sha256(Path(__file__).parent / n)
            for n in ["adapter.py", "predict.py", "common.py", "device_runtime.py"]
        },
    }
    save_json(out / "protocol.json", protocol)
    save_json(
        out / "manifest.json",
        {"schema": SCHEMA, "protocol_sha256": canonical_hash(protocol), "pairs": pairs},
    )
    sum_extract = sum_match = 0.0
    elapsed_start = time.perf_counter()
    with torch.inference_mode():
        first = pairs[0]
        x0, _ = prepare(root / first["image0"]["path"], args.resize, device)
        x1, _ = prepare(root / first["image1"]["path"], args.resize, device)
        for _ in range(args.warmup):
            predictor.predict(x0, x1)
        if args.check_cpu:
            validate_against_cpu(predictor, args, x0, x1, out)
        with open(out / "predictions.jsonl", "w") as stream:
            for i, pair in enumerate(pairs):
                x0, s0 = prepare(root / pair["image0"]["path"], args.resize, device)
                x1, s1 = prepare(root / pair["image1"]["path"], args.resize, device)
                f0, f1, mi, sc, dt_extract, dt_match = predictor.predict(x0, x1)
                sum_extract += dt_extract
                sum_match += dt_match
                record = {
                    "pair_id": pair["pair_id"],
                    "keypoints0": original_coordinates(
                        f0.keypoints.cpu().numpy(), s0
                    ).tolist(),
                    "keypoints1": original_coordinates(
                        f1.keypoints.cpu().numpy(), s1
                    ).tolist(),
                    "matches": mi.cpu().tolist(),
                    "scores": sc.cpu().tolist(),
                }
                stream.write(
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                )
                if (i + 1) % 10 == 0 or i == 0 or i + 1 == len(pairs):
                    stream.flush()
                    print(
                        f"pairs={i + 1}/{len(pairs)}, last_matches={len(mi)}, avg_forward_ms_per_pair={(sum_extract + sum_match) / (i + 1) * 1000:.3f}",
                        flush=True,
                    )
    timing = {
        "timed_pairs": len(pairs),
        "timed_images": 2 * len(pairs),
        "feature_extraction_total_seconds": sum_extract,
        "matching_total_seconds": sum_match,
        "forward_total_seconds": sum_extract + sum_match,
        "mean_forward_ms_per_pair": (sum_extract + sum_match) / len(pairs) * 1000,
        "mean_forward_ms_per_image_equivalent": (sum_extract + sum_match)
        / (2 * len(pairs))
        * 1000,
        "run_wall_seconds_including_warmup_and_io": time.perf_counter() - elapsed_start,
    }
    save_json(
        out / "completion.json",
        {
            "num_pairs": len(pairs),
            "predictions_sha256": sha256(out / "predictions.jsonl"),
            "manifest_sha256": sha256(out / "manifest.json"),
            "timing": timing,
        },
    )
    print("INFERENCE_COMPLETE", timing, flush=True)


if __name__ == "__main__":
    main()
