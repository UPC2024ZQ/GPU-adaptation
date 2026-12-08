"""MediaPipe Pose Estimation inference and COCO prediction export."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from common import file_hash, read, require, selected_instances, write
from device_runtime import device_name, execution_info, select_device
from device_runtime import synchronize as device_synchronize
from PIL import Image
from qualcomm_adapters import crop_image, decode_media, load_media, rotated_media_rois


class MediaPipePredictor:
    """Load the model once and run pose inference on supplied RGB images and XYWH boxes."""

    def __init__(self, model_dir, device):
        self.device = device
        model, detector = load_media(model_dir)
        self.detector = detector.to(device).eval()
        with torch.inference_mode():
            outputs = self.detector(torch.zeros(1, 3, 128, 128, device=device))
        require(
            all(tensor.device.type == device.type for tensor in outputs),
            "Detector did not execute on the requested device",
        )
        self.detector.load_anchors(
            str(
                Path(__file__).with_name("MediaPipePyTorch-master") / "anchors_pose.npy"
            )
        )
        self.model = model.eval().to(device)
        self.detector_seconds = 0.0
        self.roi_fallbacks = 0

    @torch.inference_mode()
    def predict(self, images, boxes):
        prepared = [
            crop_image(image, box, "mediapipe")
            for image, box in zip(images, boxes, strict=True)
        ]
        crops, transforms = map(list, zip(*prepared))
        detector_pixels = torch.nn.functional.interpolate(
            torch.stack(crops), size=(128, 128), mode="bilinear", align_corners=False
        ).to(self.device)
        device_synchronize(self.device)
        started = perf_counter()
        raw_outputs = self.detector(detector_pixels)
        device_synchronize(self.device)
        self.detector_seconds += perf_counter() - started
        pixels, transforms, fallbacks = rotated_media_rois(
            self.detector, self.model.landmark, raw_outputs, crops, transforms
        )
        self.roi_fallbacks += fallbacks
        pixels = pixels.to(self.device)

        device_synchronize(self.device)
        started = perf_counter()
        outputs = self.model(pixels)
        device_synchronize(self.device)
        seconds = perf_counter() - started
        require(
            outputs[1].device.type == self.device.type
            and outputs[1].shape == (len(images), 25, 4),
            "Unexpected MediaPipe output",
        )
        return decode_media(outputs, transforms), seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("/coco"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-images", type=int, default=0, help="0 selects all COCO validation images"
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    require(
        args.batch_size > 0 and args.max_images >= 0,
        "Invalid batch size or image limit",
    )

    args.output.mkdir(parents=True, exist_ok=False)
    joint_indices = list(range(13))
    annotation_path = args.dataset / "annotations/person_keypoints_val2017.json"
    annotation = read(annotation_path)
    category = next(c for c in annotation["categories"] if c["id"] == 1)
    require(
        category["keypoints"]
        == [
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ],
        "Unexpected annotation joint order",
    )
    image_lookup = {image["id"]: image for image in annotation["images"]}
    require(len(image_lookup) == 5000, "Expected COCO val2017")
    image_ids = sorted(image_lookup)
    if args.max_images:
        eligible = {a["image_id"] for a in selected_instances(annotation, image_ids)}
        image_ids = [i for i in image_ids if i in eligible][: args.max_images]
    instances = selected_instances(annotation, image_ids)
    require(instances, "Empty evaluation selection")
    if not args.max_images:
        require(len(instances) == 6352, "Unexpected full evaluation scope")
    for image_id in image_ids:
        require(
            (args.dataset / "val2017" / image_lookup[image_id]["file_name"]).is_file(),
            f"Missing COCO image {image_id}",
        )
    for instance in instances:
        require(instance["bbox"][2] > 0 and instance["bbox"][3] > 0, "Invalid GT box")

    device = select_device(args.device)
    predictor = MediaPipePredictor(args.model_dir, device)
    model_id = read(Path(__file__).with_name("model_config.json"))["model_id"]
    model_files = {}
    for name in (
        "blazepose_landmark.pth",
        "blazepose.pth",
        "MediaPipePyTorch-master/blazepose_landmark.py",
        "MediaPipePyTorch-master/blazebase.py",
    ):
        path = args.model_dir / name
        model_files[name] = file_hash(
            path if path.exists() else Path(__file__).parent / name
        )
    protocol = dict(
        task="coco_pose_gt_boxes",
        state="running",
        model=dict(id=model_id, weights=model_files, family="mediapipe"),
        annotation=dict(path=str(annotation_path), sha256=file_hash(annotation_path)),
        image_ids=image_ids,
        selected_annotation_ids=[a["id"] for a in instances],
        joint_order=[category["keypoints"][i] for i in joint_indices],
        joint_indices=joint_indices,
        benchmark="COCO_upper_body13_GT_boxes",
        input_size=dict(height=256, width=256),
        instance_score="native pose flag repeated as exchange joint scores",
        detector_forward_verified=True,
        protocol=dict(
            boxes="GT noncrowd persons with num_keypoints>0",
            flip_test=False,
            pose_nms=False,
            multi_scale=False,
        ),
        execution=dict(
            device=device_name(device),
            dtype="float32",
            torch=torch.__version__,
            **execution_info(device),
            variant="uploaded_pytorch_source",
        ),
        runner_sha256=file_hash(Path(__file__)),
    )
    write(args.output / "protocol.json", protocol)

    predictions = []
    forward_seconds = 0.0
    batch_count = 0
    for start in range(0, len(instances), args.batch_size):
        batch = instances[start : start + args.batch_size]
        images = []
        for instance in batch:
            path = (
                args.dataset
                / "val2017"
                / image_lookup[instance["image_id"]]["file_name"]
            )
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        (points, scores, instance_scores), seconds = predictor.predict(
            images, [instance["bbox"] for instance in batch]
        )
        forward_seconds += seconds
        batch_count += 1
        for index, instance in enumerate(batch):
            keypoints = [
                [float(x), float(y), float(confidence)]
                for (x, y), confidence in zip(points[index], scores[index])
            ]
            predictions.append(
                dict(
                    annotation_id=instance["id"],
                    image_id=instance["image_id"],
                    category_id=1,
                    keypoints=[v for point in keypoints for v in point],
                    score=float(instance_scores[index]),
                )
            )
        if start == 0 or len(predictions) == len(instances) or batch_count % 50 == 0:
            print(
                f"{model_id}: {len(predictions)}/{len(instances)} persons", flush=True
            )
    require(len(predictions) == len(instances), "Incomplete prediction coverage")
    require(
        file_hash(annotation_path) == protocol["annotation"]["sha256"],
        "Annotations changed during run",
    )
    write(args.output / "predictions.json", predictions)
    protocol["roi"] = dict(
        method="detector alignment ROI inside GT-person crop",
        detector_threshold=0.75,
        fallback_to_gt_crop_count=predictor.roi_fallbacks,
    )
    timing = dict(
        scope="pose network forward including first batch and device synchronization",
        forward_seconds=forward_seconds,
        timed_instances=len(predictions),
        mean_forward_ms_per_person=forward_seconds / len(predictions) * 1000,
        batch_size=args.batch_size,
        batches=batch_count,
        source_images=len(image_ids),
        device=device_name(device),
        dtype="float32",
    )

    total_seconds = forward_seconds + predictor.detector_seconds
    timing.update(
        landmark_forward_seconds=forward_seconds,
        detector_forward_seconds=predictor.detector_seconds,
        forward_seconds=total_seconds,
        mean_forward_ms_per_person=total_seconds / len(predictions) * 1000,
        scope=f"detector plus landmark {device.type.upper()} forward; CPU ROI and decoding excluded",
    )
    write(args.output / "forward_timing.json", timing)
    protocol.update(
        state="completed",
        predictions_sha256=file_hash(args.output / "predictions.json"),
        timing=timing,
    )
    write(args.output / "protocol.json", protocol)
    print(timing, flush=True)


if __name__ == "__main__":
    main()
