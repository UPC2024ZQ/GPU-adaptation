"""Verify a completed HPatches result and record its inference manifest."""

from common import SCHEMA, read, require, save_json, sha256


def complete_manifest(output, *, inference_executed):
    protocol = read(output / "protocol.json")
    require(protocol.get("schema") == SCHEMA, "Expected an HPatches matching protocol")
    completion = read(output / "completion.json")
    require(
        completion["predictions_sha256"] == sha256(output / "predictions.jsonl"),
        "Prediction hash mismatch",
    )
    require(
        completion["manifest_sha256"] == sha256(output / "manifest.json"),
        "Pair manifest hash mismatch",
    )
    count = completion["num_pairs"]
    require(count == protocol["num_pairs"], "Pair coverage mismatch")
    manifest = {
        "state": "completed",
        "task": "matching",
        "bundles": ["."],
        "phase": "smoke" if protocol["limit_pairs"] else "full",
        "completed_items": count,
        "origin": "native_inference" if inference_executed else "prepared_existing",
        "inference_executed_in_this_command": inference_executed,
    }
    save_json(output / "inference_output.json", manifest)
    return manifest
