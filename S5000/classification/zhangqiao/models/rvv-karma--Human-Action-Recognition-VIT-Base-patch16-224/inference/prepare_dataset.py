#!/usr/bin/env python3
"""Reuse MLU590 frozen membership and export only its eval images without re-encoding."""
from pathlib import Path
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"inference/vendor"))
def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):digest.update(block)
    return digest.hexdigest()
def main():
    import pyarrow.parquet as pq
    from collections import Counter
    dataset=ROOT.parents[3]/"dataset/Human_Action_Recognition"
    frozen=ROOT/"inference/frozen_reference"
    reference=json.loads((ROOT/"inference/mlu590_reference.json").read_text())
    binding=reference["binding"]
    assert json.loads((frozen/"fingerprints.json").read_text())==binding
    for name,digest in binding["artifacts_sha256"].items():
        assert sha(frozen/Path(name).name)==digest,name
    manifest=json.loads((frozen/"dataset_manifest.json").read_text())
    training=json.loads((frozen/"train.json").read_text())["sample_ids"]
    evaluation=json.loads((frozen/"eval.json").read_text())["sample_ids"]
    lookup={r["sample_id"]:r for r in manifest["samples"]}
    assert len(lookup)==12600 and len(training)==10080 and len(evaluation)==2520
    assert not set(training)&set(evaluation) and set(training)|set(evaluation)==set(lookup)
    source=dataset/manifest["source_file"]
    assert sha(source)==binding["source_sha256"]
    assert sha(dataset/"dataset_infos.json")==manifest["dataset_infos_sha256"]
    pf=pq.ParquetFile(source)
    feature=next(iter(json.loads((dataset/"dataset_infos.json").read_text()).values()))["features"]
    assert feature["labels"]["names"]==[r["dataset_name"] for r in manifest["label_mapping"]]
    prepared=ROOT/"inference/prepared"
    selected=set(evaluation)
    rowno=0
    for batch in pf.iter_batches(batch_size=256,columns=["image","labels"]):
        for item in batch.to_pylist():
            original=lookup[f"train:{rowno:08d}"]
            raw=item["image"]["bytes"]
            assert item["labels"]==original["label"] and len(raw)==original["bytes"]
            assert hashlib.sha256(raw).hexdigest()==original["sha256"]
            if original["sample_id"] in selected:
                dest=(prepared/original["image_path"]).resolve()
                assert dest.is_relative_to(prepared.resolve())
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():assert sha(dest)==original["sha256"]
                else:dest.write_bytes(raw)
            rowno+=1
    assert rowno==12600
    evalrows=[lookup[sid] for sid in evaluation]
    assert Counter(r["label"] for r in evalrows)==Counter({i:168 for i in range(15)})
    record=dict(split="fixed_stratified_20_percent_comparison",source_split="train",binding=binding,
                original_model_training_overlap_verified=False,label_mapping=manifest["label_mapping"],
                source_file=manifest["source_file"],source_root=str(dataset),prepared_root=str(prepared),samples=evalrows)
    (ROOT/"inference/dataset_manifest.json").write_text(json.dumps(record,indent=2)+"\n")
    report=dict(source_rows_verified=12600,eval_images_exported=2520,raw_encoded_bytes_preserved=True,
                original_frozen_split_files_unchanged=True,new_random_split=False,class_support={i:168 for i in range(15)})
    (ROOT/"inference/dataset_preparation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
if __name__=="__main__":main()
