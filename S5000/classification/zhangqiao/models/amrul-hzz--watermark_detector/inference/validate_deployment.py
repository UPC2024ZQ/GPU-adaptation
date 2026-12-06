"""Audit completed S5000 output against original data and frozen MLU590 results."""
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'inference'))
sys.path.insert(0,str(ROOT/'inference/vendor'))
sys.path.insert(0,str(ROOT.parents[2]))
from evaluate import load_bundle, file_hash, read, write
from predict import WEIGHT_HASHES

def prediction_hash(rows,key):
    values=[[r['sample_id'],r[key]] for r in sorted(rows,key=lambda r:r['sample_id'])]
    return hashlib.sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()

def main():
    run=ROOT/'result/run_001'
    annotation,predictions,protocol=load_bundle(run)
    metrics=read(run/'metrics.json')
    reference=read(ROOT/'inference/mlu590_predictions.json')
    reference_metrics=read(ROOT/'inference/mlu590_metrics.json')
    manifest=read(run/'dataset_manifest.json')
    frozen=read(ROOT/'inference/dataset_manifest.json')
    assert manifest==frozen,'Actual run data differs from frozen MLU590 data'
    assert len(predictions)==len(reference)==len(annotation['samples'])==22762
    assert [r['sample_id'] for r in predictions]==[r['sample_id'] for r in reference]
    lookup={r['sample_id']:r for r in predictions}
    assert len(lookup)==22762
    assert Counter(r['label'] for r in annotation['samples'])==Counter({0:12779,1:9983})
    confusion=[[0,0],[0,0]]
    for sample in annotation['samples']:
        confusion[sample['label']][lookup[sample['sample_id']]['prediction']]+=1
    correct=sum(confusion[i][i] for i in range(2))
    assert metrics['metrics']['top1_accuracy']==correct/22762
    f1=[]
    for i in range(2):
        tp=confusion[i][i]
        fp=sum(confusion[j][i] for j in range(2) if i!=j)
        fn=sum(confusion[i][j] for j in range(2) if i!=j)
        value=2*tp/(2*tp+fp+fn)
        f1.append(value)
        assert abs(value-metrics['per_class'][i]['f1'])<1e-12
    assert abs(sum(f1)/2-metrics['metrics']['macro_f1_over_evaluated_target_classes'])<1e-12
    assert metrics['metrics']['top5_accuracy'] is None
    assert metrics['metric_status']['top5_accuracy']=='not_applicable_fewer_than_five_classes'
    assert protocol['preprocessing']['image_mean']==[0.5]*3
    assert protocol['preprocessing']['image_std']==[0.5]*3
    assert protocol['preprocessing']['size']==dict(height=224,width=224)
    assert protocol['preprocessing']['resample']==2
    for name,value in WEIGHT_HASHES.items():
        assert file_hash(ROOT/'weights'/name)==value
    data_root=ROOT.parents[3]/'dataset/scenery_watermarks'
    for item in manifest['binding']['files']:
        assert file_hash(data_root/item['file'])==item['sha256']
    for name,value in protocol['source']['source_sha256'].items():
        assert file_hash(ROOT/name)==value,'Inference source changed after run'
    timing=read(run/'forward_timing.json')
    assert timing==protocol['timing']
    assert sum(r['images'] for r in timing['batches'])==22762
    assert len(timing['batches'])==714
    assert [sum(r['images'] for r in timing['batches'] if r['shard']==i) for i in range(3)]==[7588,7587,7587]
    assert [next(r['images'] for r in reversed(timing['batches']) if r['shard']==i) for i in range(3)]==[4,3,3]
    assert abs(sum(r['forward_seconds'] for r in timing['batches'])-timing['forward_seconds'])<1e-10
    assert timing['mean_forward_ms_per_image']==timing['forward_seconds']*1000/22762
    evaluator_hash=file_hash(ROOT.parents[2]/'evaluate.py')
    assert evaluator_hash=='3e4b17e041feb839793069c83db7256b738b3931d10a6d049932d41dbafe57d5'
    top1_differences=[]
    ranking_differences=[]
    max_logit_difference=0.0
    for current,old in zip(predictions,reference,strict=True):
        if current['prediction']!=old['prediction']:
            top1_differences.append(current['sample_id'])
        if current['topk']!=old['topk']:
            ranking_differences.append(current['sample_id'])
        current_scores=dict(zip(current['topk'],current['scores']))
        old_scores=dict(zip(old['topk'],old['scores']))
        max_logit_difference=max(max_logit_difference,max(abs(current_scores[i]-old_scores[i]) for i in range(2)))
    comparison=dict(images=22762,top1_different_count=len(top1_differences),ranking_different_count=len(ranking_differences),
        top1_different_sample_ids=top1_differences,ranking_different_sample_ids=ranking_differences,
        max_abs_logit_difference=max_logit_difference,
        top1_prediction_sha256=prediction_hash(predictions,'prediction'),
        mlu590_top1_prediction_sha256=prediction_hash(reference,'prediction'),
        ranking_sha256=prediction_hash(predictions,'topk'),mlu590_ranking_sha256=prediction_hash(reference,'topk'),
        mlu590_metrics=reference_metrics['metrics'])
    write(ROOT/'inference/mlu590_comparison.json',comparison)
    packages=sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions(path=[str(ROOT/'inference/vendor')]))
    (ROOT/'inference/requirements-vendor.txt').write_text('\n'.join(f'{n}=={v}' for n,v in packages)+'\n')
    (ROOT/'weights/model_files.sha256').write_text('\n'.join(f'{v}  {n}' for n,v in sorted(WEIGHT_HASHES.items()))+'\n')
    write(ROOT/'inference/deployment_sources.json',dict(model='https://huggingface.co/amrul-hzz/watermark_detector',
        dataset='https://huggingface.co/datasets/qwertyforce/scenery_watermarks',
        mlu590_reference='/root/Image_Classification1/zhangqiao/models/amrul-hzz--watermark_detector',
        reference_read_only=True,model_files_sha256=WEIGHT_HASHES,
        frozen_data_manifest_sha256=file_hash(ROOT/'inference/dataset_manifest.json'),
        frozen_data_binding_sha256=file_hash(ROOT/'inference/dataset_binding.json'),
        frozen_mlu590_predictions_sha256=file_hash(ROOT/'inference/mlu590_predictions.json'),
        private_packages=packages,shared_environment='wangxu_musa',shared_installed_packages_changed=False))
    result=dict(state='passed',images=22762,correct=correct,confusion_matrix=confusion,
        labels=['no_watermark','watermark'],model_and_dataset_hashes_verified=True,
        all_sample_ids_gt_and_image_hashes_match_MLU590=True,independent_metric_arithmetic_verified=True,
        batch_count=714,shard_tail_batch_sizes=[4,3,3],batch_size=32,warmup=0,
        numerical_validation=read(ROOT/'inference/numerical_validation.json'),
        metrics=metrics['metrics'],timing=timing,
        public_classification_evaluator_unchanged_sha256=evaluator_hash,mlu590_comparison=comparison)
    write(ROOT/'inference/deployment_validation.json',result)
    assert not top1_differences and not ranking_differences,'Actual accelerator predictions differ; inspect saved comparison'
    env=ROOT.parents[1]/'environment'
    path=env/'model_environment.csv';text=path.read_text();entry=ROOT.name+',wangxu_musa.yml'
    if entry not in text.splitlines():
        path.write_text(text.rstrip()+'\n'+entry+'\n')
    path=env/'README.md';text=path.read_text()
    if ROOT.name not in text:
        path.write_text(text.rstrip()+'\n\n## '+ROOT.name+'\n\nBase: wangxu_musa.yml. Model-local pyarrow 19.0.1 in inference/vendor; no shared package changes. ViT FP32 eager, MUSA GPU4, batch32, no extra warmup, preserve source shard tail batches. All 22,762 rows of scenery_watermarks are a fixed replacement evaluation scope. Public classification/evaluate.py scores completed outputs; see model README and inference/deployment_validation.json.\n')
    path=ROOT/'README.md';text=path.read_text();marker='\n## 本次正式结果'
    text=text.split(marker)[0]
    text+=marker+'（result/run_001）\n\n'+json.dumps(dict(images=22762,correct=correct,metrics=metrics['metrics'],
        mean_forward_ms_per_image=timing['mean_forward_ms_per_image'],mlu590_comparison=comparison),indent=2)+'\n\n全部 GT、样本 ID、内嵌图片哈希和原始权重与 MLU590 对齐；全量 Top1 与两类排序一致。六张真实图片 CPU/MUSA 数值检查通过。\n'
    path.write_text(text)
    print(json.dumps(dict(state='passed',correct=correct,metrics=metrics['metrics'],
        mean_forward_ms_per_image=timing['mean_forward_ms_per_image'],comparison=comparison),indent=2))

if __name__=='__main__':
    main()
