#!/usr/bin/env python3
"""Model-local entry. --check-inputs never imports torch or starts GPU work."""
from pathlib import Path
import argparse,json,os,subprocess,sys
from datetime import datetime
MODEL_DIR=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--weights',type=Path,default=Path(os.environ.get('ZERO_SHOT_WEIGHTS',MODEL_DIR/'weights')))
    parser.add_argument('--dataset-root',type=Path,default=Path(os.environ.get('ZERO_SHOT_DATASET_ROOT',MODEL_DIR.parents[3]/'dataset')))
    args,rest=parser.parse_known_args()
    cfg=json.loads((MODEL_DIR/'model_config.json').read_text())
    status=json.loads((MODEL_DIR/'inference/submission_status.json').read_text())
    weights=args.weights.resolve(); datasets=args.dataset_root.resolve()
    missing=[]
    if not (weights/'download_receipt.json').is_file():missing.append(str(weights/'download_receipt.json'))
    required=cfg.get('submission_required_dataset_directories',[])
    for relative in required:
        if not (datasets/relative).is_dir():missing.append(str(datasets/relative))
    print(json.dumps({'model':cfg['model_id'],'revision':cfg.get('revision'),
        'dataset':cfg.get('official_dataset',cfg.get('official_datasets')),
        'reference':cfg.get('official_claim'),'weights':str(weights),'dataset_root':str(datasets),
        'historical_a100_status':status['historical_a100_status'],
        'submission_entry_status':status['submission_entry_status'],'missing':missing},ensure_ascii=False),flush=True)
    if args.check_inputs:
        return 2 if missing or status['submission_entry_status']!='independent_entry_prepared' else 0
    if status['submission_entry_status']!='independent_entry_prepared':
        print(status['reason'],file=sys.stderr)
        print('原始脚本位于 inference/source/，启动记录位于 inference/native_launch.json。',file=sys.stderr)
        return 2
    if missing:return 2
    os.environ['ZERO_SHOT_WEIGHTS']=str(weights)
    os.environ['ZERO_SHOT_DATASET_ROOT']=str(datasets)
    out=MODEL_DIR/'result'/('run_'+datetime.now().strftime('%Y%m%dT%H%M%S%f'))
    out.mkdir(parents=True,exist_ok=False)
    os.environ['ZERO_SHOT_RUN_DIR']=str(out)
    command=[sys.executable,'-u',str(MODEL_DIR/'inference/native_entry.py')]+rest
    def save(name,value):(out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save('config.json',{'model':cfg['model_id'],'command':command,'weights':str(weights),'dataset_root':str(datasets),'python':sys.version,'gpu_retested_in_submission':False})
    save('status.json',{'state':'running'})
    with (out/'execution.log').open('w',encoding='utf-8') as log:
        try:
            process=subprocess.Popen(command,cwd=MODEL_DIR,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code=process.wait()
        except BaseException as error:
            save('status.json',{'state':'failed','error':repr(error)})
            raise
    save('status.json',{'state':'completed' if code==0 else 'failed','exit_code':code})
    return code
if __name__=='__main__':
    raise SystemExit(main())
