import sys,os,subprocess,json
from pathlib import Path
from datetime import datetime
r=Path('/data/zhoujianjie');mid='microsoft/LLM2CLIP-EVA02-L-14-336';e=r/'environment_setup'
assert mid not in json.loads((e/'protected62_snapshot.json').read_text())
model=r/'model_inference_for_GPU_adaptation/classification/zhoujianjie/models'/mid.replace('/','__')
out=model/'result'/('native_'+datetime.now().strftime('%Y%m%dT%H%M%S'));out.mkdir(parents=True)
os.environ.update(NATIVE_OUTPUT=str(out),TMPDIR=str(e/'tmp'),HF_HOME=str(e/'cache'),HF_MODULES_CACHE=str(e/'cache/modules'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',USE_FLAX='0')
(out/'config.json').write_text(json.dumps({'model':mid,'dataset':'Urban1k 1000 original pairs','original_script':'evaluate_llm2clip_original_urban1k.py','original_transformers':'4.43.4','smoke_before_full':True},indent=2))
setup=e/'llm2clip_xformers_smoke_code.txt'
if not setup.exists():raise RuntimeError('isolated xformers setup not complete; see logs/llm2clip-xformers-setup.log')
subprocess.run(['python','-c',setup.read_text()],check=True)
subprocess.run(['python',str(model/'inference/bootstrap.py')],check=True)
result=json.loads((out/'metrics.json').read_text());pred=out/'predictions.pt';assert pred.is_file() and (out/'timing.json').is_file()
(out/'completion.json').write_text(json.dumps({'status':'completed','model_id':mid,'metrics_path':str(out/'metrics.json'),'prediction_path':str(pred)}))
