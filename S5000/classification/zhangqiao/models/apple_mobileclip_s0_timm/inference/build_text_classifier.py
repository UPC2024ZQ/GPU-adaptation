#!/usr/bin/env python3
"""Build the pinned ImageNet 80-template text classifier from uploaded MobileCLIP-S0."""
from pathlib import Path
import os,sys,json,hashlib,time
ROOT=Path(__file__).resolve().parents[1]
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
sys.path[:0]=[str(ROOT/"inference/vendor"),str(ROOT/"inference/ml-mobileclip")]
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--device",type=int,default=1)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--probe-image",type=Path,required=True)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    import torch,torch_musa,mobileclip,open_clip
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES,OPENAI_IMAGENET_TEMPLATES
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.musa.set_device(args.device)
    torch.backends.musa.matmul.allow_tf32=False;torch.backends.mudnn.allow_tf32=False
    output=args.output_dir/"imagenet_text_classifier.pt"
    if output.exists():raise FileExistsError(output)
    start=time.perf_counter()
    model,_,processor=mobileclip.create_model_and_transforms("mobileclip_s0",pretrained=str(ROOT/"weights/mobileclip_s0.pt"),reparameterize=True)
    tokenizer=mobileclip.get_tokenizer("mobileclip_s0")
    metadata={"class_names":list(IMAGENET_CLASSNAMES),"templates":[f("{c}") for f in OPENAI_IMAGENET_TEMPLATES]}
    assert len(metadata["class_names"])==1000 and len(metadata["templates"])==80
    prompt_path=args.output_dir/"imagenet_prompts.json"
    prompt_path.write_text(json.dumps(metadata,indent=2)+"\n")
    prompts=[f(name) for name in IMAGENET_CLASSNAMES for f in OPENAI_IMAGENET_TEMPLATES]
    tokens=tokenizer(prompts)
    with torch.inference_mode():
        cpu=model.encode_text(tokens[:3]).float()
        model=model.to(device=f"musa:{args.device}",dtype=torch.float32)
        gpu=model.encode_text(tokens[:3].to(f"musa:{args.device}")).float().cpu()
        torch.testing.assert_close(cpu,gpu,rtol=1e-3,atol=1e-4)
        check={"max_abs_error":(cpu-gpu).abs().max().item(),"rtol":1e-3,"atol":1e-4}
        features=[]
        for start_index in range(0,len(tokens),256):
            value=model.encode_text(tokens[start_index:start_index+256].to(f"musa:{args.device}"))
            features.append(torch.nn.functional.normalize(value.float(),dim=-1).cpu())
            if start_index%10240==0:print(f"Encoded {min(start_index+256,len(tokens))}/{len(tokens)} prompts",flush=True)
        text_features=torch.cat(features).reshape(1000,80,512).to(f"musa:{args.device}").mean(dim=1)
        text_features=torch.nn.functional.normalize(text_features,dim=-1).cpu().contiguous()
    from PIL import Image
    import timm
    from mobileclip.modules.common.mobileone import reparameterize_model
    config=json.loads((ROOT/"weights/config.json").read_text())
    timm_model=timm.create_model(config["architecture"],pretrained=False,num_classes=512,pretrained_cfg_overlay=config["pretrained_cfg"])
    timm_model.load_state_dict(torch.load(ROOT/"weights/pytorch_model.bin",map_location="cpu",weights_only=True),strict=True)
    timm_model=reparameterize_model(timm_model.eval()).to(f"musa:{args.device}")
    with Image.open(args.probe_image) as image:
        probe=processor(image.convert("RGB")).unsqueeze(0).to(f"musa:{args.device}")
    with torch.inference_mode():
        a=torch.nn.functional.normalize(timm_model(probe),dim=-1)
        b=model.encode_image(probe,normalize=True)
        cosine=torch.nn.functional.cosine_similarity(a,b).item()
    if cosine<=0.9999:raise RuntimeError(f"Paired image encoders disagree: {cosine}")
    torch.save({"class_names":list(IMAGENET_CLASSNAMES),"text_features":text_features,"temperature":100.0},output)
    report={"text_checkpoint_sha256":sha(ROOT/"weights/mobileclip_s0.pt"),"prompt_sha256":sha(prompt_path),
            "classifier_sha256":sha(output),"shape":list(text_features.shape),"templates_per_class":80,
            "normalization":"L2 normalize each prompt embedding; mean over 80 prompts; L2 normalize class mean",
            "temperature":100.0,"torch_dtype":"float32","open_clip":open_clip.__version__,
            "text_cpu_musa_check":check,"build_seconds":time.perf_counter()-start,
            "device":f"musa:{args.device}","paired_image_probe":str(args.probe_image),"pairing_probe_cosine":cosine,"excluded_from_image_forward_timing":True}
    (args.output_dir/"text_classifier_build.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
if __name__=="__main__":main()
