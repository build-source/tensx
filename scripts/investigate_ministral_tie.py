#!/usr/bin/env python3
"""Investiga uma divergência de argmax em uma captura Ministral sem alterar os pesos."""
import argparse
import gc
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--capture",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=24)
    args=p.parse_args()
    import torch
    import transformers
    from transformers import Mistral3ForConditionalGeneration
    from validate_ministral_parity import verify_hashes
    torch.set_num_threads(args.threads)
    capture=json.loads(args.capture.read_text())
    verify_hashes(args.source,capture["source_sha256"])
    verify_hashes(args.source,capture["resource_sha256"])
    case=next(c for c in capture["cases"] if c["name"]=="request-003")
    ids=case["input_ids"]+case["generated"]["graph"][:-1]
    results=[]
    for dtype in (torch.bfloat16,torch.float32):
        model=Mistral3ForConditionalGeneration.from_pretrained(str(args.source),dtype=dtype,local_files_only=True).eval()
        with torch.inference_mode():
            x=torch.tensor([ids])
            out=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=32)
            scores=out.logits[0,12].float()
            top=torch.topk(scores,5)
            results.append({"dtype":str(dtype),"argmax":int(scores.argmax()),
                            "candidates":[{"id":i,"logit":float(scores[i])} for i in (2860,2379)],
                            "top5":[{"id":int(i),"logit":float(v)} for i,v in zip(top.indices,top.values)]})
        del model,out,scores
        gc.collect()
        print("Referência concluída",str(dtype),flush=True)
    args.output.write_text(json.dumps({"schema":1,"case":"request-003","step":12,
        "device":"cpu","transformers":transformers.__version__,"results":results},indent=2)+"\n")

if __name__=="__main__":
    main()
