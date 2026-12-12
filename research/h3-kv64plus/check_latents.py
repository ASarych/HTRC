"""Check an existing run on CPU, with the same prompt and seed as denseview."""
from pathlib import Path
import sys,csv,torch
from safetensors.torch import load_file

def check(run,tiles):
    with (run/'routes.csv').open() as f:rows=list(csv.DictReader(f))
    if len(rows)!=336:raise ValueError('Expected 336 calls')
    for i,r in enumerate(rows):
        step,block=divmod(i,42)
        ok=int(r['step'])==step+1 and int(r['block'])==block
        if step<2:
            ok=ok and r['attention']=='dense' and r['function']=='attention_comfy_kitchen_int8'
        else:
            ok=ok and r['attention']=='flat' and r['query_staging']=='view_copy'
            if tiles:ok=ok and int(r['tiles'])==tiles
        if not ok:raise ValueError(r)
    if tiles:
        hits=int((run/'hits.txt').read_text())
        if hits<252:raise ValueError('Missing K/V slice calls')
        print('Slice groups',hits,'expected with 3 heads/group',252*19)
    return load_file(str(run/'latents/denoised.safetensors'),device='cpu')

def compare(ref,test):
    if not ref or ref.keys()!=test.keys():raise ValueError('Different tensor keys')
    for k,a in ref.items():
        b=test[k]
        if a.shape!=b.shape or a.dtype!=b.dtype or not a.view(torch.uint8).equal(b.view(torch.uint8)):
            raise ValueError('Latent differs: '+k)
        print(k,'bitwise equal')

if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit("Usage: python check_latents.py BASELINE_RUN CANDIDATE_RUN")
    ref, run = map(Path, sys.argv[1:])
    compare(check(ref, None), check(run, 64))
