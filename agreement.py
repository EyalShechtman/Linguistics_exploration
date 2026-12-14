"""Independent controlled English acquisition experiment with held-out combinations."""
from pathlib import Path
import argparse, json, random, hashlib
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from train import LM,fit
from signals import EOS,source
import study1,study2,study5

NOUNS = 'dog cat bird girl boy car teacher student book key chair house tree table door window boat bike pencil friend'.split()
# Each noun appears in both roles and numbers during training.
def examples(held):
    items = []
    for i,n in enumerate(NOUNS):
        for j,m in enumerate(NOUNS):
            if i==j or ((i+j)%4==0)!=held:
                continue
            for p in (0,1):
                for q in (0,1):
                    s = f"The {n}{'s'*p} near the {m}{'s'*q} "
                    items.append((s,p,p!=q))
    return items

def tensorize(items):
    # Right pad and read only the last valid causal position.
    seq = [torch.tensor([EOS,*s.encode()]) for s,_,_ in items]
    return (torch.nn.utils.rnn.pad_sequence(seq,batch_first=True),
            torch.tensor([len(x)-1 for x in seq]),
            torch.tensor([p for _,p,_ in items]),
            torch.tensor([a for _,_,a in items]))

def predict(model,data):
    x,idx,y,_ = data
    # First bytes distinguish the two allowed completions "is" and "are".
    return model(x)[torch.arange(len(x)),idx][:,[ord('i'),ord('a')]]

@torch.no_grad()
def score(model,data):
    _,_,y,hard = data
    logits = torch.cat([predict(model,chunk) for chunk in zip(*(a.split(64) for a in data))])
    hit = (logits.argmax(1)==y).float()
    return dict(overall=hit.mean().item(),conflict=hit[hard].mean().item(),
                match=hit[~hard].mean().item(),loss=F.cross_entropy(logits,y).item())

def controlled(arm,seed,cfg,train,test):
    torch.manual_seed(seed)
    model = LM(cfg.width,cfg.depth,cfg.context)
    initial = {k:v.clone() for k,v in model.state_dict().items()
               if k.startswith(('embed.','head.'))}
    stream = source(arm,seed)
    if stream is not None:
        fit(model,stream,cfg,seed+100)
        model.load_state_dict(initial,strict=False)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    rng = random.Random(seed+300)
    curve = []
    for i in range(401):
        if i%25==0:
            curve.append(dict(examples=i*32,**score(model,test)))
        if i==400:
            break
        idx = rng.sample(range(len(train[0])),32)
        batch = tuple(v[idx] for v in train)
        loss = F.cross_entropy(predict(model,batch),batch[2])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
    return curve

def criterion(curve):
    for a,b in zip(curve,curve[1:]):
        if min(a['match'],a['conflict'],b['match'],b['conflict'])>=.9:
            return b['examples']
    return None

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('study',type=int,choices=[1,2,5])
    p.add_argument('--root',type=Path,default=Path('results'))
    args = p.parse_args()
    directory = args.root/f'study{args.study}'
    cfg = json.loads((directory/'config.json').read_text())
    options = SimpleNamespace(**cfg['args'])
    torch.set_num_threads(1)
    dest = directory/'agreement'
    dest.mkdir(exist_ok=True)
    signature = hashlib.sha256(Path(__file__).read_bytes()+(directory/'config.json').read_bytes()).hexdigest()
    train,test = map(tensorize,(examples(False),examples(True)))
    for seed in options.seeds:
        for arm in cfg['arms']:
            path = dest/f'{arm}-{seed}.json'
            if path.exists():
                if json.loads(path.read_text())['signature']!=signature:
                    raise ValueError('Use a fresh output directory')
                continue
            curve = controlled(arm,seed,options,train,test)
            result = dict(arm=arm,seed=seed,curve=curve,criterion=criterion(curve),signature=signature)
            tmp = path.with_suffix('.part')
            tmp.write_text(json.dumps(result,indent=2))
            tmp.replace(path)
            print(args.study,arm,seed,criterion(curve),curve[-1]['overall'],flush=True)
