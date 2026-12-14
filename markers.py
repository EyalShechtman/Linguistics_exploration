"""Length-matched positive control. Every noun gets an explicit number symbol."""
from teach import *
from endings import SCHEDULE

def marked(sentences,v):
    ids={n+'s'*p:[v[n],V+p] for n in NOUNS for p in [0,1]}
    rows=[[0]+[i for w in s.split() for i in ids.get(w,[v[w]])] for s in sentences]
    idx=torch.tensor([len(r)-1 for r in rows])
    x=nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows],batch_first=True)
    return x,idx

def marked_bank(v):
    x,_,meta=testbank(v)
    reverse={i:w for w,i in v.items()}
    prompts=[' '.join(reverse[int(i)] for i in row[1:]) for row in x]
    tokens,last=marked(prompts,v)
    assert all(last==7)
    return tokens,last,meta

def run_marked(seed):
    v=corpus('en')[1]
    verbs=torch.tensor([[v[w] for w in pair] for pair in VERBS])
    m=model_new(seed)
    m.load_state_dict(torch.load(LONG/f'scratch-{seed}.pt',map_location='cpu',weights_only=True))
    torch.manual_seed(seed+777)
    m.embed=nn.Embedding.from_pretrained(torch.cat([m.embed.weight.detach(),torch.randn(2,64)]),freeze=False)
    opt=torch.optim.AdamW(m.parameters(),lr=.0008)
    bank=marked_bank(v)
    curve=[dict(examples=0,**diagnostic(m,bank,verbs))]
    for step,batch in enumerate(training(seed,'mixed',SCHEDULE[-1]),1):
        sent,family,target=zip(*batch)
        x,idx=marked(sent,v)
        logits=scores(m,x,idx,verbs)[torch.arange(24),torch.tensor(family)]
        loss=F.cross_entropy(logits,torch.tensor(target))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step in SCHEDULE:
            curve.append(dict(examples=step*24,**diagnostic(m,bank,verbs)))
    return dict(arm='scratch',seed=seed,mode='mixed',encoding='marked',curve=curve)

if __name__=='__main__':
    torch.set_num_threads(1)
    LAB.mkdir(exist_ok=True,parents=True)
    for seed in (list(map(int,sys.argv[1:])) or SEEDS):
        path=LAB/f'marked-{seed}.json'
        if path.exists(): continue
        obj=run_marked(seed)
        temp=path.with_suffix('.part')
        temp.write_text(json.dumps(obj,indent=2))
        temp.replace(path)
        print(seed,obj['curve'][-1],flush=True)
