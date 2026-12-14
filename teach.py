"""From each 1200-step checkpoint teach agreement directly on novel frames.
Fixed controlled nouns. Last four nouns never appear in supervised examples."""
from extend import *
from functools import lru_cache

LAB=Path('results/teaching')
CHECKS=[0,16,32,64,128,256,384]
TRAIN_NOUNS=NOUNS[:-4]
TEST_NOUNS=NOUNS[-4:]
PREPS=['by','behind','around','outside','under','in','from','on']
START=['','today ','now ']
MOD=['','new ','old ','big ','small ']

def phrase(n,p,m,q,prep,mode,lead='',mod='',other=''):
    subject='the '+mod+n+'s'*p
    pp=prep+' the '+other+m+'s'*q
    if mode=='local':return lead+subject
    if mode=='front':return lead+pp+' '+subject
    return lead+subject+' '+pp

def training(seed,mode,steps=CHECKS[-1]):
    rng=random.Random(seed+910)
    for step in range(steps):
        batch=[]
        for j in range(24):
            n,m=rng.sample(TRAIN_NOUNS,2)
            p=j%2
            q=(j//2)%2
            v=(j//4)%3
            order='front' if mode=='mixed' and (j//12)%2 else mode
            s=phrase(n,p,m,q,rng.choice(PREPS),order,rng.choice(START),rng.choice(MOD),rng.choice(MOD))
            batch.append((s,v,p))
        yield batch

def encode(sentences,v,split_s=False):
    plurals={n+'s' for n in NOUNS}
    rows=[[0]+[i for w in s.split() for i in ([v[w[:-1]],V] if split_s and w in plurals else [v[w]])] for s in sentences]
    idx=torch.tensor([len(r)-1 for r in rows])
    x=torch.zeros(len(rows),int(idx.max())+1,dtype=torch.long)
    for j,r in enumerate(rows):x[j,:len(r)]=torch.tensor(r)
    return x,idx

def scores(m,x,idx,verbs):
    h=m.layers(m.embed(x)+m.pos[:x.size(1)])[torch.arange(len(x)),idx]
    return F.linear(h,m.head.weight[verbs.flatten()],m.head.bias[verbs.flatten()]).view(-1,3,2)

def testbank(v,split_s=False):
    bank=[]
    for front in (False,True):
        for j,n in enumerate(NOUNS):
            # Fixed three interveners per subject. Preserve balance within each stratum.
            for off in [1,5,9]:
                m=NOUNS[(j+off)%len(NOUNS)]
                for prep in ('near','with'):
                    for p in range(2):
                        for q in range(2):
                            bank.append((phrase(n,p,m,q,prep,'front' if front else 'post'),p,q,n in TEST_NOUNS,front))
    x,idx=encode([r[0] for r in bank],v,split_s)
    return x,idx,torch.tensor([r[1:] for r in bank],dtype=torch.long)

@torch.no_grad()
def diagnostic(m,bank,verbs):
    x,idx,meta=bank
    logits=torch.cat([scores(m,a,b,verbs) for a,b in zip(x.split(128),idx.split(128))])
    p,q,held,front=meta.T
    margin=(logits[:,:,1]-logits[:,:,0])*(2*p[:,None]-1)
    hit=(margin>0).float()+.5*(margin==0)
    out={}
    for f,frame in enumerate(['post','front']):
        for h,group in enumerate(['seen','unseen']):
            for c,condition in enumerate(['match','conflict']):
                mask=(front==f)&(held==h)&((p!=q)==bool(c))
                out[f'{frame}_{group}_{condition}']=float(hit[mask].mean())
    out['accuracy']=float(hit.mean())
    return out

def teach(arm,seed,mode,weights,split_s=False,checks=CHECKS):
    v=corpus('en')[1]
    verbs=torch.tensor([[v[w] for w in pair] for pair in VERBS])
    m=model_new(seed)
    m.load_state_dict(weights)
    if split_s:
        # The additional input symbol is never an output option.
        torch.manual_seed(seed+777)
        m.embed=nn.Embedding.from_pretrained(torch.cat([m.embed.weight.detach(),torch.randn(1,64)]),freeze=False)
    opt=torch.optim.AdamW(m.parameters(),lr=.0008)
    bank=testbank(v,split_s)
    curve=[dict(examples=0,**diagnostic(m,bank,verbs))]
    for step,batch in enumerate(training(seed,mode,checks[-1]),1):
        sent,family,target=zip(*batch)
        x,idx=encode(sent,v,split_s)
        logits=scores(m,x,idx,verbs)[torch.arange(24),torch.tensor(family)]
        loss=F.cross_entropy(logits,torch.tensor(target))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step in checks:
            curve.append(dict(examples=step*24,**diagnostic(m,bank,verbs)))
    return dict(arm=arm,seed=seed,mode=mode,curve=curve)

def run(arms):
    torch.set_num_threads(1)
    LAB.mkdir(exist_ok=True,parents=True)
    for arm in arms:
        for seed in SEEDS:
            for mode in (['local','post','mixed'] if arm=='scratch' else ['mixed']):
                path=LAB/f'{arm}-{seed}-{mode}.json'
                if path.exists():continue
                weights=torch.load(LONG/f'{arm}-{seed}.pt',map_location='cpu',weights_only=True)
                obj=teach(arm,seed,mode,weights)
                tmp=path.with_suffix('.part')
                tmp.write_text(json.dumps(obj,indent=2))
                tmp.replace(path)
                print(arm,seed,mode,obj['curve'][-1]['accuracy'],flush=True)

if __name__=='__main__':run(sys.argv[1:] or CONDITIONS)
