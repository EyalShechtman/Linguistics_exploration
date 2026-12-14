"""Second experiment. Word-level transfer into unsupervised English next-token prediction."""
import sys, json, random, hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from signals import rows,split,source
from train import LM,fit
from fetch import manifest
import study1,study2,study5

OUT=Path('results/words')
ARMS=list(dict.fromkeys(study1.arms+study2.arms+study5.arms))
SEEDS=list(range(41,46))
V=1024
NOUNS='dog cat horse friend office room job area question problem system day week plan picture restaurant'.split()
VERBS=[('is','are'),('was','were'),('has','have')]
CFG=dict(width=64,depth=2,context=24,batch=8,steps=1200,interval=100,lr=.0025)
CHECK=[0,100,200,400,600,800,1000,1200]

@lru_cache(None)
def corpus(lang):
    keys=split()[1] if lang=='en' else split()[0] if lang=='clear' else list(rows(lang+'train'))
    bank=rows(('en' if lang=='clear' else lang)+'train')
    sentences=[[w.lower() for w,_ in bank[s]] for s in keys]
    counts=Counter(w for sent in sentences for w in sent)
    required=set()
    if lang=='en':
        required=set(NOUNS+[n+'s' for n in NOUNS]+[w for pair in VERBS for w in pair]+
            'the near with they he she we today very good new old'.split())
        assert all(counts[w] for w in required)
    ordered=sorted(counts,key=lambda w:(w not in required,-counts[w],w))
    vocab={w:i+2 for i,w in enumerate(ordered[:V-2])}
    return [[vocab.get(w,1) for w in s]+[0] for s in sentences],vocab

def stream(arm,seed):
    if arm in ['he','he_shuffle','tr','fr','clear','en']:
        sentences,_=corpus(arm.split('_')[0])
        rng=random.Random(seed)
        if arm!='en':
            sentences=sentences.copy()
            rng.shuffle(sentences)
        if arm=='he_shuffle':
            sentences=[rng.sample(s[:-1],len(s)-1)+[0] for s in sentences]
        return np.fromiter((v for s in sentences for v in s),dtype=np.int64)
    return source(arm,seed)

def probe(vocab):
    prompts=[]
    groups=[]
    # For each identical distractor, pair the singular and plural subjects.
    for n in NOUNS:
        for frame in ['the {}','today the {}','the new {}']:
            groups.append(('local',-1))
            prompts.extend(frame.format(n+'s'*p) for p in [0,1])
        for m in NOUNS:
            if n==m: continue
            for prep in ['near','with']:
                for q in [0,1]:
                    groups.append((prep,q))
                    prompts.extend('the '+n+'s'*p+' '+prep+' the '+m+'s'*q for p in [0,1])
    tokens=[[0]+[vocab[w] for w in s.split()] for s in prompts]
    idx=torch.tensor([len(s)-1 for s in tokens])
    x=nn.utils.rnn.pad_sequence([torch.tensor(s) for s in tokens],batch_first=True)
    return x,idx,torch.tensor([q for _,q in groups]),torch.tensor([[vocab[w] for w in pair] for pair in VERBS])

def model_new(seed):
    torch.manual_seed(seed)
    m=LM(64,2,24)
    m.embed=nn.Embedding(V,64)
    m.head=nn.Linear(64,V)
    return m

def heldout(key,vocab):
    data=rows(key)
    keys=sorted(set(data)-set(rows('endev'))) if key=='entest' else sorted(data)
    ids=[i for s in keys for i in [*[vocab.get(w.lower(),1) for w,_ in data[s]],0]]
    t=torch.tensor(ids)
    size=((len(t)-1)//24)*24
    return t[:size].view(-1,24),t[1:size+1].view(-1,24)

@torch.no_grad()
def evaluate(m,probe_data,held):
    x,idx,q,verbs=probe_data
    pred=[]
    for a,b in zip(x.split(128),idx.split(128)):
        h=m.layers(m.embed(a)+m.pos[:a.shape[1]])[torch.arange(len(a)),b]
        pred.append(m.head(h)[:,verbs])
    # shape: pair, subject number, verb family. Positive means prefers plural.
    delta=torch.cat(pred).diff(dim=-1).reshape(-1,2,3)
    correct=delta*torch.tensor([-1,1])[None,:,None]
    hit=(correct>0).float()+.5*(correct==0)
    change=delta[:,1]-delta[:,0]
    sensitive=(change>0).float()+.5*(change==0)
    dep=q>=0
    same=q[dep]
    r=torch.arange(len(same))
    result={}
    for mask,key in [(~dep,'local'),(dep,'distant')]:
        result[key]=float(hit[mask].mean())
        result[key+'_sensitivity']=float(sensitive[mask].mean())
        result[key+'_shift']=float(change[mask].mean())
        result[key+'_both']=float((correct[mask]>0).all(1).float().mean())
        result[key+'_by_verb']=sensitive[mask].mean(0).tolist()
    result['match']=float(hit[dep][r,same].mean())
    result['conflict']=float(hit[dep][r,1-same].mean())
    # Illustration for "the dog near the cat(s)" with is/are.
    result['example']=delta[3:5,:,0].tolist()
    a,b=held
    total=sum(F.cross_entropy(m(u).flatten(0,1),v.flatten(),reduction='sum').item()
              for u,v in zip(a.split(32),b.split(32)))
    result['bits']=total/b.numel()/np.log(2)
    return result

def perform(arm,seed,probe_data,dev,test):
    m=model_new(seed)
    init={k:v.clone() for k,v in m.state_dict().items() if k.startswith(('head.','embed.'))}
    src=stream(arm,seed)
    cfg=SimpleNamespace(**CFG)
    if src is not None:
        fit(m,src,cfg,seed+100)
        m.load_state_dict(init,strict=False)
    curve=[]
    def measure(i):
        if i in CHECK:
            curve.append(dict(step=i,**evaluate(m,probe_data,dev)))
    measure(0)
    fit(m,stream('en',seed),cfg,seed+200,measure)
    return dict(seed=seed,arm=arm,curve=curve,test_bits=evaluate(m,probe_data,test)['bits'],
                params=sum(p.numel() for p in m.parameters()))

if __name__=='__main__':
    torch.set_num_threads(1)
    assert manifest()==json.loads(Path('checksums.json').read_text())
    OUT.mkdir(exist_ok=True,parents=True)
    _,vocab=corpus('en')
    probes=probe(vocab)
    dev,test=(heldout(k,vocab) for k in ['endev','entest'])
    signature=hashlib.sha256(b''.join(Path(k).read_bytes() for k in
             ['wordstudy.py','train.py','signals.py','checksums.json'])).hexdigest()
    for i,(seed,arm) in enumerate((s,a) for s in SEEDS for a in ARMS):
        if len(sys.argv)>1 and i%int(sys.argv[2])!=int(sys.argv[1]):continue
        path=OUT/f'{arm}-{seed}.json'
        if path.exists():
            assert json.loads(path.read_text())['signature']==signature
            continue
        result=perform(arm,seed,probes,dev,test)
        result['signature']=signature
        temp=path.with_suffix('.part')
        temp.write_text(json.dumps(result,indent=2))
        temp.replace(path)
        print(seed,arm,result['curve'][-1]['local_sensitivity'],result['curve'][-1]['distant_sensitivity'],flush=True)
