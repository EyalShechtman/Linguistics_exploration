import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fetch import DATA, SETS, manifest
from signals import EOS, VOCAB, source, raw, rows, split

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d,3*d)
        self.proj = nn.Linear(d,d)
        self.ff = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))

    def forward(self,x):
        b,t,d = x.shape
        q,k,v = self.qkv(self.norm(x)).reshape(b,t,3,4,d//4).permute(2,0,3,1,4)
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x+self.proj(h.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)

class LM(nn.Module):
    def __init__(self,d,depth,context):
        super().__init__()
        self.embed = nn.Embedding(VOCAB,d)
        self.pos = nn.Parameter(torch.randn(context,d)*0.02)
        self.layers = nn.Sequential(*(Block(d) for _ in range(depth)),nn.LayerNorm(d))
        self.head = nn.Linear(d,VOCAB)

    def forward(self,x):
        return self.head(self.layers(self.embed(x)+self.pos[:x.size(1)]))

def batches(stream,steps,batch,context,seed):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(stream)
    size = batch*context
    for step in range(steps):
        start = int(rng.integers(len(x)-size))
        yield x[start:start+size].view(batch,context),x[start+1:start+size+1].view(batch,context)

def fit(model,stream,args,seed,callback=None):
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr)
    for i,(x,y) in enumerate(batches(stream,args.steps,args.batch,args.context,seed),1):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0,1),y.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if callback and (i%args.interval==0 or i==args.steps):
            callback(i)
    return loss.item()

def benchmark(context,count):
    suite = {}
    for key in SETS:
        pairs = []
        lines = (DATA/key).read_text().splitlines()
        np.random.default_rng(555).shuffle(lines)
        for line in lines:
            item = json.loads(line)
            pair = [[EOS,*item['sentence_'+side].encode(),EOS] for side in ('good','bad')]
            if max(map(len,pair))<=context+1:
                pairs.append(pair)
            if len(pairs)==count:
                break
        if not pairs:
            raise ValueError('Increase context size')
        suite[key] = pairs
    # Same prefix alternatives in opposite contexts cancel unconditional form preferences.
    for name,intervening in [('local',False),('attractor',True)]:
        pairs = []
        for noun in ('dog','cat','bird','girl','boy','car','teacher','student','book','key'):
            for other in ('house','tree','table','window','door'):
                for plural in (False,True):
                    prefix = 'The '+noun+'s'*plural
                    if intervening:
                        prefix += ' near the '+other+'s'*(not plural)
                    forms = (' are',' is') if plural else (' is',' are')
                    pairs.append([[EOS,*(prefix+v).encode()] for v in forms])
        suite[name] = pairs
    return suite

@torch.no_grad()
def evaluate(model,held,suite,context):
    length = ((len(held)-1)//context)*context
    x = torch.from_numpy(held[:length].reshape(-1,context))
    y = torch.from_numpy(held[1:length+1].reshape(-1,context))
    nll = sum(F.cross_entropy(model(a).flatten(0,1),b.flatten(),reduction='sum').item()
              for a,b in zip(x.split(64),y.split(64)))
    result = {'bits':nll/length/np.log(2)}
    for key,pairs in suite.items():
        scores = []
        for i in range(0,len(pairs),32):
            seq = [torch.tensor(s) for p in pairs[i:i+32] for s in p]
            pad = nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=-1)
            logits = model(pad[:,:-1].clamp_min(0))
            costs = F.cross_entropy(logits.transpose(1,2),pad[:,1:],ignore_index=-1,reduction='none')
            scores.extend(costs.sum(1).tolist())
        a,b = np.array(scores).reshape(-1,2).T
        result[key] = float(np.mean((a<b)+0.5*(a==b)))
    result['grammar'] = float(np.mean([result[k] for k in SETS]))
    return result

def experiment(args,arm,seed,held,suite,out):
    torch.manual_seed(seed)
    model = LM(args.width,args.depth,args.context)
    embed = model.embed.weight.detach().clone()
    head = {k:v.clone() for k,v in model.head.state_dict().items()}
    stream = source(arm,seed)
    preloss = None
    if stream is not None:
        preloss = fit(model,stream,args,seed+100)
        with torch.no_grad():
            model.embed.weight.copy_(embed)
            model.head.load_state_dict(head)
    curve = []
    def measure(step):
        curve.append(dict(tokens=step*args.batch*args.context,
                          **evaluate(model,held,suite,args.context)))
    measure(0)
    fit(model,raw(split()[1]),args,seed+200,measure)
    if args.save:
        torch.save(model.state_dict(),out/f'{arm}-{seed}.pt')
    return dict(seed=seed,arm=arm,preloss=preloss,curve=curve)

def run(number,arms,contrasts):
    p = argparse.ArgumentParser()
    for name,value in dict(width=48,depth=2,context=64,batch=8,steps=300,interval=60,
                           pairs=100,held=16384,threads=2).items():
        p.add_argument('--'+name,type=int,default=value)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33])
    p.add_argument('--save',action='store_true')
    p.add_argument('--test',action='store_true',help='Use final test instead of dev')
    p.add_argument('--out',default=f'results/study{number}')
    args = p.parse_args()
    if args.width%4 or args.context<40 or args.held<=args.context or len(set(args.seeds))!=len(args.seeds):
        p.error('Invalid width, context, held-out size or duplicate seeds')
    torch.set_num_threads(args.threads)
    if manifest()!=json.loads(Path('checksums.json').read_text()):
        raise ValueError('Data mismatch')
    out = Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    suite = benchmark(args.context,args.pairs)
    keys = list(rows('entest' if args.test else 'endev'))
    np.random.default_rng(456).shuffle(keys)
    held = raw(keys)[:args.held+1]
    config = dict(study=number,args=vars(args),arms=arms,contrasts=contrasts,
                  pairs={k:len(v) for k,v in suite.items()},torch=str(torch.__version__),
                  fingerprint=hashlib.sha256(b''.join(Path(f).read_bytes() for f in
                  ['train.py','signals.py','fetch.py','checksums.json',f'study{number}.py'])).hexdigest())
    path = out/'config.json'
    blob = json.dumps(config,indent=2)
    if path.exists() and path.read_text()!=blob:
        p.error('Changed configuration or code. Choose a new --out directory.')
    path.write_text(blob)
    for seed in args.seeds:
        for arm in arms:
            target = out/f'{arm}-{seed}.json'
            if target.exists():
                continue
            start = time.time()
            result = experiment(args,arm,seed,held,suite,out)
            tmp = target.with_suffix('.part')
            tmp.write_text(json.dumps(result,indent=2))
            tmp.replace(target)
            print(number,seed,arm,round(time.time()-start,2),result['curve'][-1]['grammar'],flush=True)
    from analyze import summarize
    summarize(out)
