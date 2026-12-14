"""Same training budget for five English-only seeds. Switch to new text after step 1200."""
from extend import *
import subprocess
from train import batches

URL='https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet'
SHA='e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'
def wiki(v):
    import pyarrow.parquet as pq
    path=Path('.pane/scratch/wiki.parquet')
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        subprocess.run(['curl','-fLsS','--retry','2',URL,'-o',str(path)],check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    forbidden={s.strip().lower() for k in ('endev','entest') for s in rows(k)}
    data=[]
    for line in pq.read_table(path,columns=['text'])['text'].to_pylist():
        line=line.strip().lower()
        if not line or line.startswith('=') or line in forbidden:continue
        data.extend(v.get(w,1) for w in line.split())
        data.append(0)
    return np.array(data,dtype=np.int64)

def continue_fresh(seed,v,extra):
    m=model_new(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=CFG['lr'])
    inputs=probe(v),heldout('endev',v)
    curve=[]
    for offset,stream_data,n in [(0,stream('en',seed),1200),(1200,extra,3600)]:
        for i,(x,y) in enumerate(batches(stream_data,n,8,24,seed+200+offset),offset+1):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
            opt.step()
            if i in STEPS:
                res=evaluate(m,*inputs)
                if i==1200:
                    original=json.loads((OUT/f'scratch-{seed}.json').read_text())['curve'][-1]
                    for k,val in res.items():np.testing.assert_allclose(val,original[k],atol=1e-5)
                curve.append(dict(step=i,**res))
    result=dict(seed=seed,arm='wiki',curve=curve,symbols=len(extra),unknown=float(np.mean(extra==1)),
                test_bits=evaluate(m,inputs[0],heldout('entest',v))['bits'])
    path=LONG/f'wiki-{seed}.json'
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(result,indent=2))
    temp.replace(path)
    print(seed,result['test_bits'],curve[-1]['conflict'],flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    v=corpus('en')[1]
    data=wiki(v)
    print(len(data),np.mean(data==1),flush=True)
    LONG.mkdir(exist_ok=True,parents=True)
    for s in (list(map(int,sys.argv[1:])) or SEEDS):
        continue_fresh(s,v,data)
