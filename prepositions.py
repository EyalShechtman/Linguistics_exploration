"""Replay the three encoding conditions and isolate generalization across prepositions."""
from markers import *
from endings import SCHEDULE
import teach as base
import markers as explicit

def switch(bank,v,prep):
    x,idx,meta=bank
    changed=x.clone()
    mask=(x==v['near'])|(x==v['with'])
    assert (mask.sum(1)==1).all()
    changed[mask]=v[prep]
    return changed,idx,meta

def replay(seed,kind):
    module=explicit if kind=='marked' else base
    original=module.diagnostic
    rows=[]
    v=corpus('en')[1]
    def record(m,bank,verbs):
        point=original(m,bank,verbs)
        if len(rows)==len(SCHEDULE)-1:
            rows.append({k:original(m,switch(bank,v,k),verbs) for k in PREPS+['near','with']})
        else:rows.append(None)
        return point
    module.diagnostic=record
    try:
        if kind=='marked':
            run=run_marked(seed)
        else:
            weights=torch.load(LONG/f'scratch-{seed}.pt',map_location='cpu',weights_only=True)
            run=base.teach('scratch',seed,'mixed',weights,kind=='split',SCHEDULE)
    finally:
        module.diagnostic=original
    expected=json.loads((LAB/f'{kind}-{seed}.json').read_text())
    for actual,prior in zip(run['curve'],expected['curve'],strict=True):
        for key in prior:np.testing.assert_allclose(prior[key],actual[key],atol=1e-5)
    final=rows[-1]
    for k in final['near']:
        np.testing.assert_allclose((final['near'][k]+final['with'][k])/2,expected['curve'][-1][k],atol=1e-6)
    return final
if __name__=='__main__':
    torch.set_num_threads(1)
    folder=LAB/'prepositions'
    folder.mkdir(exist_ok=True,parents=True)
    for kind in (sys.argv[1:] or ['whole','split','marked']):
        for seed in SEEDS:
            path=folder/f'{kind}-{seed}.json'
            if path.exists():continue
            data=replay(seed,kind)
            path.write_text(json.dumps(data,indent=2))
            print(kind,seed,'replayed',flush=True)
