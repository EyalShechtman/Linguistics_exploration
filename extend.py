"""Replay original English training and continue with the same optimizer and RNG."""
from wordstudy import *
from train import batches
LONG=Path('results/extended')
STEPS=[1200,1800,2400,3600,4800]
CONDITIONS=['scratch','he','he_shuffle','rich','broken','boundary','boundary_shuffle','stress','stress_shuffle','pos','pos_shuffle','tr','fr','flat','clear']

def extended(arm,seed,inputs):
    m=model_new(seed)
    initial={k:v.clone() for k,v in m.state_dict().items() if k.startswith(('head.','embed.'))}
    src=stream(arm,seed)
    if src is not None:
        fit(m,src,SimpleNamespace(**CFG),seed+100)
        m.load_state_dict(initial,strict=False)
    opt=torch.optim.AdamW(m.parameters(),lr=CFG['lr'])
    curve=[]
    probe_data,dev,test=inputs
    for i,(x,y) in enumerate(batches(stream('en',seed),4800,8,24,seed+200),1):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if i in STEPS:
            point=evaluate(m,probe_data,dev)
            if i==1200:
                old=json.loads((OUT/f'{arm}-{seed}.json').read_text())['curve'][-1]
                for key,val in point.items():
                    np.testing.assert_allclose(val,old[key],atol=1e-5)
                torch.save(m.state_dict(),LONG/f'{arm}-{seed}.pt')
            curve.append(dict(step=i,**point))
    return dict(arm=arm,seed=seed,curve=curve,test_bits=evaluate(m,probe_data,test)['bits'])

if __name__=='__main__':
    torch.set_num_threads(1)
    assert manifest()==json.loads(Path('checksums.json').read_text())
    LONG.mkdir(exist_ok=True,parents=True)
    v=corpus('en')[1]
    inputs=probe(v),heldout('endev',v),heldout('entest',v)
    for i,(a,s) in enumerate((a,s) for a in CONDITIONS for s in SEEDS):
        if len(sys.argv)>1 and i%int(sys.argv[2])!=int(sys.argv[1]):continue
        path=LONG/f'{a}-{s}.json'
        if path.exists() and path.with_suffix('.pt').exists():continue
        result=extended(a,s,inputs)
        temp=path.with_suffix('.part')
        temp.write_text(json.dumps(result,indent=2))
        temp.replace(path)
        print(a,s,result['curve'][-1]['conflict'],flush=True)
