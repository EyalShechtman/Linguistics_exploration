"""Same sampled examples and labels. Isolate a shared, separable plural suffix."""
from teach import *
SCHEDULE=CHECKS+[512,768,1024,1536]
if __name__=='__main__':
    torch.set_num_threads(1)
    for seed in (list(map(int,sys.argv[1:])) or SEEDS):
        weights=torch.load(LONG/f'scratch-{seed}.pt',map_location='cpu',weights_only=True)
        for split_s in [True,False]:
            key='split' if split_s else 'whole'
            path=LAB/f'{key}-{seed}.json'
            if path.exists():continue
            result=teach('scratch',seed,'mixed',weights,split_s,SCHEDULE)
            result['encoding']=key
            if not split_s:
                old=json.loads((LAB/f'scratch-{seed}-mixed.json').read_text())
                for a,b in zip(old['curve'],result['curve']):
                    for k in a:np.testing.assert_allclose(a[k],b[k],atol=1e-5)
            temp=path.with_suffix('.part')
            temp.write_text(json.dumps(result,indent=2))
            temp.replace(path)
            print(seed,key,result['curve'][-1],flush=True)
