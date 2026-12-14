"""Fail on missing, mispaired or stale outputs, then replay final metrics."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from train import LM,benchmark,evaluate
from signals import rows,raw
from agreement import criterion
from analyze import read,area
from fetch import SETS,manifest

def verify(folder):
    config = read(folder/'config.json')
    args = config['args']
    bank = benchmark(args['context'],args['pairs'])
    keys = list(rows('endev'))
    np.random.default_rng(456).shuffle(keys)
    held = raw(keys)[:args['held']+1]
    model = LM(args['width'],args['depth'],args['context']).eval()
    results = {}
    for seed in args['seeds']:
        for arm in config['arms']:
            name = f'{arm}-{seed}'
            model.load_state_dict(torch.load(folder/(name+'.pt'),weights_only=True,map_location='cpu'))
            metrics = evaluate(model,held,bank,args['context'])
            curve = read(folder/(name+'.json'))['curve']
            for k,v in metrics.items():
                np.testing.assert_allclose(curve[-1][k],v,atol=1e-5)
            for point in curve:
                np.testing.assert_allclose(point['grammar'],np.mean([point[k] for k in SETS]))
            results[arm,seed] = curve
            for sub in ['agreement','holdout']:
                d = read(folder/sub/(name+'.json'))
                assert (d['seed'],d['arm'])==(seed,arm)
                if sub=='agreement':
                    assert len(d['curve'])==17 and d['criterion']==criterion(d['curve'])
                else:
                    np.testing.assert_allclose(d['grammar'],np.mean([d[k] for k in SETS]))
    for c in read(folder/'contrasts.json'):
        for k,factor in [('grammar',100),('bits',-1)]:
            diffs = []
            for seed in args['seeds']:
                def manual(arm):
                    y = [v[k] for v in results[arm,seed][1:]]
                    return np.mean([(a+b)/2 for a,b in zip(y,y[1:])])
                diffs.append((manual(c['first'])-manual(c['reference']))*factor)
            np.testing.assert_allclose(diffs,c['area_'+k]['paired'],atol=1e-8)
    print(folder,len(results),'checkpoints verified')

if __name__=='__main__':
    assert manifest()==read(Path('checksums.json'))
    torch.set_num_threads(1)
    for folder in sys.argv[1:]:
        verify(Path(folder))
