"""Reconstruct absent local weights for recorded runs without changing raw measurements."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import numpy as np
import torch
from train import experiment,benchmark
from signals import rows,raw

def restore(folder):
    if not (folder/'config.json').exists():
        return
    cfg = json.loads((folder/'config.json').read_text())
    args = SimpleNamespace(**cfg['args'])
    torch.set_num_threads(args.threads)
    keys = list(rows('entest' if args.test else 'endev'))
    np.random.default_rng(456).shuffle(keys)
    held = raw(keys)[:args.held+1]
    suite = benchmark(args.context,args.pairs)
    for seed in args.seeds:
        for arm in cfg['arms']:
            stem = f'{arm}-{seed}'
            record = folder/(stem+'.json')
            weights = folder/(stem+'.pt')
            if record.exists() and not weights.exists() and args.save:
                result = experiment(args,arm,seed,held,suite,folder)
                expected = json.loads(record.read_text())
                for old,new in zip(expected['curve'],result['curve'],strict=True):
                    for k in old:
                        np.testing.assert_allclose(old[k],new[k],atol=1e-5)

if __name__=='__main__':
    restore(Path(sys.argv[1]))
