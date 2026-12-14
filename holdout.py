"""Evaluate frozen checkpoints on unused text and previously unscored BLiMP items."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import torch
import numpy as np
from train import LM,evaluate,benchmark
from fetch import SETS
from signals import raw,rows

def evaluate_folder(folder):
    config = json.loads((folder/'config.json').read_text())
    args = SimpleNamespace(**config['args'])
    if args.test or not args.save:
        raise ValueError('Requires checkpoints from development runs')
    text = raw(sorted(set(rows('entest'))-set(rows('endev'))))
    bank = benchmark(args.context,1000)
    suite = {k:bank[k][args.pairs:] for k in SETS}
    if not all(suite.values()):
        raise ValueError('No unused pairs')
    model = LM(args.width,args.depth,args.context).eval()
    target = folder/'holdout'
    target.mkdir(exist_ok=True)
    for seed in args.seeds:
        for arm in config['arms']:
            key = f'{arm}-{seed}'
            path = target/(key+'.json')
            if path.exists():
                continue
            model.load_state_dict(torch.load(folder/(key+'.pt'),map_location='cpu',weights_only=True))
            result = evaluate(model,text,suite,args.context)
            # Paired number sensitivity. Positive means plural subjects favor "are" more.
            for name in ('local','attractor'):
                deltas = []
                for i in range(0,len(bank[name]),2):
                    ratios = []
                    for pair in bank[name][i:i+2]:
                        prefix = torch.tensor([pair[0][:-2]]) if len(pair[0])<len(pair[1]) else torch.tensor([pair[1][:-2]])
                        assert prefix[0,-1]==ord(' ')
                        with torch.no_grad():
                            pred = model(prefix)[0,-1]
                        ratios.append(float(pred[ord('a')]-pred[ord('i')]))
                    deltas.append(ratios[1]-ratios[0])
                result[name+'_logit_shift'] = float(np.mean(deltas))
            result.update(arm=arm,seed=seed,pairs={k:len(v) for k,v in suite.items()},
                          symbols=(len(text)-1)//args.context*args.context)
            path.write_text(json.dumps(result,indent=2))
    print(folder,len(text),[len(v) for v in suite.values()])

if __name__=='__main__':
    torch.set_num_threads(1)
    for folder in sys.argv[1:]:
        evaluate_folder(Path(folder))
