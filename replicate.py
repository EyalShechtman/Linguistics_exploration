"""Study 2 follow-up. Fixed new seeds and endpoint chosen after the initial three runs."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import torch
from agreement import controlled,criterion,tensorize,examples

folder = Path('results/study2/replication')
arms = ('scratch','rich','broken')
seeds = range(101,111)
if __name__=='__main__':
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True)
    cfg = SimpleNamespace(**json.loads((folder.parent/'config.json').read_text())['args'])
    train,test = map(tensorize,(examples(False),examples(True)))
    for seed in seeds:
        if len(sys.argv)>1 and (seed-101)%5!=int(sys.argv[1]):
            continue
        for arm in arms:
            path = folder/f'{arm}-{seed}.json'
            if path.exists():
                continue
            curve = controlled(arm,seed,cfg,train,test)
            result = dict(seed=seed,arm=arm,curve=curve,criterion=criterion(curve))
            tmp = path.with_suffix('.part')
            tmp.write_text(json.dumps(result,indent=2))
            tmp.replace(path)
            print(seed,arm,result['criterion'],flush=True)
