"""Paired learning-curve summaries. Positive values favor the first arm."""
import json, sys, csv
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text())

def area(points,key):
    # Exclude initialization, which can dominate the first interval of loss.
    points = points[1:]
    x = np.array([p['tokens'] for p in points])
    y = np.array([p[key] for p in points])
    return float(np.trapezoid(y,x)/(x[-1]-x[0])) if len(x)>1 else float(y[0])

def summarize(out):
    config = read(out/'config.json')
    seeds = config['args']['seeds']
    curves = {}
    for arm in config['arms']:
        for seed in seeds:
            obj = read(out/f'{arm}-{seed}.json')
            if (obj['arm'],obj['seed'])!=(arm,seed):
                raise ValueError('Mislabeled result')
            curve = obj['curve']
            a = config['args']
            expected = [i*a['batch']*a['context'] for i in range(a['steps']+1)
                        if i%a['interval']==0 or i==a['steps']]
            if [p['tokens'] for p in curve]!=expected:
                raise ValueError('Incomplete curve')
            curves[arm,seed] = curve
    with (out/'curves.csv').open('w') as f:
        writer = csv.DictWriter(f,['arm','seed',*curve[0]],lineterminator='\n')
        writer.writeheader()
        for (arm,seed),points in curves.items():
            writer.writerows(dict(arm=arm,seed=seed,**p) for p in points)
    contrasts = []
    for lhs,rhs in config['contrasts']:
        result = {'first':lhs,'reference':rhs}
        for key in curve[0]:
            if key=='tokens':
                continue
            for when in ('area','final'):
                def score(arm,seed):
                    points = curves[arm,seed]
                    return area(points,key) if when=='area' else points[-1][key]
                diff = np.array([score(lhs,s)-score(rhs,s) for s in seeds])
                diff *= -1 if key=='bits' else 100
                result[when+'_'+key] = dict(mean=float(diff.mean()),paired=diff.tolist(),
                    sd=float(diff.std(ddof=1)) if len(seeds)>1 else None)
        contrasts.append(result)
        print(lhs,rhs,'grammar pp',round(result['area_grammar']['mean'],3),
              'bits saved',round(result['area_bits']['mean'],4))
    (out/'contrasts.json').write_text(json.dumps(contrasts,indent=2,allow_nan=False))
    return contrasts

if __name__=='__main__':
    for folder in sys.argv[1:]:
        summarize(Path(folder))
