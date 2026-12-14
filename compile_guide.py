"""Validate recorded traces and compile the offline guide and paired tables."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from itertools import product
from wordstudy import ARMS,SEEDS,OUT,CHECK,CFG
from analyze import read

LABELS=['English only','Hebrew','Hebrew shuffled','Turkish','French','Agreement','Scrambled suffixes','Flat suffixes','Sentence lengths','Lengths shuffled','Stress','Stress shuffled','POS tags','Tags shuffled','Full English']
LABEL=dict(zip(ARMS,LABELS,strict=True))
assert LABEL['fr']=='French' and LABEL['pos']=='POS tags'
PAIRS=[('he','scratch'),('he','he_shuffle'),('tr','fr'),('he','fr'),('rich','broken'),('rich','flat'),
       ('boundary','boundary_shuffle'),('stress','stress_shuffle'),('pos','pos_shuffle'),('clear','scratch')]
KEYS=['local_sensitivity','distant_sensitivity','local','distant','match','conflict','bits','local_both','distant_both']
def auc(points,key):
    x=np.array(CHECK[1:])
    return np.trapezoid([p[key] for p in points[1:]],x)/(x[-1]-x[0])

def build():
    data={}
    digest=hashlib.sha256(b''.join(Path(k).read_bytes() for k in ['wordstudy.py','train.py','signals.py','checksums.json'])).hexdigest()
    records=[]
    for a in ARMS:
        data[a]=[]
        for s in SEEDS:
            o=read(OUT/f'{a}-{s}.json')
            assert (o['seed'],o['arm'],o['signature'])==(s,a,digest)
            c=o['curve']
            assert [p['step'] for p in c]==CHECK
            for p in c:
                assert abs((p['match']+p['conflict'])/2-p['distant'])<1e-6
                for k in ['distant','local']:
                    assert abs(np.mean(p[k+'_by_verb'])-p[k+'_sensitivity'])<1e-6
                    assert p[k+'_both']<=p[k]+1e-6
                assert all(0<=p[k]<=1 for k in KEYS if k!='bits')
                records.append(dict(arm=a,seed=s,tokens=p['step']*192,**{k:p[k] for k in KEYS}))
            data[a].append(o)
    for name,lines in [('trajectories',records)]:
        with (OUT/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(lines[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(lines)
    contrasts=[]
    for a,b in PAIRS:
        for k in KEYS:
            d=np.array([auc(l['curve'],k)-auc(r['curve'],k) for l,r in zip(data[a],data[b])])*(-1 if k=='bits' else 100)
            # Exact paired sign-flip reference under exchangeability. Exploratory.
            flips=np.array(list(product([-1,1],repeat=len(d))))
            p=float(np.mean(abs(flips@d)>=abs(d.sum())-1e-10))
            contrasts.append(dict(first=a,reference=b,metric=k,average=float(d.mean()),seeds=d.tolist(),p=p))
            if k in ['local_sensitivity','distant_sensitivity','conflict']:
                print(a,b,k,round(d.mean(),2),d.round(1),p)
    (OUT/'comparisons.json').write_text(json.dumps(contrasts,indent=2,allow_nan=False))
    for a in ARMS:
        pts=[o['curve'][-1] for o in data[a]]
        print(a,*[round(100*np.mean([p[k] for p in pts]),2) for k in KEYS[:6]],round(np.mean([o['test_bits'] for o in data[a]]),3))
    # Keep the original report available, including all sources and replication tables.
    old=Path(sys.argv[1]).read_text()
    body=old.split('</header>')[1].split('</html>')[0]
    html=Path('guide.html.in').read_text().replace('<!--ORIGINAL-->',body)
    rep=[[read(Path('results/study2/replication')/f'{a}-{s}.json')['criterion'] for a in ['rich','broken']] for s in range(101,111)]
    obj=dict(labels=LABEL,runs=data,comparisons=contrasts,rep=rep)
    Path(sys.argv[2]).write_text(html.replace('/*RECORDS*/',json.dumps(obj,separators=(',',':'),allow_nan=False)))

if __name__=='__main__': build()
