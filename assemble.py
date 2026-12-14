"""Audit and bundle the extended experiments into the offline report."""
import json,sys,hashlib,csv
from pathlib import Path
from collections import Counter
from statistics import mean
from itertools import product
from math import isclose,isfinite

root=Path('results')
def read(p):return json.loads(p.read_text())
def check(a,b):
    if isinstance(a,list):
        for x,y in zip(a,b,strict=True):check(x,y)
    else:assert isclose(a,b,abs_tol=2e-6),(a,b)

def directional(r):
    return r['distant_sensitivity']

def signflip(d):
    return mean(abs(sum(a*b for a,b in zip(d,signs)))>=abs(sum(d))-1e-9
                for signs in product([-1,1],repeat=len(d)))

def run():
    arms=['scratch','he','he_shuffle','tr','fr','rich','broken','flat','boundary','boundary_shuffle','stress','stress_shuffle','pos','pos_shuffle','clear']
    seq=range(41,46)
    ext=root/'extended'
    lab=root/'teaching'
    result={}
    flat=[]
    for arm in arms+['wiki']:
        history=[]
        for s in seq:
            old=read(root/'words'/f'{"scratch" if arm=="wiki" else arm}-{s}.json')
            obj=read(ext/f'{arm}-{s}.json')
            assert (obj['arm'],obj['seed'])==(arm,s)
            steps=obj['curve']
            assert [r['step'] for r in steps]==[1200,1800,2400,3600,4800]
            for k,v in steps[0].items():check(v,old['curve'][-1][k])
            for r in steps:
                check((r['match']+r['conflict'])/2,r['distant'])
                assert isfinite(r['bits'])
                flat.append({'arm':arm,'seed':s,**{k:v for k,v in r.items() if not isinstance(v,list)}})
            history.append(dict(seed=s,start=old['test_bits'],end=obj['test_bits'],points=steps))
        result[arm]=history
        print(arm,*[round(mean(r['points'][-1][k] for r in history)*100,2) for k in ['local','match','conflict','distant']],round(mean(r['end'] for r in history),3))
    with (ext/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(flat)
    def validate(points):
        for r in points:
            total=0
            for order,group,kind in product(('front','post'),('seen','unseen'),('match','conflict')):
                val=r[f'{order}_{group}_{kind}']
                assert 0<=val<=1
                total+=val*(3 if group=='seen' else 1)/16
            check(total,r['accuracy'])
    modes={}
    teaching=[]
    for arm in arms+['local','post','whole','split','marked']:
        modes[arm]=[]
        for s in seq:
            key=f'{arm}-{s}-mixed' if arm in arms else f'scratch-{s}-{arm}' if arm in ['post','local'] else f'{arm}-{s}'
            obj=read(lab/(key+'.json'))
            assert obj['seed']==s
            points=obj['curve']
            validate(points)
            assert [r['examples'] for r in points]==[i*24 for i in ([0,16,32,64,128,256,384]+([512,768,1024,1536] if arm in ['whole','split','marked'] else []))]
            modes[arm].append(points)
            teaching.extend(dict(arm=arm,seed=s,**r) for r in points)
    with (lab/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(teaching[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(teaching)
    prep={}
    for arm in ['whole','split','marked']:
        prep[arm]=[]
        for i,s in enumerate(seq):
            ps=read(lab/'prepositions'/f'{arm}-{s}.json')
            validate(ps.values())
            for key in ps['near']:
                check((ps['near'][key]+ps['with'][key])/2,modes[arm][i][-1][key])
            prep[arm].append(ps)
        print(arm,'held post/front',*[round(mean(r[-1][k+'_unseen_conflict'] for r in modes[arm])*100,2) for k in ['post','front']])
    conf=[read(lab/'confirmation'/f'{s}.json') for s in range(61,69)]
    assert [r['seed'] for r in conf]==list(range(61,69))
    assert sorted(Counter(n for r in conf for n in r['held']).values())==[2]*16
    for r in conf:
        for kind in ['whole','split']:
            validate(r[kind])
            assert r[kind][-1]['examples']==36864
    for frame in ['post','front']:
        k=frame+'_unseen_conflict'
        a,b=([r[z][-1][k] for r in conf] for z in ['whole','split'])
        d=[100*(y-x) for x,y in zip(a,b)]
        print(frame,mean(a),mean(b),d,mean(d),signflip(d))
    data=dict(history=result,supervised=modes,prep=prep,conf=conf)
    original=Path(sys.argv[1]).read_text()
    addition=Path('extension.html.in').read_text().replace('/*BUNDLE*/',json.dumps(data,allow_nan=False,separators=(',',':')))
    full=original.replace('<nav><div>','<nav><div><a href="#more">Extended study</a><a href="#suffix">Plural endings</a>').replace('<main>','<main>'+addition).replace('What did the models learn?', 'Earlier results at 230,400 targets').replace('Across 75 new training runs','Across the initial 75 word-level runs')
    assert full.count('id="more"')==1
    Path(sys.argv[2]).write_text(full)
if __name__=='__main__':run()
