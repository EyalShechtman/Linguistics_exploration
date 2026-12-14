"""Follow-up fixed after seeing five exploratory seeds.
Primary outcome: split minus whole on postposed distractor conflicts with
unpracticed subjects and near/with after 36,864 labeled examples.
Secondary: same contrast with a fronted distractor. Report all eight seeds.
"""
import teach as core
from endings import SCHEDULE
from teach import *
CONF=LAB/'confirmation'
NEW=range(61,69)

def holdout(s):
    block=(s-61)//4
    start=((s-61)%4)*4
    order=random.Random(702+block).sample(NOUNS,len(NOUNS))
    return order[start:start+4]

def validate(s):
    m=model_new(s)
    fit(m,stream('en',s),SimpleNamespace(**CFG),s+200)
    core.TEST_NOUNS=holdout(s)
    core.TRAIN_NOUNS=[n for n in NOUNS if n not in core.TEST_NOUNS]
    record=dict(seed=s,held=core.TEST_NOUNS)
    for kind in ['whole','split']:
        record[kind]=core.teach('scratch',s,'mixed',m.state_dict(),kind=='split',SCHEDULE)['curve']
    return record

if __name__=='__main__':
    torch.set_num_threads(1)
    CONF.mkdir(parents=True,exist_ok=True)
    for seed in (list(map(int,sys.argv[1:])) or NEW):
        path=CONF/f'{seed}.json'
        if path.exists():continue
        r=validate(seed)
        temp=path.with_suffix('.part')
        temp.write_text(json.dumps(r,indent=2))
        temp.replace(path)
        print(seed,r['held'],*[r[k][-1]['post_unseen_conflict'] for k in ['whole','split']],flush=True)
