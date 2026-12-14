"""Download pinned public corpora locally. No data redistribution."""
from pathlib import Path
import hashlib, subprocess, json

DATA = Path('.pane/scratch/data')
UD = 'https://raw.githubusercontent.com/UniversalDependencies/UD_'
BLIMP = 'https://raw.githubusercontent.com/alexwarstadt/blimp/3e56b06fcabca9b30822fc66435fca6b1aa40bb1/data/'
SETS = ['regular_plural_subject_verb_agreement_1','distractor_agreement_relative_clause',
        'determiner_noun_agreement_1','anaphor_number_agreement']
urls = {}
for tree, name in [('Hebrew-HTB','he_htb'),('Turkish-IMST','tr_imst'),
                   ('French-GSD','fr_gsd'),('English-EWT','en_ewt')]:
    for split in (['train','dev','test'] if name.startswith('en') else ['train']):
        urls[name[:2]+split] = f'{UD}{tree}/r2.15/{name}-ud-{split}.conllu'
urls.update({name: BLIMP + name + '.jsonl' for name in SETS})

def manifest():
    return {k:hashlib.sha256((DATA/k).read_bytes()).hexdigest() for k in urls}

if __name__ == '__main__':
    DATA.mkdir(parents=True,exist_ok=True)
    lock = Path('checksums.json')
    expected = json.loads(lock.read_text()) if lock.exists() else {}
    for key,url in urls.items():
        dest = DATA/key
        if not dest.exists():
            temp = dest.with_suffix('.part')
            subprocess.run(['curl','-fsSL','--retry','3',url,'-o',str(temp)],check=True)
            if key in expected and hashlib.sha256(temp.read_bytes()).hexdigest()!=expected[key]:
                raise ValueError(key)
            temp.replace(dest)
        print(key,dest.stat().st_size)
    if expected and manifest()!=expected:
        raise ValueError('Data mismatch')
    if not expected:
        lock.write_text(json.dumps(manifest(),indent=2)+'\n')
