"""Corpus descriptors for interpreting the natural-language comparisons."""
from collections import defaultdict,Counter
from fetch import DATA
from signals import rows,split,stress,dictionary
import json
from pathlib import Path
import numpy as np

def morphology(key):
    forms = defaultdict(Counter)
    tokens,features = 0,0
    for line in (DATA/key).read_text().splitlines():
        parts = line.split('\t')
        if not parts[0].isdigit():
            continue
        _,word,lemma,pos,_,feats = parts[:6]
        if lemma=='_' or pos not in ['VERB','NOUN','ADJ']:
            continue
        forms[pos,lemma][word.lower()] += 1
        tokens += 1
        features += len(feats.split('|')) if feats!='_' else 0
    # Expected unique forms in a ten-token sample without replacement.
    from math import comb
    counts = []
    for c in forms.values():
        n = sum(c.values())
        if n>=10:
            counts.append(sum(1-comb(n-f,10)/comb(n,10) for f in c.values()))
    return dict(sentences=len(rows(key)),tokens=tokens,features=features/tokens,
                eligible=len(counts),forms=float(np.mean(counts)))

if __name__=='__main__':
    audit = {key:morphology(key+'train') for key in ['he','tr','fr','en']}
    words = [w.lower() for s in split()[0] for w,pos in rows('entrain')[s] if pos!='PUNCT']
    audit['stress_dictionary_fraction'] = sum(w in dictionary() for w in words)/len(words)
    audit['english_sentences'] = list(map(len,split()))
    Path('results/audit.json').write_text(json.dumps(audit,indent=2))
    print(audit)
