import random
import re
from functools import lru_cache
import numpy as np
from fetch import DATA

EOS = 256
VOCAB = 257

@lru_cache(None)
def rows(key):
    result = {}
    for block in (DATA/key).read_text().strip().split('\n\n'):
        lines = block.splitlines()
        sentence = next((s[9:] for s in lines if s.startswith('# text = ')), None)
        if sentence:
            words = [tuple(s.split('\t')[i] for i in (1,3)) for s in lines
                     if s.split('\t')[0].isdigit()]
            result[sentence] = words
    return result

@lru_cache(None)
def split():
    held = set(rows('endev')) | set(rows('entest'))
    keys = sorted(set(rows('entrain')) - held)
    random.Random(530).shuffle(keys)
    return keys[::3],keys[1::3]+keys[2::3]

def raw(sentences):
    return np.fromiter((v for s in sentences for v in [*s.encode(),EOS]),dtype=np.int64)

def natural(lang,seed,shuffle=False):
    rng = random.Random(seed)
    sentences = list(rows(lang+'train'))
    rng.shuffle(sentences)
    if shuffle:
        def scramble(s):
            words = s.split(' ')
            rng.shuffle(words)
            return ' '.join(words)
        sentences = [scramble(s) for s in sentences]
    return raw(sentences)

def synthetic(seed,n=20000):
    """Identical stems, intervening nouns, length and order. Vary only suffix slots."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n,10),dtype=np.int64)
    x[:,0] = rng.integers(10,50,n)
    x[:,1] = rng.integers(1,5,n) # number x class
    x[:,2] = 5
    x[:,3] = rng.integers(10,50,n)
    x[:,4] = rng.integers(1,5,n)
    x[:,5] = rng.integers(50,70,n)
    x[:,6] = x[:,1] # verb agrees with subject
    x[:,7] = rng.integers(70,90,n)
    x[:,8] = x[:,4] # resumptive marker
    x[:,9] = EOS
    outputs = {'rich':x.flatten()}
    for j in (6,8):
        rng.shuffle(x[:,j])
    outputs['broken'] = x.flatten()
    x[:,[1,4,6,8]] = 1
    outputs['flat'] = x.flatten()
    return outputs

@lru_cache(None)
def dictionary():
    import cmudict
    return cmudict.dict()

def stress(word):
    phones = dictionary().get(word.lower())
    if phones:
        return [int(p[-1])+1 for p in phones[0] if p[-1].isdigit()] or [4]
    return [4]*max(1,len(re.findall('[aeiouy]+',word.lower())))

@lru_cache(None)
def cues():
    tags = {tag:i+10 for i,tag in enumerate(sorted({tag for s in split()[0]
            for _,tag in rows('entrain')[s]}))}
    boundary,rhythm,pos = [],[],[]
    for sentence in split()[0]:
        for word,tag in rows('entrain')[sentence]:
            boundary.append(1)
            pos.append(tags[tag])
            if tag!='PUNCT':
                rhythm.extend(stress(word))
        for stream in (boundary,rhythm,pos):
            stream.append(EOS)
    return {k:np.array(v) for k,v in zip(('boundary','stress','pos'),(boundary,rhythm,pos))}

def source(arm,seed):
    if arm=='scratch':
        return None
    if arm in ('he','fr','tr','he_shuffle'):
        return natural(arm[:2],seed,arm.endswith('shuffle'))
    if arm in ('flat','rich','broken'):
        return synthetic(seed)[arm]
    if arm=='clear':
        return raw(split()[0])
    key = arm.removesuffix('_shuffle')
    stream = cues()[key].copy()
    if key!=arm:
        # Keep sentence lengths for stress/POS, destroy lengths for boundary.
        rng = np.random.default_rng(seed)
        mask = stream!=EOS if key!='boundary' else np.ones(len(stream),bool)
        stream[mask] = rng.permutation(stream[mask])
    return stream
