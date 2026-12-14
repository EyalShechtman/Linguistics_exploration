"""Re-run selected traces from random initialization and check every stored metric."""
from wordstudy import *
torch.set_num_threads(1)
v=corpus('en')[1]
probe_data=probe(v)
dev,test=[heldout(k,v) for k in ['endev','entest']]
for key in sys.argv[1:] or ['scratch-41','he-41','rich-42','stress-43']:
    expected=json.loads((OUT/(key+'.json')).read_text())
    actual=perform(expected['arm'],expected['seed'],probe_data,dev,test)
    np.testing.assert_allclose(actual['test_bits'],expected['test_bits'],atol=1e-5)
    for l,r in zip(actual['curve'],expected['curve'],strict=True):
        for k in l:
            np.testing.assert_allclose(l[k],r[k],atol=1e-5)
    print(key,'matched',flush=True)
