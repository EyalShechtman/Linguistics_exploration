import unittest
from collections import Counter
from markers import marked,marked_bank
from teach import *
from fresh import wiki

class ExtendedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.v=corpus('en')[1]

    def test_supervision(self):
        excluded={n+'s'*p for n in TEST_NOUNS for p in [0,1]}
        for mode in ['post','mixed','local']:
            for batch in training(41,mode,steps=12):
                cells=Counter((s.startswith(('the ','today the ','now the ')),verb,p) for s,verb,p in batch)
                self.assertEqual(len(cells),12 if mode=='mixed' else 6)
                self.assertEqual(set(cells.values()),{2} if mode=='mixed' else {4})
                for s,verb,p in batch:
                    self.assertFalse(set(s.split())&(excluded|{'near','with'}))
                    self.assertTrue(all(w in self.v for w in s.split()))
                    self.assertTrue(len(s.split())+3<=24)

    def test_bank(self):
        x,idx,meta=testbank(self.v)
        self.assertEqual(len(x),768)
        self.assertEqual(len(set(map(tuple,x.tolist()))),768)
        self.assertTrue((x[:,1:]>1).all())
        self.assertTrue((idx==5).all())
        p,q,h,f=meta.T
        for held in [0,1]:
            for front in [0,1]:
                cells=Counter((int(a),int(b)) for a,b in zip(p[(h==held)&(f==front)],q[(h==held)&(f==front)]))
                self.assertEqual(len(cells),4)
                self.assertEqual(set(cells.values()),{24 if held else 72})

    def test_shared_number(self):
        x,idx,meta=testbank(self.v,True)
        p,q,h,f=meta.T
        self.assertTrue(torch.equal(idx,5+p+q))
        self.assertTrue(torch.equal((x==V).sum(1),p+q))
        y,last,m=marked_bank(self.v)
        self.assertTrue(torch.equal(meta,m))
        self.assertTrue((last==7).all())
        self.assertTrue((y==V+1).sum(1).equal(p+q))
        self.assertTrue((y==V).sum(1).equal(2-p-q))

    def test_oracles(self):
        x,idx,meta=testbank(self.v)
        p,q,h,f=meta.T
        # Fixed noun order must fail on exactly one conflict frame.
        for guess in [torch.where(f==0,p,q),torch.where(f==0,q,p)]:
            self.assertEqual((guess[p!=q]==p[p!=q]).float().mean(),.5)

    def test_extra_text(self):
        if not Path('.pane/scratch/wiki.parquet').exists():self.skipTest('fresh.py fetches the optional text')
        data=wiki(self.v)
        self.assertTrue(len(data)>3600*192)
        self.assertLess(int(max(data)),V)

if __name__=='__main__':unittest.main()
