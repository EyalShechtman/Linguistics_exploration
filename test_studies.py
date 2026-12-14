import unittest
from collections import Counter
import numpy as np
import torch
import signals as s
from train import LM,batches,benchmark
from agreement import examples,criterion
from analyze import area
from fetch import manifest
import json
from pathlib import Path

class Checks(unittest.TestCase):
    def test_data(self):
        self.assertEqual(manifest(),json.loads(Path('checksums.json').read_text()))
        a,b = map(set,s.split())
        self.assertFalse(a & b)
        self.assertFalse((a|b) & (set(s.rows('endev'))|set(s.rows('entest'))))

    def test_hebrew(self):
        a,b = (s.source(k,11) for k in ['he','he_shuffle'])
        np.testing.assert_array_equal(np.bincount(a),np.bincount(b))
        np.testing.assert_array_equal(a==s.EOS,b==s.EOS)
        self.assertFalse(np.array_equal(a,b))

    def test_agreement(self):
        rich,broken,flat = [v.reshape(-1,10) for v in s.synthetic(7).values()]
        np.testing.assert_array_equal(rich[:,[1,4]],rich[:,[6,8]])
        for i in [6,8]:
            np.testing.assert_array_equal(np.sort(rich[:,i]),np.sort(broken[:,i]))
        self.assertLess(np.mean(broken[:,1]==broken[:,6]),.30)
        self.assertTrue((flat[:,[1,4,6,8]]==1).all())
        for v in (broken,flat):
            np.testing.assert_array_equal(rich[:,[0,2,3,5,7,9]],v[:,[0,2,3,5,7,9]])

    def test_degradation(self):
        for k in s.cues():
            a,b = s.source(k,5),s.source(k+'_shuffle',5)
            np.testing.assert_array_equal(np.bincount(a),np.bincount(b))
            self.assertFalse(np.array_equal(a,b))
            if k!='boundary':
                np.testing.assert_array_equal(a==s.EOS,b==s.EOS)
            self.assertLess(a[a!=s.EOS].max(),32)

    def test_no_lookahead(self):
        m = LM(16,1,64)
        a = torch.arange(64).view(1,64)
        b = a.clone()
        b[:,32:] = 65
        torch.testing.assert_close(m(a)[:,:32],m(b)[:,:32])

    def test_paired_training(self):
        stream = s.raw(s.split()[1])
        np.random.seed(1)
        a = list(batches(stream,3,4,64,55))
        np.random.seed(2)
        b = list(batches(stream,3,4,64,55))
        for (x,y),(u,v) in zip(a,b):
            torch.testing.assert_close(x,u)
            torch.testing.assert_close(y,v)
            torch.testing.assert_close(x[:,1:],y[:,:-1])

    def test_held_pairs(self):
        train,test = examples(False),examples(True)
        self.assertFalse(set(train)&set(test))
        for data in (train,test):
            counts = Counter((p,q) for _,p,q in data)
            self.assertEqual(len(counts),4)
            self.assertEqual(len(set(counts.values())),1)
        for pairs in benchmark(64,150).values():
            self.assertTrue(all(a!=b and max(len(a),len(b))<=65 for a,b in pairs))

    def test_summaries(self):
        self.assertEqual(area([dict(tokens=i,x=i) for i in (0,2,4,5)],'x'),3.5)
        points = [dict(examples=i,match=1,conflict=v) for i,v in enumerate([1,.2,.95,1])]
        self.assertIsNone(criterion(points[:3]))
        self.assertEqual(criterion(points),3)
