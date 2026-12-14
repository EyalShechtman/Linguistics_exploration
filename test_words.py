import unittest
import numpy as np
import torch
from wordstudy import *

class WordChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.vocab=corpus('en')[1]
        cls.data=probe(cls.vocab)

    def test_pair_balance(self):
        x,idx,q,verbs=self.data
        self.assertEqual(x.shape,(2016,6))
        self.assertEqual(len(set(tuple(r) for r in x.tolist())),2016)
        self.assertEqual([(q==v).sum().item() for v in [-1,0,1]],[48,480,480])
        self.assertTrue(((x[::2]!=x[1::2]).sum(-1)==1).all())
        self.assertTrue((x!=1).all())
        self.assertTrue((verbs>1).all())
        self.assertTrue((idx[::2]==idx[1::2]).all())

    def test_displayed_examples(self):
        x,*_=self.data
        reverse={i:w for w,i in self.vocab.items()}
        for j in range(4):
            text=' '.join(reverse[int(i)] for i in x[6+j,1:])
            self.assertEqual(text,'the dog'+'s'*(j%2)+' near the cat'+'s'*(j//2))

    def test_shuffled_words(self):
        a,b=(stream(k,41) for k in ('he','he_shuffle'))
        np.testing.assert_array_equal(a==0,b==0)
        np.testing.assert_array_equal(np.bincount(a),np.bincount(b))
        self.assertFalse(np.array_equal(a,b))

    def test_identical_logit_control(self):
        m=model_new(41)
        with torch.no_grad():
            m.head.weight.zero_()
            m.head.bias.zero_()
        res=evaluate(m,self.data,(torch.zeros(1,24,dtype=torch.long),)*2)
        for key in ['match','conflict','local','distant','distant_sensitivity','local_sensitivity']:
            self.assertEqual(res[key],.5)
        self.assertAlmostEqual(res['bits'],10,places=4)

    def test_oracle_and_recency(self):
        # An oracle reads the first noun. A shortcut instead reads the last noun.
        x,idx,q,v=self.data
        class Oracle(nn.Module):
            def __init__(self,recency):
                super().__init__()
                self.pos=torch.zeros(24,1)
                self.layers=nn.Identity()
                self.recency=recency
            def embed(self,t):
                ids=torch.tensor([vocab[n+'s'] for n in NOUNS])
                z=torch.isin(t,ids).float()*2-1
                if not self.recency:
                    # Use first lexical noun, even in a longer lead-in.
                    mask=torch.isin(t,torch.tensor([vocab[n+s] for n in NOUNS for s in ['','s']]))
                    z=z.gather(1,mask.int().argmax(1)[:,None]).expand_as(z)
                return z[:,:,None]
            def head(self,h):
                logits=torch.zeros(len(h),V)
                logits[:,v[:,1]]=h
                return logits
            def forward(self,t):
                return torch.zeros(*t.shape,V)
        vocab=self.vocab
        for recency in [False,True]:
            m=Oracle(recency)
            result=evaluate(m,self.data,(torch.zeros(1,24,dtype=torch.long),)*2)
            self.assertEqual(result['match'],1)
            self.assertEqual(result['conflict'],float(not recency))
            self.assertEqual(result['distant_sensitivity'],.5 if recency else 1)

if __name__=='__main__':
    unittest.main()
