import unittest
import numpy as np
from tokenizers import Tokenizer
from pathlib import Path
from cohere_context.decoder import parse_hints, PhraseBias, context_profile, looks_repetitive
from unittest.mock import patch

class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        from huggingface_hub import hf_hub_download
        path=os.environ.get("COHERE_TOKENIZER") or hf_hub_download("mlx-community/cohere-transcribe-2.0-nano-8bit","tokenizer.json")
        cls.tok=Tokenizer.from_file(path)
    def test_parse(self):
        self.assertEqual(parse_hints('Names: Asgeir, Vaelthar','["asgeir","Dark Brotherhood"]'),('Asgeir','Vaelthar','Dark Brotherhood'))
        self.assertEqual(parse_hints('Please transcribe this audio.'),())
        self.assertEqual(len(parse_hints(','.join('Name'+chr(65+i//26)+chr(65+i%26) for i in range(200)))),96)
    def test_boundary_and_refund(self):
        b=PhraseBias(self.tok,['Asgeir'],3,16,100)
        ids=self.tok.encode('Asgeir',add_special_tokens=False).ids
        active=set();total=0.
        for token in ids:
            scores=np.zeros(16384,dtype=np.float32)
            roots=b.adjust(active,scores);total+=scores[token]
            active=b.advance(active,token,roots)
        self.assertAlmostEqual(total,16)
        scores=np.zeros(16384,dtype=np.float32)
        b.adjust(active,scores)
        self.assertAlmostEqual(total+scores[3],16)
        suffix=self.tok.token_to_id('ir')
        self.assertAlmostEqual(total+scores[suffix],0)
    def test_blocked_start_has_no_phantom_credit(self):
        b=PhraseBias(self.tok,['Asgeir'],3,16,1)
        token=self.tok.encode('Asgeir',add_special_tokens=False).ids[0]
        scores=np.zeros(16384,dtype=np.float32);scores[token]=-10
        roots=b.adjust(set(),scores)
        self.assertNotIn(token,roots)
        self.assertEqual(b.advance(set(),token,roots),set())
        self.assertEqual(scores[token],-10)
    def test_policy_selection(self):
        with patch.dict("os.environ",{"COHERE_CONTEXT_PROFILE":"auto"}):
            self.assertEqual(context_profile(["Asgeir"]), "focused")
            self.assertEqual(context_profile([str(i) for i in range(73)]), "crowded")
        with patch.dict("os.environ",{"COHERE_CONTEXT_PROFILE":"legacy"}):
            self.assertEqual(context_profile(["Asgeir"]), "legacy")
    def test_profile_strengths(self):
        for profile,short,long in [("legacy",16,16),("focused",16,20),("crowded",14,20)]:
            b=PhraseBias(self.tok,["Serana","Kynesgrove","Dark Brotherhood"],3,16,9,profile)
            ids=lambda name:tuple(self.tok.encode(name,add_special_tokens=False).ids)
            self.assertEqual(b.terminal[ids("Serana")],short)
            self.assertEqual(b.terminal[ids("Kynesgrove")],long)
            self.assertEqual(b.terminal[ids("Dark Brotherhood")],10)
    def test_repetition_guard(self):
        self.assertFalse(looks_repetitive([1,2,3,1,2,3]))
        self.assertFalse(looks_repetitive([1,1,1,2,3]))
        self.assertTrue(looks_repetitive([1,2,3]*5))
        self.assertTrue(looks_repetitive([1]*5))
        self.assertTrue(looks_repetitive([5]+[1,2]*5+[6]))
if __name__=='__main__':unittest.main()
