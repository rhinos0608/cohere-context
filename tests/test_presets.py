import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from cohere_context import generate, get_preset, load_counts, PhraseBias
from cohere_context.presets import configuration
from cohere_context.precision import reject_edit, reconcile, unsupported_fusion


def feature(**overrides):
    return dict(i=3,j=5,k=3,l=4,a=["winter","hold"],b=["winterhold"],
                al=[-.53,-.01],bl=[-.97,-.01,-4.2],loss=4.64,
                add=["Winterhold"],remove=[],sim=1.,phon=1.,known=True,
                repeat=False,repeat_n=1,extension=False) | overrides


class PresetTests(unittest.TestCase):
    def test_compatibility_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            p, enabled, bias, gap, profile, counts = configuration()
            self.assertEqual((p.name, enabled, bias, gap, profile, counts),
                             ("recall", True, 16., 9., "auto", {}))

    def test_explicit_preset_wins_over_environment(self):
        with patch.dict(os.environ, {"COHERE_CONTEXT_PRESET":"legacy"}, clear=True):
            self.assertEqual(get_preset("precision").name, "precision")
            self.assertTrue(get_preset("precision").fusion)
            self.assertEqual(get_preset().name, "legacy")

    def test_existing_env_override(self):
        with patch.dict(os.environ, {"COHERE_CONTEXT_BIAS":"10","COHERE_CONTEXT_PROFILE":"crowded"}, clear=True):
            self.assertEqual(configuration("balanced")[2:5], (10.,9.,"crowded"))

    def test_stock_ignores_hints(self):
        m=Mock()
        with patch.dict(os.environ, {}, clear=True):
            self.assertIs(generate(m, "audio", hints=["Vaelthar"],preset="stock"),m.generate.return_value)
        m.generate.assert_called_once_with("audio")

    def test_no_hints_preserve_upstream(self):
        m=Mock()
        with patch.dict(os.environ, {}, clear=True):
            generate(m,"audio",preset="precision")
        m.generate.assert_called_once_with("audio")

    def test_adaptive_requires_counts(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError): configuration("adaptive")
            self.assertTrue(configuration("adaptive",{"name":32})[0].adaptive)

    def test_counts(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"counts.json"
            f.write_text(json.dumps({"Vaelthar":0,"Winterhold":32}))
            self.assertEqual(load_counts(f),{"vaelthar":0,"winterhold":32})
            for v in (-1,"2",True):
                f.write_text(json.dumps({"x":v}))
                with self.assertRaises(ValueError):load_counts(f)

    def test_reject_incompatible_profile(self):
        with patch.dict(os.environ, {"COHERE_CONTEXT_PROFILE":"legacy"}, clear=True):
            with self.assertRaises(ValueError): configuration("precision")

    def test_invalid_bias(self):
        with patch.dict(os.environ, {"COHERE_CONTEXT_BIAS":"nan"}, clear=True):
            with self.assertRaises(ValueError): configuration("balanced")

    def test_non_english_precision(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError): generate(Mock(),"audio",hints=["name"],preset="precision",language="de")


class VerificationTests(unittest.TestCase):
    def test_fusion(self):
        f=feature()
        self.assertTrue(unsupported_fusion(f))
        self.assertEqual(reconcile("How long will winter hold its grip?","How long will Winterhold its grip?",[f]),
                         "How long will winter hold its grip?")
        self.assertFalse(reject_edit(f,fusion=False))

    def test_ordinary_spelling_preserved(self):
        self.assertFalse(unsupported_fusion(feature(a=["caden"],b=["kaidan"],add=["Kaidan"])))
        self.assertFalse(unsupported_fusion(feature(al=[-.54,-.34],loss=.068)))

    def test_protect_other_term(self):
        self.assertTrue(reject_edit(feature(remove=["Dawnstar"])))

    def test_repetition(self):
        self.assertTrue(reject_edit(feature(repeat_n=2,loss=0)))

    def test_no_evidence(self):
        self.assertFalse(unsupported_fusion(feature(al=[])))
