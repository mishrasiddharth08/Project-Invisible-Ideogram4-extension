"""Small real forwards and optional local checkpoint contract checks."""
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_ideogram_lib.modeling_ideogram46 import Ideogram46Config, Ideogram46Transformer


class Model46Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        torch.set_num_threads(2)
        self.config = dict(emb_dim=32, num_layers=2, num_heads=2,
                           intermediate_size=48, adanln_dim=8, in_channels=4,
                           ref_in_channels=8, llm_features_dim=6,
                           mrope_section=(2, 1, 1))
        self.model = Ideogram46Transformer(Ideogram46Config(**self.config)).eval()
        self.inputs = dict(llm_features=torch.randn(2, 2, 6), x=torch.randn(2, 7, 4),
                           ref_latents=torch.randn(2, 7, 8), t=torch.tensor([.6, .3]),
                           position_ids=torch.arange(7).reshape(1, 7, 1).expand(2, 7, 3),
                           segment_ids=torch.tensor([[0]*7, [-1, 0, 0, 0, 0, 0, 0]]),
                           indicator=torch.tensor([[3, 3, 5, 5, 2, 2, 2], [-1, 3, 5, 5, 2, 2, 2]]))

    @torch.no_grad()
    def test_reference_conditioning_masks_and_compact_cache(self):
        kw = self.inputs
        expected = self.model(**kw)
        cache = {}
        torch.testing.assert_close(self.model(**kw, text_cache=cache), expected)
        torch.testing.assert_close(self.model(**kw, text_cache=cache), expected)
        padded = dict(kw, llm_features=F.pad(kw['llm_features'], (0, 0, 0, 5)))
        torch.testing.assert_close(self.model(**padded), expected)
        masked = kw['ref_latents'].clone()
        masked[:, [0, 1, 4, 5, 6]] += 100
        torch.testing.assert_close(self.model(**dict(kw, ref_latents=masked)), expected)
        changed = kw['ref_latents'].clone()
        changed[:, 2:4] += 2
        self.assertFalse(torch.allclose(self.model(**dict(kw, ref_latents=changed))[:, 4:], expected[:, 4:]))

    @torch.no_grad()
    def test_matches_official_upstream_when_available(self):
        root = Path(__file__).resolve().parents[2] / 'ideogram46-upstream/src/ideogram4'
        if not root.exists():
            self.skipTest('Optional official checkout not present')
        package = types.ModuleType('ideogram4')
        package.__path__ = [str(root)]
        previous = sys.modules.get('ideogram4')
        sys.modules['ideogram4'] = package
        try:
            spec = importlib.util.spec_from_file_location('official_model46', root / 'modeling_ideogram4_6.py')
            official = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = official
            spec.loader.exec_module(official)
            model = official.Ideogram4_6Transformer(official.Ideogram4_6Config(**self.config)).eval()
            model.load_state_dict(self.model.state_dict(), strict=True)
            kw = dict(self.inputs, llm_features=F.pad(self.inputs['llm_features'], (0, 0, 0, 5)))
            torch.testing.assert_close(self.model(**kw), model(**kw), rtol=1e-5, atol=1e-6)
        finally:
            if previous is None:
                sys.modules.pop('ideogram4', None)
            else:
                sys.modules['ideogram4'] = previous

    def test_missing_and_wrong_reference_latents_rejected(self):
        with self.assertRaises(ValueError):
            self.model(**dict(self.inputs, ref_latents=None))
        with self.assertRaises(ValueError):
            self.model(**dict(self.inputs, ref_latents=torch.zeros(2, 7, 4)))

    def test_real_bf16_checkpoint_header_when_available(self):
        path = Path(os.environ.get('IDEOGRAM46_TEST_CHECKPOINT', ''))
        if not path.is_file():
            self.skipTest('Optional local BF16 checkpoint not present')
        from safetensors import safe_open
        with safe_open(str(path), framework='pt') as checkpoint:
            self.assertEqual(checkpoint.get_slice('ref_latent_proj.weight').get_shape(), [4608, 512])
            self.assertEqual(checkpoint.get_slice('reference_latent_indicator.weight').get_shape(), [2, 4608])
            with torch.device('meta'):
                model = Ideogram46Transformer(Ideogram46Config())
            self.assertEqual(set(checkpoint.keys()), set(model.state_dict()))
            for name, value in model.state_dict().items():
                self.assertEqual(checkpoint.get_slice(name).get_shape(), list(value.shape), name)


if __name__ == '__main__':
    unittest.main()
