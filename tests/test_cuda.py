import unittest

import torch

from coseltune import select
from coseltune.adapters import trainable
from coseltune.model import coseltune_loss
from examples.smoke import tiny_model


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
class CUDAIntegration(unittest.TestCase):
    def test_both_families_and_attention_scans(self):
        for family in ("llama", "qwen3"):
            model = tiny_model(family, "cuda")
            ids = torch.randint(3, 128, (2048,), device="cuda")
            for d, prompt in [(1500, 1510), (1980, 1990)]:
                labels = ids.clone()
                labels[:prompt] = -100
                mask = select(labels.tolist(), d, example_id="cuda")
                model.zero_grad(set_to_none=True)
                loss = coseltune_loss(model, ids, labels, d, mask)
                loss.backward()
                for name, p in trainable(model).items():
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    if name.endswith(".B"):
                        self.assertGreater(p.grad.count_nonzero().item(), 0)
                with torch.no_grad():
                    dense = coseltune_loss(model, ids, labels, d, mask, full_backward=True)
                torch.testing.assert_close(loss, dense, atol=2e-3, rtol=1e-3)
