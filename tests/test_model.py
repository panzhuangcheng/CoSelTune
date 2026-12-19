import unittest

import torch
from torch.nn import functional as F

from coseltune import select
from coseltune.adapters import LoRA, trainable
from coseltune.attention import forward_attention, selected_attention_vjp
from coseltune.model import coseltune_loss, selected_hidden
from examples.smoke import tiny_model


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_local_kv_and_state_gradient(self):
        torch.manual_seed(35)
        proj = LoRA(torch.nn.Linear(11, 8, bias=False), 3, 2.0, 42)
        proj.B.data.normal_()
        x = torch.randn(21, 11)
        pos = torch.tensor([3, 5, 17, 19])
        incoming = torch.randn(21, 8)
        dense_x = x.clone().requires_grad_()
        ref = proj(dense_x)
        dx, da, db = torch.autograd.grad(ref, (dense_x, proj.A, proj.B), incoming)
        for compress in (False, True):
            active = x[pos].requires_grad_()
            local = proj.local(x, active, pos, 15, compress=compress, symmetric=False)
            grads = torch.autograd.grad(local, (active, proj.A, proj.B), incoming)
            torch.testing.assert_close(local, ref)
            torch.testing.assert_close(grads[0], dx[pos])
            torch.testing.assert_close(grads[2], db)
            expected = da
            if compress:
                z = x[:15] @ proj.A.T
                m = torch.linalg.solve(z.T @ z + 1e-6 * torch.eye(3), z.T @ x[:15])
                approx = torch.cat((z @ m, x[15:]))
                expected = ((incoming * proj.scale) @ proj.B).T @ approx
            torch.testing.assert_close(grads[1], expected, atol=3e-5, rtol=1e-5)

    def test_tiled_gqa_against_autograd(self):
        torch.manual_seed(3)
        q, k, v = [torch.randn(h, 41, 8, dtype=torch.float64, requires_grad=True)
                   for h in (6, 2, 2)]
        pos = torch.tensor([1, 3, 12, 28, 32])
        original, lse = forward_attention(q[None], k[None], v[None], 0.3)
        keys, values = [x.repeat_interleave(3, dim=0) for x in (k, v)]
        scores = (q[:, pos] @ keys.transpose(-1, -2)) * 0.3
        allowed = torch.arange(41)[None, :] <= pos[:, None]
        ref = scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ values
        incoming = torch.randn_like(ref)
        torch.testing.assert_close(original[0, :, pos], ref)
        expected = torch.autograd.grad(ref, (q, k, v), incoming)
        got = selected_attention_vjp(
            q[:, pos], k, v, original[0, :, pos], lse[0, :, pos], pos, incoming,
            scale=0.3, visible_keys=33, query_block=2, key_block=7,
        )
        for x, y in zip(got, (expected[0][:, pos], *expected[1:]), strict=True):
            torch.testing.assert_close(x, y)

    def test_dense_equivalence_and_sparse_paths(self):
        for family in ("qwen3", "llama"):
            model = tiny_model(family)
            params = trainable(model)
            for name, p in params.items():
                if name.endswith(".B"):
                    p.data.normal_(std=0.03)
            ids = torch.randint(0, 128, (90,))
            for d, prompt in ((84, 87), (64, 65), (60, 85)):
                labels = ids.clone()
                labels[:prompt] = -100
                mask = select(labels.tolist(), d, example_id="test")
                hidden = selected_hidden(model, ids, d, mask)
                with torch.no_grad():
                    dense = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
                torch.testing.assert_close(hidden, dense[list(mask.positions)], atol=2e-5, rtol=2e-5)
                losses, gradients = [], []
                for symmetric in (False, True):
                    model.zero_grad(set_to_none=True)
                    loss = coseltune_loss(model, ids, labels, d, mask, symmetric=symmetric)
                    loss.backward()
                    losses.append(loss.item())
                    gradients.append({k: v.grad.clone() for k, v in params.items()})
                    self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
                self.assertEqual(losses[0], losses[1])
                for name in params:
                    if "q_proj" in name:
                        torch.testing.assert_close(gradients[0][name], gradients[1][name])
                self.assertTrue(any(not torch.allclose(gradients[0][k], gradients[1][k])
                                    for k in params if "v_proj" in k))
            # All states + exact inputs must recover ordinary LoRA backprop.
            mask = select(labels.tolist(), d, budget=1, example_id="all")
            exact = coseltune_loss(model, ids, labels, d, mask, compress=False)
            dense_logits = model(input_ids=ids[None], use_cache=False).logits[0]
            ref_loss = F.cross_entropy(dense_logits[:-1], labels[1:])
            torch.testing.assert_close(exact, ref_loss)
            exact_grads = torch.autograd.grad(exact, tuple(params.values()))
            ref_grads = torch.autograd.grad(ref_loss, tuple(params.values()))
            for x, y in zip(exact_grads, ref_grads, strict=True):
                torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
