"""CPU contract tests (requires the existing OpenPI Python environment)."""
import unittest

import torch
from model import prompt_attention, sample_mask, shuffled_actions, cpc_step


class TestPriming(unittest.TestCase):
    def test_visibility(self):
        # 3 observations, 2 VLM prompts, 2 expert prompts, 4 actions.
        pad = torch.ones(1, 11, dtype=torch.bool)
        pad[0, 1] = False
        m = prompt_attention(pad, 5, 2, 2)
        self.assertFalse(m[0, 0, 3])
        self.assertTrue(m[0, 3, 0])
        self.assertFalse(m[0, 5, 4])
        self.assertTrue(m[0, 5, 7])
        self.assertTrue(m[0, 8, 0])
        self.assertTrue(m[0, 8, 5])
        self.assertFalse(m[0, 8, 1])
        self.assertTrue(torch.equal(m[:, 5:], prompt_attention(pad, 5, 2, 2, 5)))

    def test_sap_mask(self):
        valid = torch.arange(50)[None] < torch.tensor([50, 17, 1])[:, None]
        mask = sample_mask(valid)
        self.assertEqual(mask.sum(1).tolist(), [40, 17, 1])
        self.assertFalse(bool((mask & ~valid).any()))
        self.assertTrue(torch.equal(sample_mask(valid, full_mask=True), valid))

    def test_shuffle(self):
        valid = torch.arange(6)[None] < torch.tensor([4, 6])[:, None]
        x = torch.arange(12).reshape(2, 6, 1)
        y = shuffled_actions(x, valid)
        for i, n in enumerate((4, 6)):
            self.assertTrue(torch.equal(x[i, :n].sort(dim=0).values, y[i, :n].sort(dim=0).values))
            self.assertTrue(torch.equal(x[i, n:], y[i, n:]))

    def test_cpc(self):
        p = torch.nn.Parameter(torch.ones(3) * 10)
        q = torch.nn.Parameter(torch.ones(3) * 0.1)
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        optim = torch.optim.AdamW([{"params": [p]}, {"params": [q]}],
                                  lr=1e-3, weight_decay=0.0, foreach=False, fused=False)
        p0, q0 = p.detach().clone(), q.detach().clone()
        _, _, scale = cpc_step(optim, enabled=True)
        rp = float((p.detach() - p0).norm() / p0.norm())
        rq = float((q.detach() - q0).norm() / q0.norm())
        self.assertLess(scale, 1.0)
        self.assertLessEqual(rq, rp / 2 + 1e-7)


if __name__ == "__main__":
    unittest.main()
