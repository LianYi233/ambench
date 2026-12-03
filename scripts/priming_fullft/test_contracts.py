"""CPU tests in the A100 OpenPI venv."""
import unittest
import torch
from model import sample_sap_mask, freeze_vlm_update, action_side_parameter
from run import next_phase, BOUNDARIES, phase_seed


class TestActionFirst(unittest.TestCase):
    def test_recovery_phase(self):
        from types import SimpleNamespace
        self.assertEqual(BOUNDARIES, (2000, 2500, 10000))
        self.assertEqual([next_phase(s) for s in (0, *BOUNDARIES)],
                         ["preparation", "bridge", "adaptation", "complete"])
        cfg = SimpleNamespace(seed=0)
        self.assertEqual([phase_seed(cfg, i) for i in range(3)], [0, 100000, 200000])

    def test_valid_mask(self):
        valid = torch.arange(50)[None] < torch.tensor([50, 37, 1])[:, None]
        mask = sample_sap_mask(valid)
        self.assertEqual(mask.sum(1).tolist(), [40, 37, 1])
        self.assertFalse(bool((mask & ~valid).any()))

    def test_group_names(self):
        for name in ("paligemma_with_expert.gemma_expert.model.layers.0.weight",
                     "action_in_proj.weight", "action_out_proj.bias", "time_mlp_in.weight",
                     "time_mlp_out.bias"):
            self.assertTrue(action_side_parameter(name))
        self.assertFalse(action_side_parameter("paligemma_with_expert.paligemma.model.weight"))

    def test_frozen_adamw(self):
        action = torch.nn.Parameter(torch.ones(3))
        vlm = torch.nn.Parameter(torch.ones(4))
        optim = torch.optim.AdamW([action, vlm], lr=0.1, weight_decay=0.1)
        old = vlm.detach().clone()
        action.grad = torch.ones_like(action)
        vlm.grad = torch.ones_like(vlm)
        freeze_vlm_update([vlm], action_only_objective=False)
        optim.step()
        self.assertTrue(torch.equal(vlm.detach(), old))
        self.assertNotIn(vlm, optim.state)
        self.assertFalse(torch.equal(action.detach(), torch.ones_like(action)))
        optim.zero_grad(set_to_none=True)
        (action.sum() + vlm.sum()).backward()
        optim.step()
        self.assertIn(vlm, optim.state)
        self.assertFalse(torch.equal(vlm.detach(), old))

    def test_reject_sap_visual_grad(self):
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        with self.assertRaises(RuntimeError):
            freeze_vlm_update([p], action_only_objective=True)


if __name__ == "__main__":
    unittest.main()
