"""The testing bar for this repo (see CLAUDE.md): flat tests, one behavior each,
arrange-act-assert inline, explicit tolerances, CPU-only, no downloads. Run from the
repo root (needs timm 0.9.12):

    python -m unittest tests.test_exemplar -v
"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backbone_pretraining.model_utils.vit import HiViT
from backbone_pretraining.other_utils.build_args import parse_train_args


def tiny_model():
    # a two-block ViT at 64px: random init, no download, sub-second on CPU
    args = parse_train_args(ret_parser=True).parse_args([])
    args.num_classes = 10
    return HiViT(img_size=64, patch_size=16, embed_dim=192, depth=2, num_heads=3, args=args)


class TestExemplar(unittest.TestCase):
    def test_model_returns_one_logit_tensor(self):
        torch.manual_seed(0)
        model = tiny_model().eval()
        logits = model(torch.randn(2, 3, 64, 64))
        self.assertIsInstance(logits, torch.Tensor)
        self.assertEqual(logits.shape, (2, 10))

    def test_forward_has_no_nans(self):
        torch.manual_seed(1)
        model = tiny_model().eval()
        self.assertFalse(torch.isnan(model(torch.randn(2, 3, 64, 64))).any(), 'forward produced NaNs')

    def test_gradients_flow_to_every_trainable_param(self):
        torch.manual_seed(2)
        model = tiny_model().train()
        model(torch.randn(2, 3, 64, 64)).sum().backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f'{name} got no gradient')
                self.assertGreater(p.grad.pow(2).sum().item(), 0, f'{name} gradient is zero')

    def test_batch_independence(self):
        torch.manual_seed(3)
        model = tiny_model().eval()
        x = torch.randn(2, 3, 64, 64, requires_grad=True)
        model(x)[0].sum().backward()  # loss from sample 0 only
        self.assertGreater(x.grad[0].abs().sum().item(), 0)
        torch.testing.assert_close(x.grad[1], torch.zeros_like(x.grad[1]), rtol=0, atol=0)

    def test_single_optimizer_step_reduces_loss(self):
        torch.manual_seed(4)
        model = tiny_model().eval()  # eval: dropout off, loss change is pure SGD
        x = torch.randn(2, 3, 64, 64)
        target = torch.tensor([1, 7])
        opt = torch.optim.SGD(model.parameters(), lr=1e-2)
        before = torch.nn.functional.cross_entropy(model(x), target)
        before.backward()
        opt.step()
        after = torch.nn.functional.cross_entropy(model(x), target)
        self.assertLess(after.item(), before.item())

    def test_save_reload_roundtrip_outputs_identical(self):
        torch.manual_seed(5)
        model = tiny_model().eval()
        fresh = tiny_model().eval()
        missing = fresh.load_state_dict(model.state_dict())
        self.assertEqual(list(missing.missing_keys), [])
        x = torch.randn(2, 3, 64, 64)
        # Bit-identical: the reloaded model must be the same model, not an approximation.
        torch.testing.assert_close(fresh(x), model(x), rtol=0, atol=0)

    def test_inference_deterministic_given_seed(self):
        outs = []
        for _ in range(2):
            torch.manual_seed(6)
            outs.append(tiny_model().eval()(torch.randn(2, 3, 64, 64)))
        torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
