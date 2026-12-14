import unittest

from agentic_opd.slime.loss import sampled_token_terms

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "autograd requires the training environment")
class SampledTokenLossTests(unittest.TestCase):
    def test_teacher_scores_change_gradient_direction_and_masks_are_respected(self):
        logprobs = torch.tensor([-2.0, -2.0, -2.0], requires_grad=True)
        teacher = torch.tensor([-1.0, -3.0, -1.0], requires_grad=True)
        rollout = logprobs.detach().clone().requires_grad_()
        terms, gap, ratio = sampled_token_terms(logprobs, teacher, rollout, max_ratio=1.2)
        (terms * torch.tensor([1.0, 1.0, 0.0])).sum().backward()
        torch.testing.assert_close(logprobs.grad, torch.tensor([-1.0, 1.0, 0.0]))
        torch.testing.assert_close(gap, torch.tensor([-1.0, 1.0, -1.0]))
        torch.testing.assert_close(ratio, torch.ones(3))
        self.assertIsNone(teacher.grad)
        self.assertIsNone(rollout.grad)

    def test_importance_ratio_is_capped_without_removing_policy_gradient(self):
        logprob = torch.tensor([-1.0], requires_grad=True)
        terms, _, ratio = sampled_token_terms(logprob, torch.tensor([-2.0]), torch.tensor([-80.0]), 1.2)
        terms.sum().backward()
        torch.testing.assert_close(ratio, torch.tensor([1.2]))
        torch.testing.assert_close(logprob.grad, torch.tensor([1.2]))
