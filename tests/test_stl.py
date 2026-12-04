import torch
from torch.distributions import LogNormal

from remix import ELBOObjective, Mixture


def test_stl_detaches_lognormal_parameters_but_preserves_sample_gradient():
    logits = torch.tensor([0.0], requires_grad=True)
    loc = torch.tensor(0.0, requires_grad=True)
    scale = torch.tensor(0.5, requires_grad=True)
    q = Mixture(logits, [LogNormal(loc, scale)])
    z = torch.tensor([1.5], requires_grad=True)

    detached_log_prob = q.detach().log_prob(z.detach())
    torch.testing.assert_close(detached_log_prob, q.log_prob(z.detach()))
    value = ELBOObjective(lambda sample: sample, stl=True).evaluate(q, z)
    value.sum().backward()

    assert z.grad is not None
    assert logits.grad is None
    assert loc.grad is None
    assert scale.grad is None
