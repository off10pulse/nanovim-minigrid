import numpy as np
import torch

from env.make_env import make_env
from model.policy import Policy
from tests.mock_backend import MockBackend
from train.grpo_utils import collect_group, grpo_loss, group_advantages


def test_group_advantage_properties():
    adv = group_advantages(np.array([1.0, 0.0, 0.0, 1.0]))
    assert abs(adv.mean()) < 1e-6
    assert np.allclose(group_advantages(np.array([0.5, 0.5, 0.5])), 0.0)


def test_grpo_loop_runs_and_backprops():
    backend = MockBackend()
    ref = MockBackend()
    ref.logits.requires_grad_(False)
    policy = Policy(backend, output_format="action")
    ref_policy = Policy(ref, output_format="action")
    env = make_env("MiniGrid-Empty-Random-5x5-v0", max_steps=32)
    opt = torch.optim.SGD(backend.parameters(), lr=0.5)
    rng = np.random.default_rng(0)

    trajs, adv = [], []
    for _ in range(4):
        seed = int(rng.integers(0, 2**31 - 1))
        g = collect_group(policy, env, seed, group_size=4, temperature=1.0, max_steps=32)
        assert all(len(t.steps) == t.length for t in g)
        trajs += g
        adv += group_advantages(np.array([t.ret for t in g])).tolist()

    opt.zero_grad()
    loss, m = grpo_loss(policy, ref_policy, trajs, np.array(adv), clip_eps=0.2, kl_coef=0.02)
    loss.backward()
    assert backend.logits.grad is not None
    assert m["kl"] >= 0.0
    opt.step()
