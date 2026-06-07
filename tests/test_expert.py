import numpy as np
import pytest

from env.expert import expert_action, shortest_path_actions
from env.make_env import make_env
from model.policy import parse_action


@pytest.mark.parametrize(
        "env_id",
        [
            "MiniGrid-Empty-Random-5x5-v0",
            "MiniGrid-Empty-Random-6x6-v0",
            "MiniGrid-Empty-8x8-v0",
            "MiniGrid-Empty-16x16-v0",
        ]
)
def test_expert_is_optimal(env_id):
    n = 100
    for s in range(n):
        env = make_env(env_id, seed=10_000 + s)
        env.reset(seed=10_000 + s)
        plan_len = len(shortest_path_actions(env))
        term = trunc = False
        steps = 0
        while not (term or trunc):
            _, _, term, trunc, _ = env.step(expert_action(env))
            steps += 1
        assert term and not trunc, f"{env_id} seed {s} не раскрыт"
        assert steps == plan_len, f"{env_id} seed {s}: {steps} != {plan_len}"


def test_action_space_is_discrete_3():
    env = make_env("MiniGrid-Empty-Random-6x6-v0")
    assert env.action_space.n == 3


def test_rgb_observation_shape():
    env = make_env("MiniGrid-Empty-Random-6x6-v0", tile_size=32)
    obs, _ = env.reset(seed=0)
    assert obs["image"].ndim == 3 and obs["image"].shape[2] == 3
    assert obs["image"].dtype == np.uint8


@pytest.mark.parametrize(
        "text,expected,valid",
        [
            ("forward", 2, True),
            (" left", 0, True),
            ("Plan: goal to the right. I will turn right.\nAction: right", 1, True),
            ("I think Action: forward now", 2, True),
            ("left then Action: forward", 2, True),  # last action after Action: wins
            ("complete garbage", 2, False),
        ]
)
def test_parse_action(text, expected, valid):
    a, v = parse_action(text)
    assert a == expected and v == valid
