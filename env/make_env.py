from __future__ import annotations

import gymnasium as gym
from gymnasium import ActionWrapper
from gymnasium.spaces import Discrete
from minigrid.wrappers import RGBImgObsWrapper, RGBImgPartialObsWrapper

ACTIONS = {0: "left", 1: "right", 2: "forward"}
ACTION_NAMES = ["left", "right", "forward"]
NAME_TO_ID = {v: k for k, v in ACTIONS.items()}


class RestrictActions(ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = Discrete(3)

    def action(self, action: int) -> int:
        return int(action)


def make_env(
    env_id: str = "MiniGrid-Empty-Random-6x6-v0",
    *,
    seed: int | None = None,
    tile_size: int = 32,
    partial: bool = False,
    max_steps: int | None = None,
):
    kwargs = {} if max_steps is None else {"max_steps": max_steps}
    env = gym.make(env_id, **kwargs)
    env = RestrictActions(env)
    if partial:
        env = RGBImgPartialObsWrapper(env, tile_size=tile_size)
    else:
        env = RGBImgObsWrapper(env, tile_size=tile_size)
    if seed is not None:
        env.reset(seed=seed)
    return env


def goal_position(env) -> tuple[int, int]:
    from minigrid.core.world_object import Goal

    u = env.unwrapped
    for j in range(u.height):
        for i in range(u.width):
            cell = u.grid.get(i, j)
            if isinstance(cell, Goal):
                return (i, j)
    return (u.width - 2, u.height - 2)
