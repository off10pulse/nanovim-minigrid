from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
from minigrid.core.constants import DIR_TO_VEC

from env.expert import expert_action
from env.make_env import ACTION_NAMES, goal_position, make_env

_DIR_WORD = {0: "east (right)", 1: "south (down)", 2: "west (left)", 3: "north (up)"}
_ACTION_PHRASE = {0: "turn left", 1: "turn right", 2: "move forward"}


def make_plan(env, action_id: int) -> str:
    u = env.unwrapped
    ax, ay = int(u.agent_pos[0]), int(u.agent_pos[1])
    gx, gy = goal_position(env)
    facing = _DIR_WORD[int(u.agent_dir)]
    dx, dy = gx - ax, gy - ay
    horiz = "to the right" if dx > 0 else ("to the left" if dx < 0 else None)
    vert = "below me" if dy > 0 else ("above me" if dy < 0 else None)
    where = " and ".join([w for w in (horiz, vert) if w]) or "at my position"
    return (
        f"The green goal is {where} and I am facing {facing}. "
        f"I will {_ACTION_PHRASE[action_id]} to make progress toward it."
    )


def collect(out_dir, env_ids, episodes, seed=0, max_steps=None):
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    rng = random.Random(seed)
    records = []
    idx = 0
    from PIL import Image

    for ep in range(episodes):
        env_id = rng.choice(env_ids)
        env = make_env(env_id, max_steps=max_steps)
        s = seed * 1_000_000 + ep
        obs, _ = env.reset(seed=s)
        term = trunc = False
        while not (term or trunc):
            a = expert_action(env)
            plan = make_plan(env, a)
            img_path = os.path.join("images", f"{idx}.png")
            Image.fromarray(obs["image"]).save(os.path.join(out_dir, img_path))
            records.append({
                "image": img_path, "action": int(a),
                "action_name": ACTION_NAMES[a], "plan": plan, "env_id": env_id,
            })
            idx += 1
            obs, r, term, trunc, _ = env.step(a)

    with open(os.path.join(out_dir, "data.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    counts = np.bincount([r["action"] for r in records], minlength=3)
    print(f"Collected {len(records)} (obs, action) pairs from {episodes} episodes.")
    print("Action balance:", {ACTION_NAMES[i]: int(counts[i]) for i in range(3)})
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument(
        "--env-ids",
        nargs="+",
        default=[
            "MiniGrid-Empty-Random-5x5-v0",
            "MiniGrid-Empty-Random-6x6-v0"
        ]
    )
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None)
    a = p.parse_args()
    collect(a.out, a.env_ids, a.episodes, seed=a.seed, max_steps=a.max_steps)
