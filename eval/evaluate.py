from __future__ import annotations

import argparse

import numpy as np

from env.make_env import make_env


def evaluate(
        policy,
        *,
        env_ids,
        n_episodes=100,
        seed_base=900_000,
        max_steps=None,
        temperature=0.0
):
    per_env = {}
    agg_succ, agg_ret, agg_len, agg_invalid = [], [], [], []

    for e_idx, env_id in enumerate(env_ids):
        env = make_env(env_id, max_steps=max_steps)
        succ, rets, lens, invalid = [], [], [], []
        for ep in range(n_episodes):
            seed = seed_base + e_idx * 100_000 + ep
            obs, _ = env.reset(seed=seed)
            term = trunc = False
            ret, steps, n_inv = 0.0, 0, 0
            while not (term or trunc):
                action, info = policy.act(
                    obs,
                    temperature=temperature,
                    do_sample=temperature > 0
                )
                n_inv += int(not info["valid"])
                obs, r, term, trunc, _ = env.step(action)
                ret += r
                steps += 1
            succ.append(int(term and not trunc))
            rets.append(ret)
            lens.append(steps)
            invalid.append(n_inv / max(steps, 1))
        per_env[env_id] = {
            "success_rate": float(np.mean(succ)),
            "avg_return": float(np.mean(rets)),
            "avg_length": float(np.mean(lens)),
            "invalid_frac": float(np.mean(invalid)),
        }
        agg_succ += succ
        agg_ret += rets
        agg_len += lens
        agg_invalid += invalid

    return {
        "success_rate": float(np.mean(agg_succ)),
        "avg_return": float(np.mean(agg_ret)),
        "avg_length": float(np.mean(agg_len)),
        "invalid_frac": float(np.mean(agg_invalid)),
        "per_env": per_env,
    }


if __name__ == "__main__":
    import torch

    from model.nanovlm_backend import BackendConfig, NanoVLMBackend
    from model.policy import Policy

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="checkpoint dir or hub id")
    p.add_argument("--format", choices=["action", "text_action"], default="action")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument(
        "--env-ids",
        nargs="+",
        default=[
            "MiniGrid-Empty-Random-5x5-v0",
            "MiniGrid-Empty-Random-6x6-v0",
            "MiniGrid-Empty-8x8-v0",
            "MiniGrid-Empty-16x16-v0"
        ]
    )
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = NanoVLMBackend(BackendConfig(model_id=a.checkpoint, device=device))
    backend.eval()
    policy = Policy(backend, output_format=a.format)
    metrics = evaluate(policy, env_ids=a.env_ids, n_episodes=a.episodes)
    import json
    print(json.dumps(metrics, indent=2))
