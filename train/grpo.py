from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from env.make_env import make_env
from eval.evaluate import evaluate
from model.nanovlm_backend import BackendConfig, NanoVLMBackend
from model.policy import Policy
from train.grpo_utils import collect_group, grpo_step_loss, group_advantages


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    backend = NanoVLMBackend(BackendConfig(model_id=args.init, device=device))
    policy = Policy(backend, output_format=args.format)

    ref_backend = NanoVLMBackend(BackendConfig(model_id=args.init, device=device))
    ref_backend.eval()
    for p in ref_backend.parameters():
        p.requires_grad_(False)
    ref_policy = Policy(ref_backend, output_format=args.format)

    opt = torch.optim.AdamW(backend.parameters(), lr=args.lr)
    env = make_env(args.train_env_id, max_steps=args.max_steps)

    os.makedirs(args.out, exist_ok=True)
    curve = []
    env_steps = 0
    rng = np.random.default_rng(args.seed)

    for it in range(1, args.iterations + 1):
        backend.eval()
        all_trajs, all_adv = [], []
        batch_returns, batch_succ = [], []
        for _ in range(args.prompts_per_iter):
            seed = int(rng.integers(0, 2**31 - 1))
            trajs = collect_group(policy, env, seed, args.group_size,
                                  temperature=args.temperature, max_steps=args.max_steps)
            env_steps += sum(t.length for t in trajs)
            returns = np.array([t.ret for t in trajs], dtype=np.float64)
            adv = group_advantages(returns)
            all_trajs.extend(trajs)
            all_adv.extend(adv.tolist())
            batch_returns.extend(returns.tolist())
            batch_succ.extend([t.success for t in trajs])

        backend.train()
        for _ in range(args.update_epochs):
            opt.zero_grad()
            n_dec = sum(len(t.steps) for t in all_trajs) or 1
            kl_sum = cf_sum = 0.0
            for traj, adv in zip(all_trajs, all_adv):
                for st in traj.steps:
                    l, kl, cf = grpo_step_loss(
                        policy,
                        ref_policy,
                        st,
                        adv,
                        clip_eps=args.clip_eps,
                        kl_coef=args.kl_coef
                    )
                    (l / n_dec).backward()
                    kl_sum += kl
                    cf_sum += cf
            torch.nn.utils.clip_grad_norm_(list(backend.parameters()), args.grad_clip)
            opt.step()
            m = {"kl": kl_sum / n_dec, "clipfrac": cf_sum / n_dec, "n_decisions": n_dec}

        if it % args.log_every == 0:
            print(
                f"iter {it}/{args.iterations} env_steps {env_steps}  "
                f"train_return {np.mean(batch_returns):.3f}  "
                f"train_SR {np.mean(batch_succ):.3f}  "
                f"kl {m['kl']:.4f} clipfrac {m['clipfrac']:.3f}"
            )

        if it % args.eval_every == 0 or it == args.iterations:
            backend.eval()
            metrics = evaluate(
                policy,
                env_ids=args.eval_env_ids,
                n_episodes=args.eval_episodes,
                seed_base=900_000
            )
            metrics.update({
                "iter": it,
                "env_steps": env_steps,
                "train_return": float(np.mean(batch_returns)),
                "kl": m["kl"]
            })
            curve.append(metrics)
            print(f"[eval] iter {it} env_steps {env_steps}: {metrics}")
            with open(os.path.join(args.out, "curve.json"), "w") as f:
                json.dump(curve, f, indent=2)
            backend.save(os.path.join(args.out, "checkpoint"))

    print("GRPO закончен. Кривые сохранены в ", os.path.join(args.out, "curve.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="SFT checkpoint dir or hub id")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["action", "text_action"], default="action")
    p.add_argument("--train-env-id", default="MiniGrid-Empty-Random-6x6-v0")
    p.add_argument("--max-steps", type=int, default=64)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--prompts-per-iter", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-env-ids", nargs="+",
                   default=["MiniGrid-Empty-Random-5x5-v0",
                            "MiniGrid-Empty-Random-6x6-v0",
                            "MiniGrid-Empty-8x8-v0"])
    train(p.parse_args())
