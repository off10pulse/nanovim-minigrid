from __future__ import annotations

import argparse
import json
import os
import random

import torch
from PIL import Image

from eval.evaluate import evaluate
from model.nanovlm_backend import BackendConfig, NanoVLMBackend
from model.policy import Policy


def load_records(data_dir):
    recs = []
    with open(os.path.join(data_dir, "data.jsonl")) as f:
        for line in f:
            recs.append(json.loads(line))
    for r in recs:
        r["_abspath"] = os.path.join(data_dir, r["image"])
    return recs


def make_sampler(records, balance: bool):
    if not balance:
        order = list(records)
        random.shuffle(order)

        def gen():
            i = 0
            while True:
                if i >= len(order):
                    random.shuffle(order)
                    i = 0
                yield order[i]
                i += 1
        g = gen()
        return lambda: next(g)

    by_class = {0: [], 1: [], 2: []}
    for r in records:
        by_class[r["action"]].append(r)
    classes = [c for c in by_class if by_class[c]]
    return lambda: random.choice(by_class[random.choice(classes)])


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = NanoVLMBackend(BackendConfig(model_id=args.model_id, device=device))
    policy = Policy(backend, output_format=args.format)
    backend.train()

    records = load_records(args.data)
    sample = make_sampler(records, balance=args.balance)

    opt = torch.optim.AdamW(
        backend.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    os.makedirs(args.out, exist_ok=True)
    curve = []
    accum_loss = 0.0

    for step in range(1, args.steps + 1):
        opt.zero_grad()
        batch = [sample() for _ in range(args.batch_size)]
        step_loss = 0.0
        for r in batch:
            img = Image.open(r["_abspath"]).convert("RGB")
            plan = r.get("plan") if args.format == "text_action" else None
            l = policy.sft_loss(img, r["action"], plan=plan) / len(batch)
            l.backward()
            step_loss += float(l.detach())
        torch.nn.utils.clip_grad_norm_(list(backend.parameters()), args.grad_clip)
        opt.step()
        accum_loss += step_loss

        if step % args.log_every == 0:
            print(f"step {step}/{args.steps}  loss {accum_loss/args.log_every:.4f}")
            accum_loss = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            backend.eval()
            metrics = evaluate(
                policy,
                env_ids=args.eval_env_ids,
                n_episodes=args.eval_episodes,
                seed_base=900_000
            )
            metrics["step"] = step
            curve.append(metrics)
            print(f"  [eval] step {step}: {metrics}")
            with open(os.path.join(args.out, "curve.json"), "w") as f:
                json.dump(curve, f, indent=2)
            backend.save(os.path.join(args.out, "checkpoint"))
            backend.train()

    print("SFT закончен. Кривые сохранены в ", os.path.join(args.out, "curve.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["action", "text_action"], default="action")
    p.add_argument("--model-id", default="lusxvr/nanoVLM-230M-8k")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--balance", action="store_true",
        help="class-balanced sampling (SFT improvement)"
    )
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument(
        "--eval-env-ids",
        nargs="+",
        default=[
            "MiniGrid-Empty-Random-5x5-v0",
            "MiniGrid-Empty-Random-6x6-v0",
            "MiniGrid-Empty-8x8-v0"
        ]
    )
    train(p.parse_args())
