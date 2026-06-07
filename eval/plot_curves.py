from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt


def _load(path):
    with open(path) as f:
        return json.load(f)


def _xy(curve, ykey):
    x = [pt.get("env_steps", pt.get("step", i)) for i, pt in enumerate(curve)]
    y = [pt[ykey] for pt in curve]
    return x, y


def steps_to_target(curve, target=0.8):
    for pt in curve:
        if pt["success_rate"] >= target:
            return pt.get("env_steps", pt.get("step"))
    return None


def main(args):
    os.makedirs(args.out, exist_ok=True)
    runs = {}
    if args.sft:
        runs["SFT"] = _load(args.sft)
    if args.grpo_action:
        runs["GRPO-action"] = _load(args.grpo_action)
    if args.grpo_text:
        runs["GRPO-text+action"] = _load(args.grpo_text)

    for ykey, fname, ylabel in [
        ("success_rate", "success_rate_vs_steps.png", "Success rate"),
        ("avg_return", "return_vs_steps.png", "Average return"),
    ]:
        plt.figure(figsize=(6, 4))
        for name, curve in runs.items():
            x, y = _xy(curve, ykey)
            plt.plot(x, y, marker="o", label=name)
        plt.xlabel("Environment steps")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} vs environment steps")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, fname), dpi=150)
        plt.close()

    print("Sample efficiency (env steps to SR>=%.2f):" % args.target)
    for name, curve in runs.items():
        print(f"  {name}: {steps_to_target(curve, args.target)}")
    print("Figures written to", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sft")
    p.add_argument("--grpo-action")
    p.add_argument("--grpo-text")
    p.add_argument("--out", default="figures")
    p.add_argument("--target", type=float, default=0.8)
    main(p.parse_args())
