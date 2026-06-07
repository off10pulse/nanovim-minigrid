from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Step:
    image: object
    response_ids: list[int]
    old_logp: float


@dataclass
class Trajectory:
    steps: list[Step] = field(default_factory=list)
    ret: float = 0.0
    success: bool = False
    length: int = 0


def group_advantages(returns: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = returns.mean()
    std = returns.std()
    return (returns - mean) / (std + eps)


@torch.no_grad()
def collect_group(
        policy,
        env,
        seed: int,
        group_size: int,
        *,
        temperature: float,
        max_steps: int | None = None
) -> list[Trajectory]:
    trajs = []
    for _ in range(group_size):
        obs, _ = env.reset(seed=seed)
        traj = Trajectory()
        term = trunc = False
        ret = 0.0
        while not (term or trunc):
            action, info = policy.act(obs, temperature=temperature, do_sample=True)
            lp = policy.response_logprobs(info["image"], info["response_ids"]).sum().item()
            traj.steps.append(Step(
                image=info["image"],
                response_ids=info["response_ids"],
                old_logp=float(lp)
            ))
            obs, r, term, trunc, _ = env.step(action)
            ret += r
            traj.length += 1
            if max_steps is not None and traj.length >= max_steps:
                break
        traj.ret = ret
        traj.success = bool(term and not trunc)
        trajs.append(traj)
    return trajs


def grpo_step_loss(
        policy,
        ref_policy,
        step: "Step",
        adv: float,
        *,
        clip_eps=0.2,
        kl_coef=0.05
):
    adv_t = torch.tensor(float(adv))
    logp = policy.response_logprobs(step.image, step.response_ids)
    old = torch.tensor(step.old_logp)
    ratio = torch.exp(logp.sum() - old)
    unclipped = ratio * adv_t
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t
    surr = torch.min(unclipped, clipped)
    with torch.no_grad():
        ref_logp = ref_policy.response_logprobs(step.image, step.response_ids).sum()
    log_r = ref_logp - logp.sum()
    kl = torch.exp(log_r) - log_r - 1.0
    loss = -surr + kl_coef * kl
    return loss, float(kl.detach()), float((unclipped > clipped).float().mean().detach())


def grpo_loss(
        policy,
        ref_policy,
        trajs: list[Trajectory],
        advantages: np.ndarray,
        *,
        clip_eps: float = 0.2,
        kl_coef: float = 0.05
):
    total = 0.0
    n_tokens = 0
    kl_accum = 0.0
    clipfrac = 0.0

    for traj, adv in zip(trajs, advantages):
        adv_t = torch.tensor(float(adv))
        for step in traj.steps:
            logp = policy.response_logprobs(step.image, step.response_ids)
            old = torch.tensor(step.old_logp)
            ratio = torch.exp(logp.sum() - old)
            unclipped = ratio * adv_t
            clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t
            surr = torch.min(unclipped, clipped)

            with torch.no_grad():
                ref_logp = ref_policy.response_logprobs(step.image, step.response_ids).sum()
            log_r = ref_logp - logp.sum()
            kl = torch.exp(log_r) - log_r - 1.0

            total = total + (-surr + kl_coef * kl)
            kl_accum += float(kl.detach())
            clipfrac += float((unclipped > clipped).float().mean().detach()) \
                if logp.numel() else 0.0
            n_tokens += 1

    loss = total / max(n_tokens, 1)
    metrics = {
        "kl": kl_accum / max(n_tokens, 1),
        "clipfrac": clipfrac / max(n_tokens, 1),
        "n_decisions": n_tokens,
    }
    return loss, metrics
