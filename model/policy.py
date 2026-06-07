from __future__ import annotations

import re

import numpy as np
from PIL import Image

from env.make_env import ACTION_NAMES, NAME_TO_ID

_BASE = (
    "Mission: get to the green goal square.\n"
    "You control the red agent. Available actions: left, right, forward.\n"
)

PROMPTS = {
    "action": _BASE + "Output only the next action.\nAction:",
    "text_action": _BASE
    + "First write a one or two sentence plan describing where the goal is "
    + "relative to you and which way to go. Then output the action.\n"
    + "Plan:",
}

def sft_target(format: str, action_id: int, plan: str | None = None) -> str:
    word = ACTION_NAMES[action_id]
    if format == "action":
        return " " + word
    plan = plan or ""
    return f" {plan}\nAction: {word}"


_ACTION_RE = re.compile(r"\b(left|right|forward)\b", re.IGNORECASE)


def parse_action(text: str, fallback: int = 2) -> tuple[int, bool]:
    segment = text
    if "Action:" in text:
        segment = text.rsplit("Action:", 1)[1]
    matches = _ACTION_RE.findall(segment)
    if not matches:
        matches = _ACTION_RE.findall(text)
    if not matches:
        return fallback, False
    return NAME_TO_ID[matches[-1].lower()], True


def obs_to_image(obs) -> Image.Image:
    arr = obs["image"] if isinstance(obs, dict) else obs
    return Image.fromarray(np.asarray(arr, dtype=np.uint8)).convert("RGB")


class Policy:
    def __init__(
            self,
            backend,
            output_format: str = "action",
            max_new_tokens: int | None = None
    ):
        assert output_format in PROMPTS
        self.backend = backend
        self.format = output_format
        self.prompt = PROMPTS[output_format]
        self.max_new_tokens = max_new_tokens or (8 if output_format == "action" else 48)

    def act(self, obs, *, temperature=1.0, do_sample=True):
        img = obs_to_image(obs)
        text, resp_ids = self.backend.generate(
            img, self.prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=temperature, do_sample=do_sample,
        )
        action, valid = parse_action(text)
        return action, {"text": text, "response_ids": resp_ids, "valid": valid, "image": img}

    def response_logprobs(self, img, response_ids):
        return self.backend.response_logprobs(img, self.prompt, response_ids)

    def sft_loss(self, obs_or_img, action_id, plan=None):
        img = obs_or_img if isinstance(obs_or_img, Image.Image) else obs_to_image(obs_or_img)
        answer = sft_target(self.format, action_id, plan)
        return self.backend.sft_loss(img, self.prompt, answer)
