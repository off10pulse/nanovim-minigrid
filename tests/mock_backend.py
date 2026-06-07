from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env.make_env import ACTION_NAMES

_VOCAB = {" " + w: i for i, w in enumerate(ACTION_NAMES)}
_ID_TO_WORD = {i: w for w, i in _VOCAB.items()}


class MockBackend:
    def __init__(self, device="cpu"):
        self.device = device
        self.logits = nn.Parameter(torch.zeros(len(ACTION_NAMES)))
        self._train = True

    def _tok(self, text: str):
        text = text.strip()
        for w, i in _VOCAB.items():
            if w.strip() == text or text.endswith(w.strip()):
                return [i]
        return [0]

    def generate(
            self,
            pil_image,
            prompt,
            *,
            max_new_tokens=8,
            temperature=1.0,
            do_sample=True
    ):
        probs = F.softmax(self.logits.detach() / max(temperature, 1e-6), dim=-1)
        if do_sample:
            idx = int(torch.multinomial(probs, 1))
        else:
            idx = int(torch.argmax(probs))
        word = ACTION_NAMES[idx]
        return " " + word, [idx]

    def response_logprobs(self, pil_image, prompt, response_ids):
        logp = F.log_softmax(self.logits, dim=-1)
        return torch.stack([logp[i] for i in response_ids])

    def lm_head_loss(self, pil_image, prompt, target_ids):
        return -self.response_logprobs(pil_image, prompt, target_ids).mean()

    def sft_loss(self, pil_image, prompt, answer):
        return -self.response_logprobs(pil_image, prompt, self._tok(answer)).mean()

    def answer_ids(self, answer):
        return self._tok(answer)

    def parameters(self):
        return [self.logits]

    def train(self):
        self._train = True

    def eval(self):
        self._train = False

    def save(self, path):
        import os
        os.makedirs(path, exist_ok=True)
        torch.save(self.logits.detach(), os.path.join(path, "mock.pt"))
