from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class BackendConfig:
    model_id: str = "lusxvr/nanoVLM-230M-8k"
    device: str = "cuda"
    dtype: torch.dtype = torch.float32
    single_tile: bool = True


class NanoVLMBackend:
    def __init__(self, cfg: BackendConfig):
        from models.vision_language_model import VisionLanguageModel
        from data.processors import (get_image_processor, get_image_string, get_tokenizer)

        self.cfg = cfg
        self.device = cfg.device
        self._get_image_string = get_image_string

        self.model = VisionLanguageModel.from_pretrained(cfg.model_id).to(cfg.device)
        self.model.to(cfg.dtype)
        mcfg = self.model.cfg

        self.tokenizer = get_tokenizer(
            mcfg.lm_tokenizer, mcfg.vlm_extra_tokens, mcfg.lm_chat_template)
        resize = False if cfg.single_tile else getattr(mcfg, "resize_to_max_side_len", False)
        self.image_processor = get_image_processor(
            mcfg.max_img_size, mcfg.vit_img_size, resize)
        self.mp_image_token_length = mcfg.mp_image_token_length
        self.eos_id = self.tokenizer.eos_token_id

    def _prep_image(self, pil_image):
        img = pil_image.convert("RGB")
        processed_image, ratio = self.image_processor(img)
        if (not hasattr(self.tokenizer, "global_image_token")
                and ratio[0] * ratio[1] == len(processed_image) - 1):
            processed_image = processed_image[1:]
        image_string = self._get_image_string(
            self.tokenizer, [ratio], self.mp_image_token_length)
        return processed_image.to(self.device, dtype=self.cfg.dtype), image_string

    def _prompt_ids(self, image_string: str, text: str) -> list[int]:
        messages = [{"role": "user", "content": image_string + text}]
        prompt_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        return list(ids)

    def _answer_ids(self, answer: str) -> list[int]:
        ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        return list(ids) + [self.eos_id]

    def _vocab_logits(self, input_ids, images, attn):
        hidden, _ = self.model(input_ids, images, attention_mask=attn, targets=None)
        return self.model.decoder.head(hidden)

    @torch.no_grad()
    def generate(self, pil_image, prompt: str, *, max_new_tokens=8,
                 temperature=1.0, do_sample=True):
        img_t, image_string = self._prep_image(pil_image)
        prompt_ids = self._prompt_ids(image_string, prompt)
        tokens = torch.tensor([prompt_ids], device=self.device)
        gen = self.model.generate(
            tokens, img_t,
            max_new_tokens=max_new_tokens,
            greedy=not do_sample,
            temperature=max(temperature, 1e-6),
        )
        response_ids = gen[0].tolist()
        text = self.tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
        return text, response_ids

    def response_logprobs(self, pil_image, prompt: str, response_ids: list[int]):
        img_t, image_string = self._prep_image(pil_image)
        prompt_ids = self._prompt_ids(image_string, prompt)
        full = prompt_ids + list(response_ids)
        input_ids = torch.tensor([full], device=self.device)
        attn = torch.ones_like(input_ids)
        logits = self._vocab_logits(input_ids, img_t, attn)
        logp = F.log_softmax(logits[0].float(), dim=-1)
        start = len(prompt_ids)
        return torch.stack(
            [logp[start + k - 1, tok] for k, tok in enumerate(response_ids)]
        )

    def sft_loss(self, pil_image, prompt: str, answer: str):
        return -self.response_logprobs(pil_image, prompt, self._answer_ids(answer)).mean()

    def answer_ids(self, answer: str) -> list[int]:
        return self._answer_ids(answer)

    def parameters(self):
        return self.model.parameters()

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def save(self, path: str):
        self.model.save_pretrained(path)
