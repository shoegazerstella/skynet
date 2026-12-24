"""Runs the decision model (Qwen3.5 vision) on Apple Silicon, through mlx-vlm. Prediction only: training is on Colab."""
from __future__ import annotations

import mlx.core as mx
from PIL import Image

from data_prep import check_single_tokens, prompt_for

MODEL = "unsloth/Qwen3.5-2B"
RESPONSE_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
GB = 1024 ** 3


class DecisionModel:
    def __init__(self, name=MODEL):
        from mlx_vlm import load
        self.model, self.processor = load(str(name))
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.token_ids = check_single_tokens(tokenizer)
        self.image_token = self.model.config.image_token_index
        self.model.eval()

    # ---- inputs
    def encode(self, record):
        from mlx_vlm.utils import prepare_inputs
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_for(record)}]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert text.endswith(RESPONSE_PREFIX), repr(text[-60:])
        image = Image.open(record["path"]).convert("RGB")
        batch = prepare_inputs(processor=self.processor, images=[image], prompts=[text],
                               image_token_index=self.image_token)
        ids = batch["input_ids"].reshape(1, -1)
        grid = batch["image_grid_thw"]
        # One vision token per 32x32 px: proves that the image was not shrunk or truncated.
        expected = round(image.height / 32) * round(image.width / 32)
        n_image = int((ids == self.image_token).sum())
        merged = int(mx.prod(grid[0])) // 4
        assert n_image == merged, f"{n_image} image tokens in the text, {merged} from the image"
        if min(image.size) >= 256:
            assert merged >= 0.95 * expected, f"image was shrunk: {merged} tokens, expected {expected}"
        return {"ids": ids, "pixels": batch["pixel_values"], "grid": grid}

    # ---- forward
    def hidden(self, batch):
        out = self.model.get_input_embeddings(batch["ids"], batch["pixels"], image_grid_thw=batch["grid"])
        return self.model.language_model.model(batch["ids"], inputs_embeds=out.inputs_embeds,
                                               position_ids=out.position_ids)

    def project(self, hidden):
        lm = self.model.language_model
        return lm.model.embed_tokens.as_linear(hidden) if lm.args.tie_word_embeddings else lm.lm_head(hidden)

    def answer_logits(self, record):
        """Full-vocabulary logits for the first answer token."""
        logits = self.project(self.hidden(self.encode(record))[:, -1:]).astype(mx.float32)[0, 0]
        mx.eval(logits)
        return logits


def predict(dm, records, progress=None):
    import numpy as np
    from metrics import predict_from_logits
    out = []
    for i, r in enumerate(records):
        out.append(predict_from_logits(np.array(dm.answer_logits(r)), r, dm.token_ids))
        mx.clear_cache()
        if progress and (i + 1) % progress == 0:
            print(f"  {i + 1}/{len(records)}", flush=True)
    return out


# ---------------------------------------------------------------- laptop safety

def swap_used_gb():
    import re
    import subprocess
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) / 1024 if m else 0.0


def power_state():
    """(on_ac, battery_percent)."""
    import re
    import subprocess
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%", out)
    return "AC Power" in out, int(m.group(1)) if m else 100


class SafetyStop(RuntimeError):
    pass


class Guard:
    """Stops the run before the Mac starts swapping heavily or the battery runs down."""

    def __init__(self, max_gb=16.0, max_swap_growth_gb=2.0, min_battery=25):
        self.max_gb, self.max_growth, self.min_battery = max_gb, max_swap_growth_gb, min_battery
        self.swap0 = swap_used_gb()
        mx.set_memory_limit(int(max_gb * GB))
        mx.set_cache_limit(int(1.5 * GB))

    def check(self):
        peak, growth = mx.get_peak_memory() / GB, swap_used_gb() - self.swap0
        if peak > self.max_gb:
            raise SafetyStop(f"memory peak {peak:.1f} GB is over the {self.max_gb} GB limit")
        if growth > self.max_growth:
            raise SafetyStop(f"swap grew by {growth:.1f} GB")
        ac, battery = power_state()
        if not ac and battery < self.min_battery:
            raise SafetyStop(f"on battery at {battery}%: plug in and try again")
