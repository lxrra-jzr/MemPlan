from __future__ import annotations

import gc
import random
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch


SYSTEM_SENTINEL = "SERA_SYSTEM_CONTENT_SENTINEL_7F3B"


def detect_system_prompt_delivery(
    tokenizer, assistant_prefix: str | None = None
) -> str:
    """Return how a tokenizer's chat template preserves system content."""
    messages = [
        {"role": "system", "content": SYSTEM_SENTINEL},
        {"role": "user", "content": "SERA_USER_CONTENT_SENTINEL_91D2"},
    ]
    try:
        if assistant_prefix is not None:
            messages.append({"role": "assistant", "content": assistant_prefix})
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                continue_final_message=True,
            )
        else:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    except (ValueError, TypeError, KeyError):
        return "merged_into_user"
    return "native_system_role" if SYSTEM_SENTINEL in rendered else "merged_into_user"


def render_chat(
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    assistant_prefix: str | None,
    system_prompt_delivery: str,
) -> str:
    if system_prompt_delivery == "native_system_role":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    elif system_prompt_delivery == "merged_into_user":
        messages = [
            {
                "role": "user",
                "content": f"{system_prompt.rstrip()}\n\n{user_prompt.lstrip()}",
            }
        ]
    else:
        raise ValueError(f"Unknown system prompt delivery mode: {system_prompt_delivery}")
    if assistant_prefix is not None:
        messages.append({"role": "assistant", "content": assistant_prefix})
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
        )
    else:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    if system_prompt.rstrip() not in rendered:
        raise ValueError("Chat template failed to preserve the supplied system content")
    if user_prompt.lstrip() not in rendered:
        raise ValueError("Chat template failed to preserve the supplied user content")
    return rendered


@dataclass
class GenerationRecord:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class LocalGenerator:
    def __init__(
        self,
        model_name: str,
        *,
        revision: str,
        seed: int,
        dtype: str = "bfloat16",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_seed(seed)
        self.model_name = model_name
        self.revision = revision
        self.seed = seed
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.system_prompt_delivery_with_assistant_prefix = (
            detect_system_prompt_delivery(
                self.tokenizer, "SERA_ASSISTANT_PREFIX_SENTINEL_E821"
            )
        )
        self.system_prompt_delivery_without_assistant_prefix = (
            detect_system_prompt_delivery(self.tokenizer, None)
        )
        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype]
        model_kwargs = {
            "revision": revision,
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": True,
        }
        if torch.cuda.is_available():
            model_kwargs["device_map"] = {"": 0}
            model_kwargs["attn_implementation"] = "sdpa"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        if not torch.cuda.is_available():
            self.model.to("cpu")
        self.model.eval()
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.device = next(self.model.parameters()).device

    def release_model(self) -> None:
        """Release model weights before loading a different local generator."""
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def render(
        self, system_prompt: str, user_prompt: str, assistant_prefix: str | None = None
    ) -> str:
        delivery = self.system_prompt_delivery_for(assistant_prefix)
        return render_chat(
            self.tokenizer,
            system_prompt,
            user_prompt,
            assistant_prefix,
            delivery,
        )

    def system_prompt_delivery_for(self, assistant_prefix: str | None) -> str:
        if assistant_prefix is None:
            return self.system_prompt_delivery_without_assistant_prefix
        return self.system_prompt_delivery_with_assistant_prefix

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompts: Sequence[str],
        batch_size: int,
        max_input_tokens: int,
        max_new_tokens: int,
        assistant_prefix: str | None = None,
        on_batch: Callable[
            [Sequence[str], Sequence[GenerationRecord]], None
        ]
        | None = None,
    ) -> list[GenerationRecord]:
        outputs: list[GenerationRecord] = []
        total_batches = (len(user_prompts) + batch_size - 1) // batch_size
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        def generate_batch(
            batch_prompts: Sequence[str],
            *,
            single_retry_available: bool = True,
        ) -> list[GenerationRecord]:
            rendered = [
                self.render(system_prompt, prompt, assistant_prefix=assistant_prefix)
                for prompt in batch_prompts
            ]
            encoded = self.tokenizer(
                rendered,
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
                return_tensors="pt",
            )
            input_lengths = encoded["attention_mask"].sum(dim=1).tolist()
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            # Keep the CUDA OOM exception in a short-lived helper frame. Calling
            # the recursive fallback directly inside ``except`` retains the
            # failed generate traceback (and its CUDA tensors) until recursion
            # unwinds, so even a one-item retry can inherit a nearly full GPU.
            def try_model_generate() -> torch.Tensor | None:
                with torch.inference_mode():
                    eos_token_id = self.model.generation_config.eos_token_id
                    if eos_token_id is None:
                        eos_token_id = self.tokenizer.eos_token_id
                    try:
                        return self.model.generate(
                            **encoded,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=self.tokenizer.pad_token_id,
                            # Some instruct models (notably Phi-4-mini) terminate
                            # an assistant turn with a model-specific <|end|>
                            # token in addition to the tokenizer EOS. Preserve the
                            # checkpoint's complete EOS list.
                            eos_token_id=eos_token_id,
                        )
                    except torch.cuda.OutOfMemoryError:
                        return None

            generated = try_model_generate()
            if generated is None:
                del encoded
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if len(batch_prompts) <= 1:
                    if not single_retry_available:
                        raise RuntimeError(
                            "CUDA OOM persisted for a single prompt after a clean retry"
                        )
                    print("adaptive single-prompt retry after CUDA cleanup", flush=True)
                    return generate_batch(
                        batch_prompts, single_retry_available=False
                    )
                midpoint = len(batch_prompts) // 2
                print(
                    f"adaptive microbatch {len(batch_prompts)} -> "
                    f"{midpoint}+{len(batch_prompts) - midpoint}",
                    flush=True,
                )
                return generate_batch(batch_prompts[:midpoint]) + generate_batch(
                    batch_prompts[midpoint:]
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            batch_ms = (time.perf_counter() - started) * 1000.0
            prompt_width = encoded["input_ids"].shape[1]
            new_tokens = generated[:, prompt_width:]
            decoded = self.tokenizer.batch_decode(
                new_tokens, skip_special_tokens=True
            )
            batch_records: list[GenerationRecord] = []
            for text, input_length, token_ids in zip(
                decoded, input_lengths, new_tokens
            ):
                output_length = int(
                    (token_ids != self.tokenizer.pad_token_id).sum().item()
                )
                batch_records.append(
                    GenerationRecord(
                        text=text.strip(),
                        input_tokens=int(input_length),
                        output_tokens=output_length,
                        latency_ms=batch_ms / len(batch_prompts),
                    )
                )
            if on_batch is not None:
                on_batch(batch_prompts, batch_records)
            return batch_records

        for start in range(0, len(user_prompts), batch_size):
            batch_number = start // batch_size + 1
            batch_prompts = user_prompts[start : start + batch_size]
            outputs.extend(generate_batch(batch_prompts))
            if batch_number % 20 == 0 or batch_number == total_batches:
                print(
                    f"generation batches {batch_number}/{total_batches} "
                    f"({min(start + len(batch_prompts), len(user_prompts))}/{len(user_prompts)} prompts)",
                    flush=True,
                )
        return outputs

    @property
    def peak_vram_mb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
