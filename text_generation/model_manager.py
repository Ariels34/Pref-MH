"""
Centralized model loading and inference — with batched generation
and batched log-prob computation.
"""
import re
import random
from typing import Dict, Optional, List
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ModelConfig


class LoadedModel:
    """A single loaded model + tokenizer pair with batched inference."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.name = config.name

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(config.dtype, torch.float16)

        print(f"  Loading tokenizer: {config.name}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        print(f"  Loading model: {config.name} (dtype={config.dtype})")
        self.model = AutoModelForCausalLM.from_pretrained(
            config.name,
            torch_dtype=torch_dtype,
            device_map=config.device_map,
        )
        self.model.eval()
        print(f"  Model ready: {config.name}")

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _has_chat_template(self) -> bool:
        template = getattr(self.tokenizer, "chat_template", None)
        return template is not None and str(template).strip() != ""

    def _format_messages(
        self,
        messages: List[dict],
        add_generation_prompt: bool = True,
    ) -> str:
        """
        Use tokenizer chat template when available.
        Otherwise, fall back to a plain text prompt that works for base models.
        """
        if self._has_chat_template():
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )

        # Fallback for non-chat/base models
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                parts.append(f"System: {content}")
            elif role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            else:
                parts.append(str(content))

        if add_generation_prompt:
            if not messages or messages[-1].get("role") != "assistant":
                parts.append("Assistant:")

        return "\n\n".join(parts)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    # ------------------------------------------------------------------
    # Single-sequence generation (kept for compatibility)
    # ------------------------------------------------------------------
    def generate(
        self,
        messages: List[dict],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.9,
        do_sample: bool = True,
    ) -> str:
        max_new_tokens = max_new_tokens or self.config.max_new_tokens

        input_text = self._format_messages(
            messages, add_generation_prompt=True
        )
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                top_p=0.95 if do_sample else 1.0,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        new_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()



    # ------------------------------------------------------------------
    # Batched generation (OOM-safe)
    # ------------------------------------------------------------------
    def generate_batch(
        self,
        messages_list: List[List[dict]],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.9,
        do_sample: bool = True,
    ) -> List[str]:
        """
        Generate completions for a batch of message lists simultaneously.

        OOM-safe: if CUDA OOM happens, automatically reduces the sub-batch size.
        Preserves output order.
        """
        if not messages_list:
            return []

        max_new_tokens = max_new_tokens or self.config.max_new_tokens

        def _is_oom(e: Exception) -> bool:
            msg = str(e).lower()
            return (
                "cuda out of memory" in msg
                or "out of memory" in msg
                or e.__class__.__name__ in ("OutOfMemoryError",)
            )

        def _empty_cuda_cache():
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    # optional but sometimes helps on clusters:
                    torch.cuda.ipc_collect()
            except Exception:
                pass

        def _generate_once(batch_msgs: List[List[dict]]) -> List[str]:

            input_texts = [
                self._format_messages(msgs, add_generation_prompt=True)
                for msgs in batch_msgs
            ]

            # Tokenize with left-padding for batched generation
            inputs = self.tokenizer(
                input_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else 1.0,
                    top_p=0.95 if do_sample else 1.0,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            # Decode each sequence, stripping the (padded) prompt
            results = []
            input_len = inputs["input_ids"].shape[1]  # padded length
            for i in range(len(batch_msgs)):
                new_ids = output_ids[i, input_len:]
                text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                results.append(text)
            return results

        # Optional hard cap via env var (handy on HPC)
        # Example: export PREF_MCMC_BATCH_CAP=8
        env_cap = os.environ.get("PREF_MCMC_BATCH_CAP", "").strip()
        cap = None
        if env_cap:
            try:
                cap = max(1, int(env_cap))
            except ValueError:
                cap = None

        n = len(messages_list)
        outputs: List[str] = []
        start = 0
        bs = min(n, cap) if cap is not None else n  # try big first

        while start < n:
            end = min(start + bs, n)
            try:
                outputs.extend(_generate_once(messages_list[start:end]))
                start = end

                # after success you can cautiously try to grow again
                if cap is None and bs < n:
                    bs = min(n, bs * 2)

            except RuntimeError as e:
                if not _is_oom(e):
                    raise

                _empty_cuda_cache()

                if bs == 1:
                    # Can't shrink further
                    raise

                new_bs = max(1, bs // 2)
                print(
                    f"[OOM] generate_batch: reducing sub-batch {bs} -> {new_bs} "
                    f"(items {start}:{end})"
                )
                bs = new_bs

        return outputs


    # ------------------------------------------------------------------
    # Batched text generation from raw strings (for prefix proposals) (OOM-safe)
    # ------------------------------------------------------------------
    def generate_continuations_batch(
        self,
        prefixes: List[str],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.9,
    ) -> List[str]:
        """
        Given a list of text prefixes, generate continuations for all
        of them in a single batched forward pass.

        OOM-safe: if CUDA OOM happens, automatically reduces the sub-batch size.
        Returns FULL text (prefix + continuation) for each.
        """
        if not prefixes:
            return []

        max_new_tokens = max_new_tokens or self.config.max_new_tokens

        def _is_oom(e: Exception) -> bool:
            msg = str(e).lower()
            return (
                "cuda out of memory" in msg
                or "out of memory" in msg
                or e.__class__.__name__ in ("OutOfMemoryError",)
            )

        def _empty_cuda_cache():
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

        def _generate_once(batch_prefixes: List[str]) -> List[str]:
            inputs = self.tokenizer(
                batch_prefixes,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            return [
                self.tokenizer.decode(output_ids[i], skip_special_tokens=True).strip()
                for i in range(len(batch_prefixes))
            ]

        env_cap = os.environ.get("PREF_MCMC_BATCH_CAP", "").strip()
        cap = None
        if env_cap:
            try:
                cap = max(1, int(env_cap))
            except ValueError:
                cap = None

        n = len(prefixes)
        outputs: List[str] = []
        start = 0
        bs = min(n, cap) if cap is not None else n

        while start < n:
            end = min(start + bs, n)
            try:
                outputs.extend(_generate_once(prefixes[start:end]))
                start = end
                if cap is None and bs < n:
                    bs = min(n, bs * 2)
            except RuntimeError as e:
                if not _is_oom(e):
                    raise
                _empty_cuda_cache()
                if bs == 1:
                    raise
                new_bs = max(1, bs // 2)
                print(
                    f"[OOM] generate_continuations_batch: reducing sub-batch {bs} -> {new_bs} "
                    f"(items {start}:{end})"
                )
                bs = new_bs

        return outputs


class ModelManager:
    """
    Loads models on demand and deduplicates: if the same model name is
    used for multiple roles, it is loaded only once.
    """

    def __init__(self):
        self._models: Dict[str, LoadedModel] = {}

    def get(self, config: ModelConfig) -> LoadedModel:
        if config.name not in self._models:
            print(f"\n[ModelManager] Loading new model: {config.name}")
            self._models[config.name] = LoadedModel(config)
        else:
            print(f"[ModelManager] Reusing already-loaded: {config.name}")
        return self._models[config.name]

    def unload(self, name: str):
        if name in self._models:
            del self._models[name]
            torch.cuda.empty_cache()
            print(f"[ModelManager] Unloaded: {name}")

    def unload_all(self):
        for name in list(self._models.keys()):
            self.unload(name)


# -----------------------------------------------------------------------
# Output parsing helpers
# -----------------------------------------------------------------------
def parse_ab(text: str) -> int:
    text_clean = text.strip().upper()
    first_line = text_clean.split("\n")[0].strip()
    first_word = first_line.split()[0] if first_line.split() else ""

    if first_word in ("B", "B.", "B:", "B,", "(B)", "[B]"):
        return 1
    if first_word in ("A", "A.", "A:", "A,", "(A)", "[A]"):
        return 0

    has_b = bool(re.search(r"\bB\b", text_clean))
    has_a = bool(re.search(r"\bA\b", text_clean))

    if has_b and not has_a:
        return 1
    if has_a and not has_b:
        return 0

    return random.randint(0, 1)


def parse_score(text: str, max_score: int) -> int:
    first_line = text.strip().split("\n")[0]
    match = re.search(r"(\d+)", first_line)
    if match:
        score = int(match.group(1))
        return max(1, min(score, max_score)) /10.0

    match = re.search(r"(\d+)", text)
    if match:
        score = int(match.group(1))
        return max(1, min(score, max_score))/10.0

    return ((max_score + 1) // 2 ) / 10.0