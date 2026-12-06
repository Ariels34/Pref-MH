
import argparse
import json
import logging
import math
import os
import random
import re
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

try:
    from vllm import LLM, SamplingParams
except ModuleNotFoundError:  # Let import succeed; fail only if generator is constructed.
    LLM = None
    SamplingParams = None

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
logging.basicConfig(level=logging.ERROR)

torch.set_float32_matmul_precision("medium")


# --------------------------------------------------------------------------------------
# Constants / prompts
# --------------------------------------------------------------------------------------

ABR_LANGUAGE_MAP = {
    "pt": "Portuguese",
    "de": "German",
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "ru": "Russian",
    "zh": "Chinese",
    "cs": "Czech",
    "is": "Icelandic",
}

LLM_CONFIGS = {
    "alma": {
        "path": "haoranxu/ALMA-7B",
        "prompt_template": (
            "Translate this from {source_language} to {target_language}:\n"
            "{source_language}: {source_sentence}\n"
            "{target_language}:"
        ),
        "default_stop_tokens": ["</s>"],
    },
    "tower": {
        "path": "Unbabel/TowerInstruct-7B-v0.2",
        "prompt_template": (
            "<|im_start|>user\n"
            "Translate the following {source_language} source text to {target_language}:\n"
            "{source_language}: {source_sentence}\n"
            "{target_language}: <|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        "default_stop_tokens": ["<|im_end|>"],
    },
}


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def flatten_list(xs: List[List[Any]]) -> List[Any]:
    return [z for row in xs for z in row]


def unflatten_list(xs: List[Any], sizes: List[int]) -> List[List[Any]]:
    out = []
    pos = 0
    for n in sizes:
        out.append(xs[pos : pos + n])
        pos += n
    if pos != len(xs):
        raise ValueError(f"unflatten_list consumed {pos} items, but got {len(xs)}")
    return out


def as_jsonable_float_list(xs: Sequence[Any]) -> List[Optional[float]]:
    out = []
    for x in xs:
        if x is None:
            out.append(None)
        else:
            try:
                xf = float(x)
                if math.isnan(xf) or math.isinf(xf):
                    out.append(None)
                else:
                    out.append(xf)
            except Exception:
                out.append(None)
    return out


def clean_translation_for_judge(text: Optional[str]) -> str:
    """
    Remove obvious generation artifacts before showing candidates to the judge.
    Keep this conservative: if cleaning is too aggressive, the judge is no longer
    evaluating the actual chain state.
    """
    if text is None:
        return ""

    s = str(text)
    markers = [
        "<|im_end|>",
        "<|im_start|>",
        "</s>",
        "<s>",
    ]
    for m in markers:
        s = s.replace(m, "")

    # Remove common prompt leakage at the beginning of generated text.
    for prefix in [
        "German:",
        "English:",
        "French:",
        "Spanish:",
        "Portuguese:",
        "Czech:",
        "Icelandic:",
        "Translation:",
        "Target:",
    ]:
        if s.strip().startswith(prefix):
            s = s.strip()[len(prefix) :]

    return s.strip()


def load_wmt_data(
    language_pair: str = "en-de",
    year: str = "23",
    dataset_limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    src_lang, tgt_lang = language_pair.split("-")
    data = load_dataset(f"haoranxu/WMT{year}-Test", language_pair, split="test")

    if dataset_limit is not None and dataset_limit > 0:
        data = data.select(range(min(dataset_limit, len(data))))

    input_data = []
    for i, sample in enumerate(data):
        input_data.append(
            {
                "dataset_index": i,
                "reference_sentence": sample[language_pair][tgt_lang],
                "source_sentence": sample[language_pair][src_lang],
                "source_language": ABR_LANGUAGE_MAP.get(src_lang, src_lang),
                "target_language": ABR_LANGUAGE_MAP.get(tgt_lang, tgt_lang),
            }
        )
    return input_data


def shard_input_data(
    input_data: List[Dict[str, Any]],
    *,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    num_batches: int = 1,
    batch_idx: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n = len(input_data)

    explicit_range = start_idx is not None or end_idx is not None
    if explicit_range:
        s = 0 if start_idx is None else int(start_idx)
        e = n if end_idx is None else int(end_idx)
        s = max(0, min(s, n))
        e = max(s, min(e, n))
        shard = input_data[s:e]
        info = {
            "sharding_mode": "explicit_start_end",
            "global_dataset_size_after_limit": n,
            "start_idx": s,
            "end_idx": e,
            "num_batches": None,
            "batch_idx": None,
            "batch_size": len(shard),
        }
        return shard, info

    if num_batches < 1:
        raise ValueError("num_batches must be >= 1")
    if batch_idx < 0 or batch_idx >= num_batches:
        raise ValueError(f"batch_idx must satisfy 0 <= batch_idx < num_batches; got {batch_idx}/{num_batches}")

    # Nearly equal contiguous chunks, same behavior as numpy.array_split.
    indices = np.array_split(np.arange(n), num_batches)
    idxs = indices[batch_idx]
    if len(idxs) == 0:
        s = e = 0
        shard = []
    else:
        s = int(idxs[0])
        e = int(idxs[-1]) + 1
        shard = input_data[s:e]

    info = {
        "sharding_mode": "num_batches_batch_idx",
        "global_dataset_size_after_limit": n,
        "start_idx": s,
        "end_idx": e,
        "num_batches": num_batches,
        "batch_idx": batch_idx,
        "batch_size": len(shard),
    }
    return shard, info


# --------------------------------------------------------------------------------------
# vLLM generator
# --------------------------------------------------------------------------------------

class VLLMTranslationGenerator:
    """
   VLLM wrapper needed for this experiment.
    """

    def __init__(
        self,
        *,
        model_path: str,
        prompt_template: Optional[str],
        prompt_style: str = "preset",
        max_new_tokens: int = 800,
        max_prompt_length: int = 1200,
        stop_tokens: Optional[List[str]] = None,
        temperature: float = 0.8,
        skip_special_tokens: bool = True,
        include_stop_str_in_output: bool = True,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
        dtype: str = "bfloat16",
        download_dir: Optional[str] = None,
        enforce_eager: bool = True,
        trust_remote_code: bool = True,
        seed: int = 0,
    ):
        if LLM is None or SamplingParams is None:
            raise ModuleNotFoundError(
                "vllm is not installed in this environment. Install vllm or run in your environment."
            )

        self.model_path = model_path
        self.prompt_template = prompt_template
        self.prompt_style = prompt_style
        self.max_new_tokens = max_new_tokens
        self.max_prompt_length = max_prompt_length
        self.stop_tokens = stop_tokens or []
        self.temperature = temperature
        self.skip_special_tokens = skip_special_tokens
        self.include_stop_str_in_output = include_stop_str_in_output
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.dtype = dtype

        llm_kwargs = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "dtype": dtype,
            "enforce_eager": enforce_eager,
            "trust_remote_code": trust_remote_code,
            "seed": seed,
        }
        if download_dir is not None:
            llm_kwargs["download_dir"] = download_dir

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
        )

        print(
            f"Loading vLLM generator: {model_path} | "
            f"TP={tensor_parallel_size} | temp={temperature} | max_new_tokens={max_new_tokens}"
        )
        self.model = LLM(**llm_kwargs)

    def _translation_instruction(self, **data: Any) -> str:
        return (
            f"Translate the following {data['source_language']} source text to {data['target_language']}. "
            f"Return only the translation.\n\n"
            f"{data['source_language']}: {data['source_sentence']}\n"
            f"{data['target_language']}:"
        )

    def get_prompt(self, **data: Any) -> str:
        """
        Build the translation prompt.

        prompt_style:
          - preset/custom: use prompt_template.format(**data)
          - plain: use a generic non-chat translation prompt
          - chat: use tokenizer.apply_chat_template when available
        """
        if self.prompt_style in {"preset", "custom"}:
            if self.prompt_template is None:
                raise ValueError(f"prompt_style={self.prompt_style} requires prompt_template")
            return self.prompt_template.format(**data)

        instruction = self._translation_instruction(**data)

        if self.prompt_style == "chat":
            messages = [{"role": "user", "content": instruction}]
            if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template is not None:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            return f"User: {instruction}\n\nAssistant:"

        if self.prompt_style == "plain":
            return instruction

        raise ValueError(f"Unknown prompt_style: {self.prompt_style}")

    def ancestral(
        self,
        input_data: List[Dict[str, Any]],
        *,
        top_p: float = 1.0,
        min_p: float = 0.0,
        best_of: Optional[int] = None,
        n: int = 1,
    ) -> List[List[str]]:
        prompt_txt = flatten_list([[self.get_prompt(**data)] * n for data in input_data])

        sampling_params = SamplingParams(
            temperature=self.temperature,
            n=1,
            top_p=top_p,
            min_p=min_p,
            best_of=best_of,
            max_tokens=self.max_new_tokens,
            stop=self.stop_tokens,
            include_stop_str_in_output=self.include_stop_str_in_output,
            skip_special_tokens=self.skip_special_tokens,
            spaces_between_special_tokens=False,
        )

        outputs = self.model.generate(prompt_txt, sampling_params, use_tqdm=False)

        completions = []
        for out in outputs:
            # n=1 in SamplingParams; keep loop for safety if vLLM returns more.
            completions.append(out.outputs[0].text)

        return unflatten_list(completions, [n] * len(input_data))


def generate_full_translations(
    model: VLLMTranslationGenerator,
    input_data: List[Dict[str, Any]],
    *,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> List[str]:
    return [x[0] for x in model.ancestral(input_data, n=1, top_p=top_p, min_p=min_p)]


# --------------------------------------------------------------------------------------
# Judge: pairwise votes and pointwise scores from the same local HF LLM.
# --------------------------------------------------------------------------------------

@dataclass
class JudgeStats:
    pairwise_votes_requested: int = 0
    pairwise_parse_failures: int = 0
    pairwise_retry_attempts: int = 0
    pairwise_fallback_random: int = 0
    pointwise_scores_requested: int = 0
    pointwise_parse_failures: int = 0
    pointwise_retry_attempts: int = 0
    pointwise_fallback_used: int = 0

    def to_dict(self) -> Dict[str, int]:
        return self.__dict__.copy()


class TransformersMTJudge:
    def __init__(
        self,
        *,
        model_path: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "cuda:1",
        dtype: str = "bfloat16",
        batch_size: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 8,
        do_sample: bool = True,
        trust_remote_code: bool = True,
        seed: int = 0,
    ):
        self.model_path = model_path
        self.device = device
        self.batch_size = int(batch_size)
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.trust_remote_code = trust_remote_code
        self.seed = seed
        self.stats = JudgeStats()

        if dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "float32":
            torch_dtype = torch.float32
        elif dtype == "auto":
            torch_dtype = "auto"
        else:
            raise ValueError(f"Unsupported judge dtype: {dtype}")

        print(f"Loading HF judge: {model_path} on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            padding_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.pad_token = self.tokenizer.unk_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            device_map={"": device},
        )
        self.model.eval()

    def _format_prompt(self, user_prompt: str, *, system_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template is not None:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"

    def _build_pairwise_user_prompt(
        self,
        *,
        source_sentence: str,
        source_language: str,
        target_language: str,
        option_a: str,
        option_b: str,
    ) -> str:
        return f"""You are a professional machine translation evaluator.

Source language: {source_language}
Target language: {target_language}

Source sentence:
{source_sentence}

Translation A:
{option_a}

Translation B:
{option_b}

Choose the better translation.

Evaluation criteria, in order:
1. Faithfulness and adequacy: preserves the meaning of the source.
2. Fluency: natural, grammatical {target_language}.
3. No hallucinated or unrelated content.
4. Appropriate style and terminology.

Answer with exactly one letter: A or B.
Do not explain.
"""



    def _build_pointwise_user_prompt(
        self,
        *,
        source_sentence: str,
        source_language: str,
        target_language: str,
        translation: str,
    ) -> str:
        return f"""You are a professional machine translation evaluator.

Source language: {source_language}
Target language: {target_language}

Source sentence:
{source_sentence}

Candidate translation:
{translation}

Give this translation a score from 0 to 10.

Evaluation criteria, in order:
1. Faithfulness and adequacy: preserves the meaning of the source.
2. Fluency: natural, grammatical {target_language}.
3. No hallucinated or unrelated content.
4. Appropriate style and terminology.

Scoring guide:
- 10: excellent translation; faithful, complete, fluent, and natural.
- 8-9: good translation with only minor issues.
- 6-7: understandable translation with noticeable but not fatal issues.
- 4-5: partially correct but has major adequacy or fluency problems.
- 1-3: mostly incorrect, incomplete, or unnatural.
- 0: unrelated, empty, or not a meaningful translation.

Answer with exactly one number from 0 to 10.
Do not explain.
"""

    def _generate_batch(
        self,
        prompts: List[str],
        *,
        max_new_tokens: Optional[int] = None,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> List[str]:
        if not prompts:
            return []

        all_outputs = []
        actual_do_sample = self.do_sample if do_sample is None else do_sample
        actual_temperature = self.temperature if temperature is None else temperature
        actual_top_p = self.top_p if top_p is None else top_p
        actual_max_new_tokens = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)

        for start in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            ).to(self.device)

            gen_kwargs = {
                "max_new_tokens": actual_max_new_tokens,
                "do_sample": actual_do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if actual_do_sample:
                gen_kwargs["temperature"] = actual_temperature
                gen_kwargs["top_p"] = actual_top_p

            with torch.no_grad():
                output_ids = self.model.generate(**encoded, **gen_kwargs)

            new_tokens = output_ids[:, encoded["input_ids"].shape[1] :]
            decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            all_outputs.extend(decoded)

            del encoded, output_ids, new_tokens
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return all_outputs

    @staticmethod
    def _parse_ab(text: Optional[str]) -> Optional[str]:
        if text is None:
            return None
        raw = str(text).strip().upper()
        match = re.search(r"\b([AB])\b", raw)
        if match:
            return match.group(1)
        if raw.startswith("A"):
            return "A"
        if raw.startswith("B"):
            return "B"
        return None

    @staticmethod
    def _parse_score(text: Optional[str]) -> Optional[float]:
        if text is None:
            return None
        raw = str(text).strip()

        json_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if json_match:
            try:
                obj = json.loads(json_match.group(0))
                if "score" in obj:
                    return float(np.clip(float(obj["score"]), 0.0, 10.0))
            except Exception:
                pass

        labeled = re.search(r"(?:score|rating)\s*[:=]\s*(-?\d+(?:\.\d+)?)", raw, flags=re.I)
        if labeled:
            return float(np.clip(float(labeled.group(1)), 0.0, 10.0))

        match = re.search(r"-?\d+(?:\.\d+)?", raw)
        if match:
            return float(np.clip(float(match.group(0)), 0.0, 10.0))
        return None

    def vote_counts(
        self,
        *,
        input_data: List[Dict[str, Any]],
        current_texts: List[str],
        proposal_texts: List[str],
        n_votes: int,
        max_parse_retries: int = 2,
        random_fallback_on_parse_failure: bool = True,
    ) -> List[int]:
        if n_votes < 1:
            raise ValueError("n_votes must be >= 1")

        prompts = []
        metadata = []
        for chain_idx, (sample, current, proposal) in enumerate(zip(input_data, current_texts, proposal_texts)):
            current_clean = clean_translation_for_judge(current)
            proposal_clean = clean_translation_for_judge(proposal)

            for _ in range(n_votes):
                proposal_is_a = random.random() < 0.5
                option_a = proposal_clean if proposal_is_a else current_clean
                option_b = current_clean if proposal_is_a else proposal_clean

                user_prompt = self._build_pairwise_user_prompt(
                    source_sentence=sample["source_sentence"],
                    source_language=sample["source_language"],
                    target_language=sample["target_language"],
                    option_a=option_a,
                    option_b=option_b,
                )
                prompts.append(
                    self._format_prompt(
                        user_prompt,
                        system_prompt=(
                            "You are a strict machine translation judge. "
                            "You must answer with exactly one letter: A or B."
                        ),
                    )
                )
                metadata.append({"chain_idx": chain_idx, "proposal_is_a": proposal_is_a})

        choices: List[Optional[str]] = [None] * len(prompts)
        pending = list(range(len(prompts)))
        self.stats.pairwise_votes_requested += len(prompts)

        for retry in range(max_parse_retries + 1):
            if not pending:
                break
            if retry > 0:
                self.stats.pairwise_retry_attempts += len(pending)
            raw_outputs = self._generate_batch([prompts[i] for i in pending])
            still_pending = []
            for original_idx, raw in zip(pending, raw_outputs):
                choice = self._parse_ab(raw)
                if choice is None:
                    still_pending.append(original_idx)
                else:
                    choices[original_idx] = choice
            pending = still_pending

        if pending:
            self.stats.pairwise_parse_failures += len(pending)
            for idx in pending:
                if random_fallback_on_parse_failure:
                    choices[idx] = random.choice(["A", "B"])
                    self.stats.pairwise_fallback_random += 1
                else:
                    choices[idx] = None

        vote_counts = [0 for _ in current_texts]
        for choice, meta in zip(choices, metadata):
            if choice is None:
                continue
            proposal_is_a = meta["proposal_is_a"]
            chain_idx = meta["chain_idx"]
            proposal_won = (choice == "A") if proposal_is_a else (choice == "B")
            if proposal_won:
                vote_counts[chain_idx] += 1

        return vote_counts

    def pointwise_scores(
        self,
        *,
        input_data: List[Dict[str, Any]],
        texts: List[str],
        max_parse_retries: int = 2,
        fallback_score: float = 0.0,
        max_new_tokens: Optional[int] = 16,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> List[float]:
        prompts = []
        for sample, text in zip(input_data, texts):
            user_prompt = self._build_pointwise_user_prompt(
                source_sentence=sample["source_sentence"],
                source_language=sample["source_language"],
                target_language=sample["target_language"],
                translation=clean_translation_for_judge(text),
            )
            prompts.append(
                self._format_prompt(
                    user_prompt,
                    system_prompt=(
                        "You are a strict machine translation judge. "
                        "You must answer with exactly one numeric score from 0 to 10."
                    ),
                )
            )

        scores: List[Optional[float]] = [None] * len(prompts)
        pending = list(range(len(prompts)))
        self.stats.pointwise_scores_requested += len(prompts)

        for retry in range(max_parse_retries + 1):
            if not pending:
                break
            if retry > 0:
                self.stats.pointwise_retry_attempts += len(pending)
            raw_outputs = self._generate_batch(
                [prompts[i] for i in pending],
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
            )
            still_pending = []
            for original_idx, raw in zip(pending, raw_outputs):
                score = self._parse_score(raw)
                normalized_score = None if score is None else score/10.0
                if normalized_score is None:
                    still_pending.append(original_idx)
                else:
                    scores[original_idx] = normalized_score
            pending = still_pending

        if pending:
            self.stats.pointwise_parse_failures += len(pending)
            self.stats.pointwise_fallback_used += len(pending)
            fallback = float(np.clip(fallback_score, 0.0, 10.0))
            for idx in pending:
                scores[idx] = fallback

        return [float(s) for s in scores]


class VLLMMTJudge(TransformersMTJudge):
    """
    vLLM-backed judge that can share the exact same vLLM engine as the generator.

    This avoids loading a second HF model. It is useful when you want one model
    to both propose translations and judge current/proposal pairs.
    """

    def __init__(
        self,
        *,
        vllm_model: Any,
        tokenizer: Any,
        model_path: str,
        batch_size: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 8,
        do_sample: bool = True,
        seed: int = 0,
    ):
        self.model_path = model_path
        self.device = "vllm_shared"
        self.batch_size = int(batch_size)
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.trust_remote_code = True
        self.seed = seed
        self.stats = JudgeStats()
        self.model = vllm_model
        self.tokenizer = tokenizer
        print(f"Using shared vLLM judge from generator model: {model_path}")

    def _format_prompt(self, user_prompt: str, *, system_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template is not None:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"

    def _generate_batch(
        self,
        prompts: List[str],
        *,
        max_new_tokens: Optional[int] = None,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> List[str]:
        if not prompts:
            return []
        if SamplingParams is None:
            raise ModuleNotFoundError("vllm is required for VLLMMTJudge")

        all_outputs: List[str] = []
        actual_do_sample = self.do_sample if do_sample is None else do_sample
        actual_temperature = self.temperature if temperature is None else temperature
        actual_top_p = self.top_p if top_p is None else top_p
        actual_max_new_tokens = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)

        # vLLM has no do_sample flag. temperature=0 gives greedy decoding.
        if not actual_do_sample:
            actual_temperature = 0.0
            actual_top_p = 1.0

        sampling_params = SamplingParams(
            temperature=actual_temperature,
            top_p=actual_top_p,
            max_tokens=actual_max_new_tokens,
            skip_special_tokens=True,
            spaces_between_special_tokens=False,
        )

        for start in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[start : start + self.batch_size]
            outputs = self.model.generate(batch_prompts, sampling_params, use_tqdm=False)
            all_outputs.extend([out.outputs[0].text for out in outputs])

        return all_outputs


# --------------------------------------------------------------------------------------
# Resume / continue-chain helpers
# --------------------------------------------------------------------------------------

def _resume_example_key(inp: Dict[str, Any]) -> Tuple[str, str]:
    """
    Stable key used to match current dataset shard to a previous saved run.

    Prefer dataset_index because your WMT loader stores it explicitly.
    Fall back to other ids, then source sentence.
    """
    for key in ["dataset_index", "id", "idx", "example_idx"]:
        if key in inp and inp[key] is not None:
            return key, str(inp[key])

    if "source_sentence" in inp:
        return "source_sentence", str(inp["source_sentence"])

    if "source" in inp:
        return "source", str(inp["source"])

    raise KeyError(f"Could not build resume key for input keys={list(inp.keys())}")


def _nonempty_saved_text(x: Any) -> bool:
    return x is not None and str(x).strip() != ""


def _load_simple_exp(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ordered_resume_instances(
    *,
    resume_payload: Dict[str, Any],
    input_data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    prev_instances = resume_payload.get("instances", [])
    if not isinstance(prev_instances, list) or not prev_instances:
        raise ValueError("Resume JSON has no instances.")

    prev_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for inst in prev_instances:
        inp = inst.get("inputs", inst.get("input", None))
        if inp is None:
            raise KeyError("Resume instance has neither 'inputs' nor 'input'.")

        key = _resume_example_key(inp)

        if key in prev_by_key:
            raise ValueError(f"Duplicate resume key found in previous run: {key}")

        prev_by_key[key] = inst

    ordered = []
    missing = []

    for inp in input_data:
        key = _resume_example_key(inp)
        if key not in prev_by_key:
            missing.append(key)
        else:
            ordered.append(prev_by_key[key])

    if missing:
        preview = missing[:10]
        raise ValueError(
            f"Resume JSON is missing {len(missing)} examples from the current shard. "
            f"First missing keys: {preview}"
        )

    return ordered


def _get_outputs(inst: Dict[str, Any]) -> List[Dict[str, Any]]:
    outputs = inst.get("outputs", [])
    if outputs is None:
        outputs = []
    if not isinstance(outputs, list):
        raise TypeError(f"Instance outputs must be a list, got {type(outputs)}")
    if not outputs:
        raise ValueError("Cannot resume from an instance with empty outputs.")
    return outputs


def _last_nonempty_output(outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
    for row in reversed(outputs):
        if isinstance(row, dict) and _nonempty_saved_text(row.get("text", None)):
            return row
    raise ValueError("Could not find a non-empty saved text in previous outputs.")


def _reconstruct_state_path_from_instances(
    ordered_instances: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Convert saved per-instance outputs back into the internal state_path format.

    Saved format:
      instance i:
        outputs = [
          {"t": 0, "text": text_i_0, ...},
          {"t": 1, "text": text_i_1, ...},
          ...
        ]

    Internal state_path format:
      [
        {"t": 0, "text": [text_0_0, text_1_0, ...], ...},
        {"t": 1, "text": [text_0_1, text_1_1, ...], ...},
        ...
      ]
    """
    per_instance_outputs = [_get_outputs(inst) for inst in ordered_instances]
    lengths = [len(x) for x in per_instance_outputs]

    if len(set(lengths)) != 1:
        raise ValueError(
            "Resume outputs have unequal chain lengths across instances. "
            f"Lengths: {lengths[:20]}"
        )

    n_states = lengths[0]
    state_path: List[Dict[str, Any]] = []

    for j in range(n_states):
        rows_j = [outs[j] for outs in per_instance_outputs]

        # Union keys across instances at this chain position.
        keys = set()
        for r in rows_j:
            keys.update(r.keys())

        state: Dict[str, Any] = {}

        # t should be shared. If not, use the first one but keep going.
        t_values = [r.get("t", j) for r in rows_j]
        state["t"] = t_values[0]

        for key in sorted(keys):
            if key == "t":
                continue
            state[key] = [r.get(key, None) for r in rows_j]

        state_path.append(state)

    return state_path


def load_resume_state(
    *,
    resume_path: str,
    input_data: List[Dict[str, Any]],
    expected_method: str,
    keep_history: bool,
) -> Dict[str, Any]:
    """
    Load previous SimpleExp JSON and produce the state needed to continue the chain.
    """
    payload = _load_simple_exp(resume_path)
    meta = payload.get("meta", {})
    prev_method = meta.get("method", None)

    if prev_method is not None and str(prev_method) != expected_method:
        raise ValueError(
            f"Resume method mismatch. Previous JSON method={prev_method}, "
            f"but current method={expected_method}."
        )

    ordered_instances = _ordered_resume_instances(
        resume_payload=payload,
        input_data=input_data,
    )

    per_instance_outputs = [_get_outputs(inst) for inst in ordered_instances]
    last_rows = [_last_nonempty_output(outputs) for outputs in per_instance_outputs]

    current_texts = [str(row["text"]) for row in last_rows]

    last_t_values = []
    for row, outputs in zip(last_rows, per_instance_outputs):
        try:
            last_t_values.append(int(row.get("t", len(outputs) - 1)))
        except Exception:
            last_t_values.append(len(outputs) - 1)

    if len(set(last_t_values)) != 1:
        raise ValueError(
            "Previous run has inconsistent final t values across instances: "
            f"{last_t_values[:20]}"
        )

    initial_t = int(last_t_values[0])

    # Reconstruct cumulative attempts/acceptances from saved outputs.
    attempts = []
    acceptances = []

    for outputs in per_instance_outputs:
        n_attempts = 0
        n_accepts = 0

        for row in outputs:
            if not isinstance(row, dict):
                continue

            try:
                t_val = int(row.get("t", 0))
            except Exception:
                t_val = 0

            # t=0 is the initial sample, not an MH proposal attempt.
            if t_val <= 0:
                continue

            n_attempts += 1
            if bool(row.get("accepted", False)):
                n_accepts += 1

        attempts.append(n_attempts)
        acceptances.append(n_accepts)

    current_scores = None
    if expected_method == "pointwise_mh":
        scores = []
        all_have_scores = True

        for row in last_rows:
            score = row.get("pointwise_score", None)
            if score is None:
                all_have_scores = False
                break
            try:
                scores.append(float(score))
            except Exception:
                all_have_scores = False
                break

        if all_have_scores:
            current_scores = scores

    previous_state_path = None
    if keep_history:
        previous_state_path = _reconstruct_state_path_from_instances(ordered_instances)

    return {
        "resume_path": resume_path,
        "previous_meta": meta,
        "initial_t": initial_t,
        "current_texts": current_texts,
        "current_scores": current_scores,
        "attempts": attempts,
        "acceptances": acceptances,
        "previous_state_path": previous_state_path,
        "n_examples": len(input_data),
    }


def get_resume_path_for_method(args: argparse.Namespace, method: str) -> Optional[str]:
    if method == "pref_mh":
        return args.pref_resume_from_json or args.resume_from_json

    if method == "pointwise_mh":
        return args.pointwise_resume_from_json or args.resume_from_json

    raise ValueError(f"Unknown method: {method}")


# --------------------------------------------------------------------------------------
# MH kernels
# --------------------------------------------------------------------------------------

@dataclass
class SimpleChainOutputs:
    state_path: List[Dict[str, Any]]


def pref_mh_accept_probs(vote_counts: Sequence[int], n_votes: int) -> np.ndarray:
    vote_counts_np = np.asarray(vote_counts, dtype=np.int64)
    probs = np.zeros_like(vote_counts_np, dtype=np.float64)
    nonzero = vote_counts_np > 0
    factor = np.zeros_like(vote_counts_np, dtype=np.float64)
    factor[nonzero] = vote_counts_np[nonzero] / (n_votes - vote_counts_np[nonzero] + 1)
    probs[nonzero] = np.minimum(1.0, factor[nonzero])
    return probs


def pointwise_accept_probs(current_scores: Sequence[float], proposal_scores: Sequence[float], beta: float) -> np.ndarray:
    cur = np.asarray(current_scores, dtype=np.float64)
    prop = np.asarray(proposal_scores, dtype=np.float64)
    log_alpha = np.minimum(0.0, beta * (prop - cur))
    return np.exp(log_alpha)


def run_independent_pref_mh(
    *,
    input_data: List[Dict[str, Any]],
    generator: VLLMTranslationGenerator,
    judge: TransformersMTJudge,
    steps: int,
    n_votes: int,
    generation_top_p: float = 1.0,
    generation_min_p: float = 0.0,
    judge_max_parse_retries: int = 2,
    debug: bool = False,
    initial_texts: Optional[List[str]] = None,
    initial_t: int = 0,
    initial_attempts: Optional[Sequence[int]] = None,
    initial_acceptances: Optional[Sequence[int]] = None,
    initial_state_path: Optional[List[Dict[str, Any]]] = None,
) -> SimpleChainOutputs:
    if n_votes < 1:
        raise ValueError("n_votes must be >= 1")

    m = len(input_data)

    if initial_attempts is None:
        attempts = np.zeros(m, dtype=np.int64)
    else:
        attempts = np.asarray(initial_attempts, dtype=np.int64)

    if initial_acceptances is None:
        acceptances = np.zeros(m, dtype=np.int64)
    else:
        acceptances = np.asarray(initial_acceptances, dtype=np.int64)

    if initial_texts is None:
        print("Sampling initial translations...")
        current_texts = generate_full_translations(
            generator,
            input_data,
            top_p=generation_top_p,
            min_p=generation_min_p,
        )

        state_path: List[Dict[str, Any]] = [
            {
                "t": 0,
                "text": current_texts,
                "reward": [None] * m,
                "accepted": [True] * m,
                "accept_prob": [1.0] * m,
                "vote_count": [None] * m,
                "proposal_text": [None] * m,
                "proposal_reward": [None] * m,
                "acceptance_rate_so_far": [0.0] * m,
            }
        ]
        start_t = 0

    else:
        if len(initial_texts) != m:
            raise ValueError(f"initial_texts has length {len(initial_texts)}, expected {m}")

        print(f"Resuming Pref-MH from saved state t={initial_t}...")
        current_texts = list(initial_texts)
        start_t = int(initial_t)

        if initial_state_path is not None:
            state_path = list(initial_state_path)
        else:
            rates = acceptances / np.maximum(attempts, 1)
            state_path = [
                {
                    "t": start_t,
                    "text": current_texts,
                    "reward": [None] * m,
                    "accepted": [True] * m,
                    "accept_prob": [1.0] * m,
                    "vote_count": [None] * m,
                    "proposal_text": [None] * m,
                    "proposal_reward": [None] * m,
                    "acceptance_rate_so_far": rates.tolist(),
                    "resumed_initial_state": [True] * m,
                }
            ]

    for local_step in tqdm(range(1, steps + 1), desc="independent_pref_mh"):
        t = start_t + local_step
        attempts += 1
        proposal_texts = generate_full_translations(generator, input_data, top_p=generation_top_p, min_p=generation_min_p)
        vote_counts = judge.vote_counts(
            input_data=input_data,
            current_texts=current_texts,
            proposal_texts=proposal_texts,
            n_votes=n_votes,
            max_parse_retries=judge_max_parse_retries,
        )
        accept_probs = pref_mh_accept_probs(vote_counts, n_votes)
        accepted = np.random.rand(m) < accept_probs
        acceptances += accepted.astype(np.int64)

        next_texts = list(current_texts)
        for i, ok in enumerate(accepted):
            if ok:
                next_texts[i] = proposal_texts[i]
        current_texts = next_texts

        rates = acceptances / np.maximum(attempts, 1)
        state = {
            "t": t,
            "text": current_texts,
            "reward": [None] * m,
            "accepted": accepted.tolist(),
            "accept_prob": accept_probs.tolist(),
            "vote_count": [int(k) for k in vote_counts],
            "proposal_text": proposal_texts,
            "proposal_reward": [None] * m,
            "acceptance_rate_so_far": rates.tolist(),
        }
        state_path.append(state)

        if debug:
            print(json.dumps({"t": t, "vote_counts": vote_counts, "accept_probs": accept_probs.tolist(), "accepted": accepted.tolist()}, indent=2))

    print(f"Final mean acceptance rate: {float(np.mean(acceptances / np.maximum(attempts, 1))):.4f}")
    return SimpleChainOutputs(state_path=state_path)


def run_independent_pointwise_mh(
    *,
    input_data: List[Dict[str, Any]],
    generator: VLLMTranslationGenerator,
    judge: TransformersMTJudge,
    steps: int,
    pointwise_beta: float,
    generation_top_p: float = 1.0,
    generation_min_p: float = 0.0,
    pointwise_max_parse_retries: int = 2,
    pointwise_fallback_score: float = 0.0,
    pointwise_judge_max_new_tokens: int = 16,
    pointwise_do_sample: bool = False,
    pointwise_temperature: float = 0.0,
    pointwise_top_p: float = 1.0,
    debug: bool = False,
    initial_texts: Optional[List[str]] = None,
    initial_scores: Optional[List[float]] = None,
    initial_t: int = 0,
    initial_attempts: Optional[Sequence[int]] = None,
    initial_acceptances: Optional[Sequence[int]] = None,
    initial_state_path: Optional[List[Dict[str, Any]]] = None,
) -> SimpleChainOutputs:
  
    
    m = len(input_data)

    if initial_attempts is None:
        attempts = np.zeros(m, dtype=np.int64)
    else:
        attempts = np.asarray(initial_attempts, dtype=np.int64)

    if initial_acceptances is None:
        acceptances = np.zeros(m, dtype=np.int64)
    else:
        acceptances = np.asarray(initial_acceptances, dtype=np.int64)

    if initial_texts is None:
        print("Sampling initial translations...")
        current_texts = generate_full_translations(
            generator,
            input_data,
            top_p=generation_top_p,
            min_p=generation_min_p,
        )

        current_scores = judge.pointwise_scores(
            input_data=input_data,
            texts=current_texts,
            max_parse_retries=pointwise_max_parse_retries,
            fallback_score=pointwise_fallback_score,
            max_new_tokens=pointwise_judge_max_new_tokens,
            do_sample=pointwise_do_sample,
            temperature=pointwise_temperature,
            top_p=pointwise_top_p,
        )

        state_path: List[Dict[str, Any]] = [
            {
                "t": 0,
                "text": current_texts,
                "reward": [None] * m,
                "accepted": [True] * m,
                "accept_prob": [1.0] * m,
                "pointwise_score": current_scores,
                "proposal_text": [None] * m,
                "proposal_reward": [None] * m,
                "proposal_pointwise_score": [None] * m,
                "score_delta": [None] * m,
                "acceptance_rate_so_far": [0.0] * m,
            }
        ]
        start_t = 0

    else:
        if len(initial_texts) != m:
            raise ValueError(f"initial_texts has length {len(initial_texts)}, expected {m}")

        print(f"Resuming pointwise-MH from saved state t={initial_t}...")
        current_texts = list(initial_texts)
        start_t = int(initial_t)

        if initial_scores is None:
            print("Previous run did not contain usable pointwise_score values; recomputing current scores...")
            current_scores = judge.pointwise_scores(
                input_data=input_data,
                texts=current_texts,
                max_parse_retries=pointwise_max_parse_retries,
                fallback_score=pointwise_fallback_score,
                max_new_tokens=pointwise_judge_max_new_tokens,
                do_sample=pointwise_do_sample,
                temperature=pointwise_temperature,
                top_p=pointwise_top_p,
            )
        else:
            if len(initial_scores) != m:
                raise ValueError(f"initial_scores has length {len(initial_scores)}, expected {m}")
            current_scores = list(initial_scores)

        if initial_state_path is not None:
            state_path = list(initial_state_path)
        else:
            rates = acceptances / np.maximum(attempts, 1)
            state_path = [
                {
                    "t": start_t,
                    "text": current_texts,
                    "reward": [None] * m,
                    "accepted": [True] * m,
                    "accept_prob": [1.0] * m,
                    "pointwise_score": current_scores,
                    "proposal_text": [None] * m,
                    "proposal_reward": [None] * m,
                    "proposal_pointwise_score": [None] * m,
                    "score_delta": [None] * m,
                    "acceptance_rate_so_far": rates.tolist(),
                    "resumed_initial_state": [True] * m,
                }
            ]

    for local_step in tqdm(range(1, steps + 1), desc="independent_pointwise_mh"):
        t = start_t + local_step
        attempts += 1
        proposal_texts = generate_full_translations(generator, input_data, top_p=generation_top_p, min_p=generation_min_p)
        proposal_scores = judge.pointwise_scores(
            input_data=input_data,
            texts=proposal_texts,
            max_parse_retries=pointwise_max_parse_retries,
            fallback_score=pointwise_fallback_score,
            max_new_tokens=pointwise_judge_max_new_tokens,
            do_sample=pointwise_do_sample,
            temperature=pointwise_temperature,
            top_p=pointwise_top_p,
        )
        accept_probs = pointwise_accept_probs(current_scores, proposal_scores, pointwise_beta)
        accepted = np.random.rand(m) < accept_probs
        acceptances += accepted.astype(np.int64)

        current_scores_np = np.asarray(current_scores, dtype=np.float64)
        proposal_scores_np = np.asarray(proposal_scores, dtype=np.float64)
        score_delta = (proposal_scores_np - current_scores_np).tolist()

        next_texts = list(current_texts)
        next_scores = list(current_scores)
        for i, ok in enumerate(accepted):
            if ok:
                next_texts[i] = proposal_texts[i]
                next_scores[i] = proposal_scores[i]
        current_texts = next_texts
        current_scores = next_scores

        rates = acceptances / np.maximum(attempts, 1)
        state = {
            "t": t,
            "text": current_texts,
            "reward": [None] * m,
            "accepted": accepted.tolist(),
            "accept_prob": accept_probs.tolist(),
            "pointwise_score": current_scores,
            "proposal_text": proposal_texts,
            "proposal_reward": [None] * m,
            "proposal_pointwise_score": proposal_scores,
            "score_delta": score_delta,
            "acceptance_rate_so_far": rates.tolist(),
        }
        state_path.append(state)

        if debug:
            print(json.dumps({"t": t, "proposal_scores": proposal_scores, "accept_probs": accept_probs.tolist(), "accepted": accepted.tolist()}, indent=2))

    print(f"Final mean acceptance rate: {float(np.mean(acceptances / np.maximum(attempts, 1))):.4f}")
    return SimpleChainOutputs(state_path=state_path)


# --------------------------------------------------------------------------------------
# Output formatting
# --------------------------------------------------------------------------------------

def format_outputs(chain_outputs: SimpleChainOutputs, input_data: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    outputs: List[List[Dict[str, Any]]] = []
    for i in range(len(input_data)):
        inst_outputs = []
        for state in chain_outputs.state_path:
            row = {"t": state["t"]}
            for key, val in state.items():
                if key == "t":
                    continue
                if isinstance(val, list) and len(val) == len(input_data):
                    row[key] = val[i]
                else:
                    row[key] = val
            inst_outputs.append(row)
        outputs.append(inst_outputs)
    return outputs


def save_simple_exp(
    *,
    save_path: str,
    meta: Dict[str, Any],
    input_data: List[Dict[str, Any]],
    outputs: List[List[Dict[str, Any]]],
) -> str:
    os.makedirs(save_path, exist_ok=True)
    payload = {
        "meta": meta,
        "instances": [
            {"inputs": inp, "outputs": out}
            for inp, out in zip(input_data, outputs)
        ],
        "evals": {},
    }

    safe_method = meta.get("method", "method")
    safe_llm = meta.get("llm", "llm")
    safe_lp = meta.get("language_pair", "lp")
    seed = meta.get("seed", 0)
    batch_idx = meta.get("batch_idx", "na")
    num_batches = meta.get("num_batches", "na")
    n_votes = meta.get("n_votes", "na")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_method}_{safe_llm}_{safe_lp}_batch{batch_idx}of{num_batches}_N{n_votes}_seed{seed}_{timestamp}.json"
    path = os.path.join(save_path, filename)

    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    print(f"Saved results to {path}")
    return path


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone independent Pref-MH / pointwise MH for WMT")

    parser.add_argument("--method", choices=["pref_mh", "pointwise_mh", "both"], default="pref_mh")

    parser.add_argument(
        "--llm",
        choices=sorted(list(LLM_CONFIGS.keys()) + ["custom"]),
        help="Preset to use. Use --llm custom with --generator_model_path for any vLLM/HF model.",
    )
    parser.add_argument("--generator_model_path", type=str, default=None, help="Full Hugging Face id or local path for the generator. Overrides preset path.")
    parser.add_argument(
        "--prompt_style",
        choices=["preset", "chat", "plain", "custom"],
        default="preset",
        help=(
            "How to format translation prompts. preset uses tower/alma preset. "
            "chat uses the generator tokenizer chat template. plain uses a generic text prompt. "
            "custom uses --custom_prompt_template. For --llm custom, preset is automatically treated as chat unless --custom_prompt_template is set."
        ),
    )
    parser.add_argument(
        "--custom_prompt_template",
        type=str,
        default=None,
        help=(
            "Python .format template with fields {source_language}, {target_language}, {source_sentence}. "
            "Used when --prompt_style custom."
        ),
    )
    parser.add_argument("--language_pair", type=str, default="en-de")
    parser.add_argument("--year", type=str, default="23")
    parser.add_argument("--dataset_limit", type=int, default=None)

    # Sharding: explicit range overrides num_batches/batch_idx.
    parser.add_argument("--num_batches", type=int, default=1)
    parser.add_argument("--batch_idx", type=int, default=0)
    parser.add_argument("--start_idx", type=int, default=None)
    parser.add_argument("--end_idx", type=int, default=None)

    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_path", type=str, default="mt-outputs/independent_mh_clean")
    parser.add_argument("--debug", action="store_true")

    # Generator/vLLM args.
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=800)
    parser.add_argument("--max_prompt_length", type=int, default=1200)
    parser.add_argument("--stop_tokens", nargs="*", default=None, help="Override default stop tokens. Pass no values after flag for [].")
    parser.add_argument("--include_stop_str_in_output", action="store_true", default=True)
    parser.add_argument("--no_include_stop_str_in_output", dest="include_stop_str_in_output", action="store_false")
    parser.add_argument("--skip_special_tokens", action="store_true", default=True)
    parser.add_argument("--no_skip_special_tokens", dest="skip_special_tokens", action="store_false")
    parser.add_argument("--device_count", type=int, default=1, help="vLLM tensor_parallel_size for the generator.")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--generator_dtype", type=str, default="bfloat16")
    parser.add_argument("--download_dir", type=str, default=None)
    parser.add_argument("--enforce_eager", action="store_true", default=True)
    parser.add_argument("--no_enforce_eager", dest="enforce_eager", action="store_false")

    # Pairwise Pref-MH args.
    parser.add_argument("--n_votes", type=int, default=9)
    parser.add_argument("--judge_max_parse_retries", type=int, default=2)

    # Pointwise MH args.
    parser.add_argument("--pointwise_beta", type=float, default=1.0)
    parser.add_argument("--pointwise_max_parse_retries", type=int, default=2)
    parser.add_argument("--pointwise_fallback_score", type=float, default=0.0)
    parser.add_argument("--pointwise_judge_max_new_tokens", type=int, default=16)
    parser.add_argument("--pointwise_do_sample", action="store_true", default=False)
    parser.add_argument("--pointwise_temperature", type=float, default=0.0)
    parser.add_argument("--pointwise_top_p", type=float, default=1.0)

    # Judge args.
    parser.add_argument(
        "--judge_backend",
        choices=["hf", "same_vllm"],
        default="hf",
        help=(
            "hf loads a separate Hugging Face judge model. "
            "same_vllm reuses the generator vLLM model as the judge, so only one model is loaded."
        ),
    )
    parser.add_argument("--judge_model_path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--judge_device", type=str, default="cuda:1")
    parser.add_argument("--judge_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32", "auto"])
    parser.add_argument("--judge_batch_size", type=int, default=4)
    parser.add_argument("--judge_temperature", type=float, default=0.7)
    parser.add_argument("--judge_top_p", type=float, default=0.9)
    parser.add_argument("--judge_max_new_tokens", type=int, default=8)
    parser.add_argument("--judge_do_sample", action="store_true", default=True)
    parser.add_argument("--judge_no_sample", dest="judge_do_sample", action="store_false")

    # Resume / continue-chain args.
    parser.add_argument(
        "--resume_from_json",
        type=str,
        default=None,
        help=(
            "Continue a chain from a previous SimpleExp JSON. "
            "Use this with --method pref_mh or --method pointwise_mh. "
            "For --method both, prefer --pref_resume_from_json and --pointwise_resume_from_json."
        ),
    )
    parser.add_argument(
        "--pref_resume_from_json",
        type=str,
        default=None,
        help="Previous SimpleExp JSON to continue when running pref_mh.",
    )
    parser.add_argument(
        "--pointwise_resume_from_json",
        type=str,
        default=None,
        help="Previous SimpleExp JSON to continue when running pointwise_mh.",
    )
    parser.add_argument(
        "--resume_keep_history",
        action="store_true",
        default=True,
        help="When resuming, include previous outputs in the new saved JSON.",
    )
    parser.add_argument(
        "--resume_drop_history",
        dest="resume_keep_history",
        action="store_false",
        help="When resuming, save only the resumed initial state plus new steps.",
    )

    return parser.parse_args()



def resolve_generator_config(args: argparse.Namespace) -> Tuple[str, Optional[str], str, List[str]]:
    """
    Resolve generator model path, prompt template, prompt style, and stop tokens.

    For custom/user-specified generators, the safest default is chat prompting
    using the model tokenizer's chat template. For base/non-chat models, use
    --prompt_style plain instead.
    """
    if args.llm == "custom":
        if args.generator_model_path is None:
            raise ValueError("--llm custom requires --generator_model_path")
        model_path = args.generator_model_path
        if args.custom_prompt_template is not None:
            prompt_style = "custom"
            prompt_template = args.custom_prompt_template
        elif args.prompt_style == "preset":
            prompt_style = "chat"
            prompt_template = None
        else:
            prompt_style = args.prompt_style
            prompt_template = args.custom_prompt_template
    else:
        model_path = args.generator_model_path or LLM_CONFIGS[args.llm]["path"]
        if args.custom_prompt_template is not None:
            prompt_style = "custom"
            prompt_template = args.custom_prompt_template
        elif args.prompt_style == "preset":
            prompt_style = "preset"
            prompt_template = LLM_CONFIGS[args.llm]["prompt_template"]
        else:
            prompt_style = args.prompt_style
            prompt_template = args.custom_prompt_template

    if prompt_style in {"preset", "custom"} and prompt_template is None:
        raise ValueError(f"prompt_style={prompt_style} requires a prompt template")

    if args.stop_tokens is not None:
        stop_tokens = args.stop_tokens
    elif args.llm != "custom":
        stop_tokens = LLM_CONFIGS[args.llm]["default_stop_tokens"]
    else:
        # For arbitrary chat models, EOS is often enough; empty stop list lets the
        # model stop via EOS/max_new_tokens.
        stop_tokens = []

    return model_path, prompt_template, prompt_style, stop_tokens


def run_one_method(
    *,
    method: str,
    args: argparse.Namespace,
    input_data: List[Dict[str, Any]],
    shard_info: Dict[str, Any],
    generator: VLLMTranslationGenerator,
    judge: TransformersMTJudge,
) -> str:
    resume_path = get_resume_path_for_method(args, method)
    resume_state = None

    if resume_path is not None:
        resume_state = load_resume_state(
            resume_path=resume_path,
            input_data=input_data,
            expected_method=method,
            keep_history=args.resume_keep_history,
        )

        print(
            f"Loaded resume state for {method}: "
            f"path={resume_path}, "
            f"initial_t={resume_state['initial_t']}, "
            f"n_examples={resume_state['n_examples']}, "
            f"keep_history={args.resume_keep_history}"
        )

    if method == "pref_mh":
        chain_outputs = run_independent_pref_mh(
            input_data=input_data,
            generator=generator,
            judge=judge,
            steps=args.steps,
            n_votes=args.n_votes,
            generation_top_p=args.top_p,
            generation_min_p=args.min_p,
            judge_max_parse_retries=args.judge_max_parse_retries,
            debug=args.debug,
            initial_texts=None if resume_state is None else resume_state["current_texts"],
            initial_t=0 if resume_state is None else resume_state["initial_t"],
            initial_attempts=None if resume_state is None else resume_state["attempts"],
            initial_acceptances=None if resume_state is None else resume_state["acceptances"],
            initial_state_path=None if resume_state is None else resume_state["previous_state_path"],
        )
        target_note = (
            "Targets q_base(y|source) * exp(S_pairwise_judge(y|source)) under the BT judge assumption. "
            "Since q proposal is an independent draw from q_base, the p0/q factor cancels."
        )
        acceptance = "min(1, K / (N-K+1))"
    elif method == "pointwise_mh":
        chain_outputs = run_independent_pointwise_mh(
            input_data=input_data,
            generator=generator,
            judge=judge,
            steps=args.steps,
            pointwise_beta=args.pointwise_beta,
            generation_top_p=args.top_p,
            generation_min_p=args.min_p,
            pointwise_max_parse_retries=args.pointwise_max_parse_retries,
            pointwise_fallback_score=args.pointwise_fallback_score,
            pointwise_judge_max_new_tokens=args.pointwise_judge_max_new_tokens,
            pointwise_do_sample=args.pointwise_do_sample,
            pointwise_temperature=args.pointwise_temperature,
            pointwise_top_p=args.pointwise_top_p,
            debug=args.debug,
            initial_texts=None if resume_state is None else resume_state["current_texts"],
            initial_scores=None if resume_state is None else resume_state["current_scores"],
            initial_t=0 if resume_state is None else resume_state["initial_t"],
            initial_attempts=None if resume_state is None else resume_state["attempts"],
            initial_acceptances=None if resume_state is None else resume_state["acceptances"],
            initial_state_path=None if resume_state is None else resume_state["previous_state_path"],
        )
        target_note = (
            "Targets q_base(y|source) * exp(pointwise_beta * score_judge(y|source)) if the score is deterministic. "
            "Since q proposal is an independent draw from q_base, the p0/q factor cancels."
        )
        acceptance = "min(1, exp(pointwise_beta * (score_proposal - score_current)))"
    else:
        raise ValueError(f"Unknown method: {method}")

    outputs = format_outputs(chain_outputs, input_data)

    generator_model_path, _, prompt_style, stop_tokens = resolve_generator_config(args)

    resume_initial_t = 0 if resume_state is None else int(resume_state["initial_t"])
    total_steps_after_resume = resume_initial_t + int(args.steps)

    meta = {
        "method": method,
        "proposal": "full_independent_translation_from_base_vllm_generator",
        "acceptance": acceptance,
        "target_note": target_note,
        "steps": total_steps_after_resume,
        "steps_this_run": args.steps,
        "resumed_from_json": None if resume_state is None else resume_state["resume_path"],
        "resume_initial_t": resume_initial_t if resume_state is not None else None,
        "resume_keep_history": args.resume_keep_history if resume_state is not None else None,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "max_new_tokens": args.max_new_tokens,
        "max_prompt_length": args.max_prompt_length,
        "prompt_style": prompt_style,
        "custom_prompt_template": args.custom_prompt_template,
        "stop_tokens": stop_tokens,
        "include_stop_str_in_output": args.include_stop_str_in_output,
        "skip_special_tokens": args.skip_special_tokens,
        "llm": args.llm,
        "generator_model_path": generator_model_path,
        "language_pair": args.language_pair,
        "year": args.year,
        "dataset_limit": args.dataset_limit,
        "seed": args.seed,
        "at": datetime.now().isoformat(),
        "n_votes": args.n_votes if method == "pref_mh" else None,
        "pointwise_beta": args.pointwise_beta if method == "pointwise_mh" else None,
        "judge_backend": args.judge_backend,
        "judge_model_path": args.judge_model_path if args.judge_backend == "hf" else generator_model_path,
        "judge_device": args.judge_device if args.judge_backend == "hf" else "same_vllm",
        "judge_dtype": args.judge_dtype,
        "judge_batch_size": args.judge_batch_size,
        "judge_temperature": args.judge_temperature,
        "judge_top_p": args.judge_top_p,
        "judge_max_new_tokens": args.judge_max_new_tokens,
        "judge_do_sample": args.judge_do_sample,
        "pointwise_do_sample": args.pointwise_do_sample,
        "pointwise_temperature": args.pointwise_temperature,
        "pointwise_judge_max_new_tokens": args.pointwise_judge_max_new_tokens,
        "judge_stats": judge.stats.to_dict(),
        **shard_info,
    }
    return save_simple_exp(save_path=args.save_path, meta=meta, input_data=input_data, outputs=outputs)


def main() -> None:
    args = parse_args()
    if args.method == "both" and args.resume_from_json is not None:
        raise ValueError(
            "When using --method both, do not use --resume_from_json because the two methods "
            "need separate previous JSON files. Use --pref_resume_from_json and "
            "--pointwise_resume_from_json instead."
        )
    set_seed(args.seed)

    generator_model_path, prompt_template, prompt_style, stop_tokens = resolve_generator_config(args)

    print("Loading dataset...")
    all_data = load_wmt_data(
        language_pair=args.language_pair,
        year=args.year,
        dataset_limit=args.dataset_limit,
    )
    input_data, shard_info = shard_input_data(
        all_data,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        num_batches=args.num_batches,
        batch_idx=args.batch_idx,
    )
    if not input_data:
        raise ValueError(f"Selected shard is empty: {shard_info}")
    print(f"Selected shard: {json.dumps(shard_info, indent=2)}")

    generator = VLLMTranslationGenerator(
        model_path=generator_model_path,
        prompt_template=prompt_template,
        prompt_style=prompt_style,
        max_new_tokens=args.max_new_tokens,
        max_prompt_length=args.max_prompt_length,
        stop_tokens=stop_tokens,
        temperature=args.temperature,
        skip_special_tokens=args.skip_special_tokens,
        include_stop_str_in_output=args.include_stop_str_in_output,
        tensor_parallel_size=args.device_count,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.generator_dtype,
        download_dir=args.download_dir or os.environ.get("HF_HOME"),
        enforce_eager=args.enforce_eager,
        seed=args.seed,
    )

    if args.judge_backend == "same_vllm":
        judge = VLLMMTJudge(
            vllm_model=generator.model,
            tokenizer=generator.tokenizer,
            model_path=generator_model_path,
            batch_size=args.judge_batch_size,
            temperature=args.judge_temperature,
            top_p=args.judge_top_p,
            max_new_tokens=args.judge_max_new_tokens,
            do_sample=args.judge_do_sample,
            seed=args.seed,
        )
    else:
        judge = TransformersMTJudge(
            model_path=args.judge_model_path,
            device=args.judge_device,
            dtype=args.judge_dtype,
            batch_size=args.judge_batch_size,
            temperature=args.judge_temperature,
            top_p=args.judge_top_p,
            max_new_tokens=args.judge_max_new_tokens,
            do_sample=args.judge_do_sample,
            seed=args.seed,
        )

    methods = ["pref_mh", "pointwise_mh"] if args.method == "both" else [args.method]
    saved_paths = []
    for method in methods:
        print("=" * 100)
        print(f"Running method: {method}")
        print("=" * 100)
        set_seed(args.seed)  # make each method reproducible when run separately or via --method both
        saved_paths.append(
            run_one_method(
                method=method,
                args=args,
                input_data=input_data,
                shard_info=shard_info,
                generator=generator,
                judge=judge,
            )
        )

    print("Finished. Saved files:")
    for p in saved_paths:
        print(p)


if __name__ == "__main__":
    main()
