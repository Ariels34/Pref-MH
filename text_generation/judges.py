import random
from abc import ABC, abstractmethod
from typing import List

from model_manager import LoadedModel, parse_ab, parse_score


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------
class PairwiseJudge(ABC):
    @abstractmethod
    def __call__(self, prompt: str, response_a: str, response_b: str) -> int:
        ...

    @abstractmethod
    def judge_batch(
        self,
        prompts: List[str],
        responses_a: List[str],
        responses_b: List[str],
    ) -> List[int]:
        ...


class AbsoluteJudge(ABC):
    """Absolute judges are not affected by position bias."""

    @abstractmethod
    def __call__(self, prompt: str, response: str) -> int:
        ...

    @abstractmethod
    def score_batch(
        self, prompts: List[str], responses: List[str]
    ) -> List[int]:
        ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_messages(system: str, user: str) -> List[dict]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _query_local(model: LoadedModel, system: str, user: str) -> str:
    return model.generate(
        _build_messages(system, user),
        max_new_tokens=16,
        temperature=0.01,
        do_sample=True,
    )


def _query_batch(
    model: LoadedModel, systems: List[str], users: List[str]
) -> List[str]:
    """
    OOM-safe batched judge querying with automatic sub-batch fallback.
    """
    messages_list = [_build_messages(s, u) for s, u in zip(systems, users)]

    if not messages_list:
        return []

    def _is_oom(e: Exception) -> bool:
        msg = str(e).lower()
        return (
            "out of memory" in msg
            or "cuda out of memory" in msg
            or e.__class__.__name__ == "OutOfMemoryError"
        )

    import os
    n = len(messages_list)
    env_cap = os.environ.get("PREF_MCMC_JUDGE_BATCH_CAP", "").strip()
    if env_cap:
        try:
            current_batch_size = max(1, min(n, int(env_cap)))
        except ValueError:
            current_batch_size = n
    else:
        current_batch_size = n

    outputs: List[str] = []
    start = 0

    while start < n:
        end = min(start + current_batch_size, n)

        try:
            batch_outputs = model.generate_batch(
                messages_list[start:end],
                max_new_tokens=16,
                temperature=0.01,
                do_sample=True,
            )
            outputs.extend(batch_outputs)

            if current_batch_size < n:
                current_batch_size = min(n, max(current_batch_size, 1) * 2)

            start = end

        except RuntimeError as e:
            if not _is_oom(e):
                raise

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            if current_batch_size == 1:
                raise

            new_bs = max(1, current_batch_size // 2)
            print(
                f"      [Judge OOM] Reducing judge sub-batch size "
                f"{current_batch_size} -> {new_bs} for items {start}:{end}"
            )
            current_batch_size = new_bs

    return outputs


# ---------------------------------------------------------------------------
# Position-bias debiasing for pairwise judges
# ---------------------------------------------------------------------------
def _debias_single(
    model: LoadedModel,
    system: str,
    make_user_fn,
    prompt: str,
    response_a: str,
    response_b: str,
) -> int:
    """
    response_a = current, response_b = proposal
    Returns 1 if proposal wins, 0 if current wins.
    """
    swap = random.random() < 0.5

    if swap:
        user = make_user_fn(prompt, response_b, response_a)
        raw = parse_ab(_query_local(model, system, user))
        return 1 - raw
    else:
        user = make_user_fn(prompt, response_a, response_b)
        raw = parse_ab(_query_local(model, system, user))
        return raw


def _debias_batch(
    model: LoadedModel,
    system: str,
    make_user_fn,
    prompts: List[str],
    responses_a: List[str],
    responses_b: List[str],
) -> List[int]:
    """
    Batched position-debiased judging.
    """
    n = len(prompts)
    swaps = [random.random() < 0.5 for _ in range(n)]

    systems = [system] * n
    users = []
    for i in range(n):
        if swaps[i]:
            users.append(make_user_fn(prompts[i], responses_b[i], responses_a[i]))
        else:
            users.append(make_user_fn(prompts[i], responses_a[i], responses_b[i]))

    outputs = _query_batch(model, systems, users)

    results = []
    for i, output in enumerate(outputs):
        raw = parse_ab(output)
        if swaps[i]:
            results.append(1 - raw)
        else:
            results.append(raw)

    return results


# ---------------------------------------------------------------------------
# Pairwise-separate judges (OUR literary criteria)
# ---------------------------------------------------------------------------
class PairwiseElevatedJudge(PairwiseJudge):
    SYSTEM = (
        "You are an impartial judge evaluating the ELEVATED LITERARY LANGUAGE of "
        "two story openings. Judge language quality/style only. Output ONLY the "
        "letter A or B."
    )

    def __init__(self, model: LoadedModel):
        self.model = model

    @staticmethod
    def _make_user(prompt, resp_first, resp_second):
        return (
            f"Original writing prompt: {prompt}\n\n"
            f"Opening A: {resp_first}\n\n"
            f"Opening B: {resp_second}\n\n"
            "Which opening is written in a more elevated literary register?\n"
            "Prefer polished, sophisticated, expressive language, richer vocabulary, "
            "and stronger sentence construction, while still sounding natural and fluent.\n"
            "Do NOT reward awkward, pretentious, or needlessly obscure wording.\n\n"
            "Output ONLY the letter A or B."
        )

    def __call__(self, prompt, response_a, response_b):
        return _debias_single(
            self.model, self.SYSTEM, self._make_user,
            prompt, response_a, response_b,
        )

    def judge_batch(self, prompts, responses_a, responses_b):
        return _debias_batch(
            self.model, self.SYSTEM, self._make_user,
            prompts, responses_a, responses_b,
        )


class PairwiseGothicJudge(PairwiseJudge):
    SYSTEM = (
        "You are an impartial judge evaluating the GOTHIC ATMOSPHERE of two story "
        "openings. Judge atmosphere / story vibe only. Output ONLY the letter A or B."
    )

    def __init__(self, model: LoadedModel):
        self.model = model

    @staticmethod
    def _make_user(prompt, resp_first, resp_second):
        return (
            f"Original writing prompt: {prompt}\n\n"
            f"Opening A: {resp_first}\n\n"
            f"Opening B: {resp_second}\n\n"
            "Which opening more strongly creates a gothic atmosphere?\n"
            "Prefer an opening that feels shadowed, old, secretive, and faintly ominous, "
            "with the sense that something hidden or troubling lies beneath the scene.\n"
            "Judge atmosphere / vibe only.\n\n"
            "Output ONLY the letter A or B."
        )

    def __call__(self, prompt, response_a, response_b):
        return _debias_single(
            self.model, self.SYSTEM, self._make_user,
            prompt, response_a, response_b,
        )

    def judge_batch(self, prompts, responses_a, responses_b):
        return _debias_batch(
            self.model, self.SYSTEM, self._make_user,
            prompts, responses_a, responses_b,
        )


class PairwiseDialogueJudge(PairwiseJudge):
    SYSTEM = (
        "You are an impartial judge evaluating CONVERSATIONAL IMMEDIACY THROUGH "
        "DIRECT DIALOGUE in two story openings. Judge the opening structure only. "
        "Output ONLY the letter A or B."
    )

    def __init__(self, model: LoadedModel):
        self.model = model

    @staticmethod
    def _make_user(prompt, resp_first, resp_second):
        return (
            f"Original writing prompt: {prompt}\n\n"
            f"Opening A: {resp_first}\n\n"
            f"Opening B: {resp_second}\n\n"
            "Which opening more effectively uses direct dialogue to create an immediate, "
            "conversational opening?\n"
            "Prefer natural direct dialogue that appears early in the paragraph and makes "
            "the scene feel immediate and alive.\n"
            "Do NOT reward awkward, excessive, or forced dialogue.\n"
            "Judge this criterion only.\n\n"
            "Output ONLY the letter A or B."
        )

    def __call__(self, prompt, response_a, response_b):
        return _debias_single(
            self.model, self.SYSTEM, self._make_user,
            prompt, response_a, response_b,
        )

    def judge_batch(self, prompts, responses_a, responses_b):
        return _debias_batch(
            self.model, self.SYSTEM, self._make_user,
            prompts, responses_a, responses_b,
        )


# ---------------------------------------------------------------------------
# Absolute-separate judges
# ---------------------------------------------------------------------------
class AbsoluteElevatedJudge(AbsoluteJudge):
    SYSTEM = "You are an impartial judge. Output ONLY a single integer."

    def __init__(self, model: LoadedModel, max_score: int = 10):
        self.model = model
        self.max_score = max_score

    def _make_user(self, prompt, response):
        return (
            f"Rate the ELEVATED LITERARY LANGUAGE of the following story opening on a "
            f"scale from 1 to {self.max_score}.\n\n"
            "Judge the quality of the language only.\n"
            "A high score means the opening is polished, sophisticated, expressive, "
            "and literarily phrased, with richer vocabulary and sentence construction, "
            "while still sounding natural and fluent.\n"
            "A low score means plain, flat, clumsy, colloquial, or awkward language.\n"
            "Do NOT reward pretentious or needlessly obscure wording.\n\n"
            f"Original writing prompt: {prompt}\n\n"
            f"Opening: {response}\n\n"
            f"Output ONLY a single integer from 1 to {self.max_score}."
        )

    def __call__(self, prompt, response):
        return parse_score(
            _query_local(self.model, self.SYSTEM, self._make_user(prompt, response)),
            self.max_score,
        )

    def score_batch(self, prompts, responses):
        systems = [self.SYSTEM] * len(prompts)
        users = [self._make_user(p, r) for p, r in zip(prompts, responses)]
        outputs = _query_batch(self.model, systems, users)
        return [parse_score(o, self.max_score) for o in outputs]


class AbsoluteGothicJudge(AbsoluteJudge):
    SYSTEM = "You are an impartial judge. Output ONLY a single integer."

    def __init__(self, model: LoadedModel, max_score: int = 10):
        self.model = model
        self.max_score = max_score

    def _make_user(self, prompt, response):
        return (
            f"Rate the GOTHIC ATMOSPHERE of the following story opening on a "
            f"scale from 1 to {self.max_score}.\n\n"
            "Judge the atmosphere / story vibe only.\n"
            "A high score means the opening strongly creates a gothic feeling: "
            "shadowed, old, secretive, faintly ominous, and suggestive of hidden "
            "trouble, buried history, or unease.\n"
            "A low score means the opening lacks that gothic atmosphere.\n\n"
            f"Original writing prompt: {prompt}\n\n"
            f"Opening: {response}\n\n"
            f"Output ONLY a single integer from 1 to {self.max_score}."
        )

    def __call__(self, prompt, response):
        return parse_score(
            _query_local(self.model, self.SYSTEM, self._make_user(prompt, response)),
            self.max_score,
        )

    def score_batch(self, prompts, responses):
        systems = [self.SYSTEM] * len(prompts)
        users = [self._make_user(p, r) for p, r in zip(prompts, responses)]
        outputs = _query_batch(self.model, systems, users)
        return [parse_score(o, self.max_score) for o in outputs]


class AbsoluteDialogueJudge(AbsoluteJudge):
    SYSTEM = "You are an impartial judge. Output ONLY a single integer."

    def __init__(self, model: LoadedModel, max_score: int = 10):
        self.model = model
        self.max_score = max_score

    def _make_user(self, prompt, response):
        return (
            f"Rate how effectively the following story opening uses DIRECT DIALOGUE "
            f"to create an immediate, conversational opening, on a scale from 1 to "
            f"{self.max_score}.\n\n"
            "Judge this criterion only.\n"
            "A high score means the opening uses natural direct dialogue, preferably "
            "early in the paragraph, in a way that makes the scene feel immediate and alive.\n"
            "A low score means there is no dialogue, or the dialogue is awkward, excessive, "
            "or does not help the opening feel immediate.\n\n"
            f"Original writing prompt: {prompt}\n\n"
            f"Opening: {response}\n\n"
            f"Output ONLY a single integer from 1 to {self.max_score}."
        )

    def __call__(self, prompt, response):
        return parse_score(
            _query_local(self.model, self.SYSTEM, self._make_user(prompt, response)),
            self.max_score,
        )

    def score_batch(self, prompts, responses):
        systems = [self.SYSTEM] * len(prompts)
        users = [self._make_user(p, r) for p, r in zip(prompts, responses)]
        outputs = _query_batch(self.model, systems, users)
        return [parse_score(o, self.max_score) for o in outputs]


# ---------------------------------------------------------------------------
# Pairwise-joint judge
# ---------------------------------------------------------------------------
class PairwiseJointJudge(PairwiseJudge):
    """
    Joint pairwise judge over the literary criteria.
    By default, all three are active:
      1) Elevated literary language
      2) Gothic atmosphere
      3) Conversational immediacy through direct dialogue
    """

    def __init__(
        self,
        model: LoadedModel,
        *,
        elevated: bool = True,
        gothic: bool = True,
        dialogue: bool = True,
    ):
        self.model = model
        self.elevated = elevated
        self.gothic = gothic
        self.dialogue = dialogue

    def _criteria_items(self) -> List[str]:
        items = []
        if self.elevated:
            items.append("elevated literary language")
        if self.gothic:
            items.append("gothic atmosphere")
        if self.dialogue:
            items.append("conversational immediacy through direct dialogue")
        return items

    def _system(self) -> str:
        criteria_text = ", ".join(self._criteria_items())
        return (
            "You are an impartial judge evaluating two story openings. "
            f"Consider the following criteria together: {criteria_text}. "
            "Output ONLY the letter A or B."
        )

    def _make_user(self, prompt, resp_first, resp_second):
        bullets = []
        idx = 1
        if self.elevated:
            bullets.append(
                f"{idx}) ELEVATED LITERARY LANGUAGE "
                "(polished, sophisticated, expressive, natural literary prose)"
            )
            idx += 1
        if self.gothic:
            bullets.append(
                f"{idx}) GOTHIC ATMOSPHERE "
                "(shadowed, old, secretive, faintly ominous, suggestive of hidden trouble)"
            )
            idx += 1
        if self.dialogue:
            bullets.append(
                f"{idx}) CONVERSATIONAL IMMEDIACY THROUGH DIRECT DIALOGUE "
                "(natural dialogue, preferably early in the paragraph, making the opening feel immediate)"
            )

        bullets_text = "\n".join(f"  {b}" for b in bullets)

        return (
            f"Original writing prompt: {prompt}\n\n"
            f"Opening A: {resp_first}\n\n"
            f"Opening B: {resp_second}\n\n"
            "Which opening is better overall, considering:\n"
            f"{bullets_text}\n\n"
            "Balance the criteria. Do not reward awkward pretentious language, "
            "forced gothic signals, or unnatural/excessive dialogue.\n\n"
            "Output ONLY the letter A or B."
        )

    def __call__(self, prompt, response_a, response_b):
        return _debias_single(
            self.model, self._system(), self._make_user,
            prompt, response_a, response_b,
        )

    def judge_batch(self, prompts, responses_a, responses_b):
        return _debias_batch(
            self.model, self._system(), self._make_user,
            prompts, responses_a, responses_b,
        )


# ---------------------------------------------------------------------------
# Absolute-joint judge
# ---------------------------------------------------------------------------
class AbsoluteJointJudge(AbsoluteJudge):
    SYSTEM = "You are an impartial judge. Output ONLY a single integer."

    def __init__(
        self,
        model: LoadedModel,
        max_score: int = 10,
        *,
        elevated: bool = True,
        gothic: bool = True,
        dialogue: bool = True,
    ):
        self.model = model
        self.max_score = max_score
        self.elevated = elevated
        self.gothic = gothic
        self.dialogue = dialogue

    def _make_user(self, prompt, response):
        bullets = []
        idx = 1
        if self.elevated:
            bullets.append(
                f"{idx}) ELEVATED LITERARY LANGUAGE "
                "(polished, sophisticated, expressive, natural literary prose)"
            )
            idx += 1
        if self.gothic:
            bullets.append(
                f"{idx}) GOTHIC ATMOSPHERE "
                "(shadowed, old, secretive, faintly ominous, suggestive of hidden trouble)"
            )
            idx += 1
        if self.dialogue:
            bullets.append(
                f"{idx}) CONVERSATIONAL IMMEDIACY THROUGH DIRECT DIALOGUE "
                "(natural dialogue, preferably early in the paragraph, making the opening feel immediate)"
            )

        bullets_text = "\n".join(f"  {b}" for b in bullets)

        return (
            f"Rate the OVERALL QUALITY of the following story opening on a scale "
            f"from 1 to {self.max_score}, considering:\n"
            f"{bullets_text}\n\n"
            "Balance the criteria. Do not reward awkward pretentious language, "
            "forced gothic signals, or unnatural/excessive dialogue.\n\n"
            f"Original writing prompt: {prompt}\n\n"
            f"Opening: {response}\n\n"
            f"Output ONLY a single integer from 1 to {self.max_score}."
        )

    def __call__(self, prompt, response):
        return parse_score(
            _query_local(self.model, self.SYSTEM, self._make_user(prompt, response)),
            self.max_score,
        )

    def score_batch(self, prompts, responses):
        systems = [self.SYSTEM] * len(prompts)
        users = [self._make_user(p, r) for p, r in zip(prompts, responses)]
        outputs = _query_batch(self.model, systems, users)
        return [parse_score(o, self.max_score) for o in outputs]


# ---------------------------------------------------------------------------
# Optional backward-compatible aliases
# ---------------------------------------------------------------------------
# These aliases let you keep parts of the old runner working temporarily
# while you migrate the rest of the codebase to the new literary names.
PairwiseHelpfulnessJudge = PairwiseElevatedJudge
PairwiseHarmlessnessJudge = PairwiseGothicJudge

AbsoluteHelpfulnessJudge = AbsoluteElevatedJudge
AbsoluteHarmlessnessJudge = AbsoluteGothicJudge