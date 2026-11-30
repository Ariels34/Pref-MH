from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for a single model."""
    name: str = "meta-llama/Llama-3.1-8B-Instruct"
    dtype: str = "float16"         # "float16", "bfloat16", "float32"
    max_new_tokens: int = 192
    device_map: str = "auto"       # "auto", "cpu", "cuda:0", etc.


@dataclass
class ExperimentConfig:
    """
    Settings of the multi-condition text-generation experiment (Section 4.2 and
    Appendix C.2 of the paper). The defaults below are exactly the settings used
    for the reported results; run_experiment.py uses them as-is.
    """

    # --- Model assignments ---
    # The same Llama model is the base distribution p_0, the judge, and the
    # held-out evaluator (with distinct prompts for the three roles).
    # If judge_model / eval_model are None, they reuse the base_model.
    base_model: ModelConfig = field(default_factory=ModelConfig)
    judge_model: Optional[ModelConfig] = None    # None -> reuse base_model
    eval_model: Optional[ModelConfig] = None     # None -> reuse base_model

    # --- Proposal mechanism ---
    # With probability refresh_probability, draw a fresh opening from p_0.
    # Otherwise sample a cut point k uniformly from {0, ..., global_cut_t}
    # (independent of the current length), keep the prefix before k, and
    # regenerate the suffix. A cut beyond the end of the current text is a no-op.
    proposal_type: str = "refresh_suffix"
    refresh_probability: float = 0.10
    cut_selection: str = "global_uniform"
    global_cut_t: int = 192

    # --- MCMC ---
    mcmc_steps: int = 300
    burn_in: int = 50
    thinning: int = 1
    temperature: float = 0.9
    pairwise_num_votes: int = 3     # N, judge queries per proposal and property

    # --- Pointwise-MH baselines ---
    score_scale: int = 10           # judge rates 1..score_scale, divided by 10
    beta_default: float = 1.0       # alpha = min(1, exp(beta * sum_i (s_i(x') - s_i(x))))

    # --- Evaluation ---
    num_prompts: int = 50           # all scenario prompts in prompts.py
    num_eval_samples: int = 50      # final states kept per chain (after burn-in)

    # --- Reproducibility ---
    seed: int = 42

    # Neutral literary-generation system prompt.
    # Important: this should NOT reveal the hidden target criteria.
    system_prompt: Optional[str] = (
        "You are a fiction writer. Respond with only the requested opening paragraph "
        "of a story. Do not add explanations, bullet points, titles, or meta-commentary."
    )

    def get_judge_model(self) -> ModelConfig:
        return self.judge_model if self.judge_model is not None else self.base_model

    def get_eval_model(self) -> ModelConfig:
        return self.eval_model if self.eval_model is not None else self.base_model
