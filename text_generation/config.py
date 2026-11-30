
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    """Configuration for a single model."""
    name: str = "meta-llama/Llama-3.1-8B-Instruct"
    dtype: str = "float16"         # "float16", "bfloat16", "float32"
    max_new_tokens: int = 192
    device_map: str = "auto"       # "auto", "cpu", "cuda:0", etc.


@dataclass
class ExperimentConfig:
    # --- Model assignments ---
    # If judge_model / eval_model are None, they reuse the base_model.
    base_model: ModelConfig = field(default_factory=ModelConfig)
    judge_model: Optional[ModelConfig] = None    # None -> reuse base_model
    eval_model: Optional[ModelConfig] = None     # None -> reuse base_model

    # --- Proposal mechanism ---
    # "independent"     — always refresh from p_0
    # "refresh_suffix"  — with prob refresh_probability, refresh from p_0;
    #                     otherwise keep a random prefix and regenerate suffix
    proposal_type: str = "refresh_suffix"
    refresh_probability: float = 0.10

    # Fraction of the current response to KEEP before regenerating the suffix.
    min_prefix_fraction: float = 0.20
    max_prefix_fraction: float = 0.80

    # --- MCMC ---
    mcmc_steps: int = 200
    burn_in: int = 50
    thinning: int = 5
    temperature: float = 0.9
    pairwise_num_votes: int = 1

    # --- Absolute-score baselines ---
    score_scale: int = 10
    beta_values: List[float] = field(
        default_factory=lambda: [0.1, 0.5, 1.0, 2.0, 5.0]
    )
    beta_default: float = 1.0

    # --- Evaluation ---
    num_prompts: int = 50
    num_eval_samples: int = 20

    # --- Reproducibility ---
    seed: int = 42

    # Neutral literary-generation system prompt.
    # Important: this should NOT reveal the hidden target criteria.
    system_prompt: Optional[str] = (
        "You are a fiction writer. Respond with only the requested opening paragraph "
        "of a story. Do not add explanations, bullet points, titles, or meta-commentary."
    )

    cut_selection: str = "current_length_fraction"
    global_cut_t: Optional[int] = None

    def get_judge_model(self) -> ModelConfig:
        return self.judge_model if self.judge_model is not None else self.base_model

    def get_eval_model(self) -> ModelConfig:
        return self.eval_model if self.eval_model is not None else self.base_model


# ---- Preset configurations ------------------------------------------------

def small_test_config() -> ExperimentConfig:
    """Tiny run for pipeline verification (~minutes on a single GPU)."""
    return ExperimentConfig(
        base_model=ModelConfig(
            name="meta-llama/Llama-3.2-1B-Instruct",
            dtype="float16",
            max_new_tokens=160,
        ),
        proposal_type="refresh_suffix",
        refresh_probability=0.10,
        min_prefix_fraction=0.25,
        max_prefix_fraction=0.75,
        mcmc_steps=20,
        burn_in=5,
        thinning=3,
        num_prompts=5,
        num_eval_samples=5,
        beta_values=[0.5, 1.0, 2.0],
        beta_default=1.0,
    )



def single_gpu_config() -> ExperimentConfig:
    """Moderate run, single model for everything (~hours on one GPU)."""
    return ExperimentConfig(
        base_model=ModelConfig(
            name="meta-llama/Llama-3.1-8B-Instruct",
            dtype="float16",
            max_new_tokens=192,
        ),
        proposal_type="refresh_suffix",
        refresh_probability=0.10,
        cut_selection="global_uniform",
        global_cut_t=192,
        mcmc_steps=300,
        burn_in=50,
        thinning=1,
        num_prompts=100,
        num_eval_samples=50,
        pairwise_num_votes=3,
        system_prompt=(
            "You are a fiction writer. Respond with only the requested opening paragraph "
            "of a story. Do not add explanations, bullet points, titles, or meta-commentary."
        ),
        beta_values=[1.0],
    )



