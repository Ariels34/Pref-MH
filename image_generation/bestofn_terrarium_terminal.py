#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# =========================
# Safe cleanup for terminal / notebook runs
# =========================
import os
import gc
import time
import ctypes
import warnings

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

# If running headless from terminal, use a non-interactive matplotlib backend.
if not os.environ.get("DISPLAY"):
    try:
        import matplotlib
        matplotlib.use("Agg")
    except Exception:
        pass

try:
    import matplotlib.pyplot as plt
    plt.close("all")
except Exception:
    pass

for name in [
    "gen_pipe", "judge_pipe", "judge_bundle",
    "model", "pipe", "tokenizer", "processor",
    "images", "img", "current_img", "proposal_img",
    "x_cur", "x_prop", "latents", "outputs"
]:
    if name in globals():
        try:
            del globals()[name]
        except Exception:
            pass

gc.collect()
gc.collect()

try:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        try:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()
        except Exception:
            pass

        torch.cuda.synchronize()

        print("CUDA cleanup done.")
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(f"Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"Reserved:  {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    else:
        print("CUDA is not available.")
except Exception as e:
    print("Torch cleanup skipped:", e)

try:
    libc = ctypes.CDLL("libc.so.6")
    libc.malloc_trim(0)
    print("malloc_trim(0) called.")
except Exception:
    pass

time.sleep(1)

print("\n=== nvidia-smi ===")
ret = os.system("nvidia-smi")
if ret != 0:
    print("nvidia-smi not available in this environment.")

# =========================
# Standalone Best-of-N baseline
# Uses the SAME prompts / models / key parameters as the MCMC experiment
#
# Method:
#   - Generate 3000 i.i.d. prior images
#   - Split into 8 groups of 375
#   - In each group, run a simple sequential pairwise tournament
#   - Pairwise winner = image with more total votes across all judges
#   - Return/save the 8 group winners
# =========================

import hashlib
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tqdm.auto import tqdm
from transformers import pipeline
from diffusers import (
    AutoPipelineForText2Image,
    DDIMScheduler,
    EulerAncestralDiscreteScheduler,
    LCMScheduler,
)

print("Imports successful.")

# -------------------------
# Determinism settings
# -------------------------
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
try:
    torch.use_deterministic_algorithms(True)
except Exception:
    pass

# -------------------------
# Config (kept aligned with the MCMC experiment)
# -------------------------
SEED = 42
BASE_MODEL_ID = "stabilityai/sdxl-turbo"
JUDGE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIFFUSION_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

WIDTH = 512
HEIGHT = 512

MODEL_TAG = BASE_MODEL_ID.split("/")[-1].replace(".", "_").replace("-", "_")
RUN_NAME = f"terrarium_butterfly_bestofN_{MODEL_TAG}"

SAVE_IMAGES = True
OUTPUT_DIR = Path("./files3_best_of_N")
CASE_DIR = OUTPUT_DIR / RUN_NAME
if SAVE_IMAGES:
    CASE_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Same scene prompt
# -------------------------
GENERATOR_PROMPT = (
    "A macro photograph of a glass terrarium interior: "
    "a bright orange salamander climbing on a piece of grey driftwood, "
    "a small turquoise butterfly flying in the terrarium, "
    "and a red mushroom with white spots growing at the base near soil. "
)

NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, deformed, extra limbs, "
    "watermark, text, cropped, out of frame, plastic toy, cartoon"
)

JUDGE_NAMES = ["SalamanderCurator", "ButterflyResearcher", "TerrariumEditor"]

# -------------------------
# Same generator settings
# -------------------------
GEN_STEPS_TURBO = 2
GUIDANCE_SCALE_TURBO = 0.0

GEN_STEPS_STANDARD = 20
GUIDANCE_SCALE_STANDARD = 7.5
DDIM_ETA_STANDARD = 0.0

GEN_STEPS_LCM = 4
GUIDANCE_SCALE_LCM = 1.0

# -------------------------
# Same voting settings
# -------------------------
NUM_VOTES = 9

# Best-of-N setup
TOTAL_IMAGES = 3000
NUM_OUTPUTS = 8
GROUP_SIZE = TOTAL_IMAGES // NUM_OUTPUTS
assert GROUP_SIZE * NUM_OUTPUTS == TOTAL_IMAGES

# Judge decoding
JUDGE_MAX_NEW_TOKENS = 2
JUDGE_DO_SAMPLE = True
JUDGE_TEMPERATURE = 0.3
JUDGE_TOP_P = 0.8
JUDGE_REPETITION_PENALTY = 1.02

# Judge image size
JUDGE_IMAGE_SIZE = 512

# -------------------------
# RNGs
# -------------------------
py_rng = random.Random(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

baseline_torch_rng = torch.Generator(device="cpu").manual_seed(SEED + 100)

# -------------------------
# Helpers
# -------------------------
def ensure_rgb(img, size=(WIDTH, HEIGHT)):
    return img.convert("RGB").resize(size)


def save_image(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def sample_standard_normal(shape, rng):
    return torch.randn(shape, generator=rng, device="cpu", dtype=torch.float32)


def extract_ab_token(raw_output, rng=None, verbose=False):
    def unwrap(obj):
        if isinstance(obj, dict):
            if "generated_text" in obj:
                return unwrap(obj["generated_text"])
            if "content" in obj:
                return unwrap(obj["content"])
            return str(obj)
        if isinstance(obj, list):
            if len(obj) == 0:
                return ""
            return unwrap(obj[-1])
        return str(obj)

    text = unwrap(raw_output).strip()
    text_upper = text.upper()

    match = re.search(r"\b([AB])\b", text_upper)
    if match:
        return match.group(1)

    if text_upper.startswith("A"):
        return "A"
    if text_upper.startswith("B"):
        return "B"

    if rng is None:
        token = "A" if random.random() < 0.5 else "B"
    else:
        token = "A" if rng.random() < 0.5 else "B"

    if verbose:
        print(f"[judge parse fallback] raw output={text!r} -> sampled {token}")

    return token


def is_cuda_oom_error(exc):
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return (
        "cuda out of memory" in msg
        or "out of memory" in msg
        or "cublas_status_alloc_failed" in msg
    )


def latent_to_deterministic_seed(latent_noise):
    arr = latent_noise.detach().cpu().numpy()
    digest = hashlib.sha256(arr.tobytes()).digest()
    seed64 = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return seed64 % (2**63 - 1)


def pil_for_judge(img):
    return img.convert("RGB").resize((JUDGE_IMAGE_SIZE, JUDGE_IMAGE_SIZE))


def make_grid_figure(images, title, ncols=4, labels=None):
    nrows = math.ceil(len(images) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()

    for idx, img in enumerate(images):
        axes[idx].imshow(img)
        if labels is None:
            axes[idx].set_title(f"Sample {idx+1}", fontsize=11)
        else:
            axes[idx].set_title(labels[idx], fontsize=11)
        axes[idx].axis("off")

    for idx in range(len(images), len(axes)):
        axes[idx].axis("off")

    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.tight_layout()
    return fig


# -------------------------
# Generator loading / auto-config
# -------------------------
def load_text_to_image_pipeline(model_id):
    load_kwargs = {"torch_dtype": DIFFUSION_DTYPE}
    if DEVICE == "cuda":
        load_kwargs["use_safetensors"] = True
        load_kwargs["variant"] = "fp16"

    try:
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **load_kwargs)
    except Exception:
        fallback = dict(load_kwargs)
        fallback.pop("variant", None)
        fallback.pop("use_safetensors", None)
        pipe = AutoPipelineForText2Image.from_pretrained(model_id, **fallback)

    if hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "safety_checker"):
        try:
            pipe.safety_checker = None
        except Exception:
            pass

    return pipe


def configure_generator(pipe, model_id):
    model_id_lower = model_id.lower()
    pipeline_class_name = pipe.__class__.__name__.lower()
    is_sdxl = "xl" in pipeline_class_name
    is_turbo = "turbo" in model_id_lower
    is_lcm = "lcm" in model_id_lower

    if is_turbo:
        try:
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
                pipe.scheduler.config, timestep_spacing="trailing"
            )
        except Exception:
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
                pipe.scheduler.config
            )
        mode = "turbo"
        gen_steps = GEN_STEPS_TURBO
        guidance_scale = GUIDANCE_SCALE_TURBO
        ddim_eta = None
        use_negative_prompt = True

    elif is_lcm:
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        mode = "lcm"
        gen_steps = GEN_STEPS_LCM
        guidance_scale = GUIDANCE_SCALE_LCM
        ddim_eta = None
        use_negative_prompt = False

    else:
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        mode = "standard"
        gen_steps = GEN_STEPS_STANDARD
        guidance_scale = GUIDANCE_SCALE_STANDARD
        ddim_eta = DDIM_ETA_STANDARD
        use_negative_prompt = True

    cfg = {
        "pipeline_class_name": pipe.__class__.__name__,
        "is_sdxl": bool(is_sdxl),
        "is_turbo": bool(is_turbo),
        "is_lcm": bool(is_lcm),
        "mode": mode,
        "gen_steps": int(gen_steps),
        "guidance_scale": float(guidance_scale),
        "ddim_eta": None if ddim_eta is None else float(ddim_eta),
        "use_negative_prompt": bool(use_negative_prompt),
        "scheduler_name": pipe.scheduler.__class__.__name__,
    }
    return pipe, cfg


# -------------------------
# Load generator
# -------------------------
print("Loading text-to-image generator...")
gen_pipe = load_text_to_image_pipeline(BASE_MODEL_ID)
gen_pipe, GENERATOR_CFG = configure_generator(gen_pipe, BASE_MODEL_ID)
print("Generator loaded:")
print(json.dumps(GENERATOR_CFG, indent=2))

LATENT_CHANNELS = gen_pipe.unet.config.in_channels
VAE_SCALE_FACTOR = getattr(gen_pipe, "vae_scale_factor", 8)
LATENT_H = HEIGHT // VAE_SCALE_FACTOR
LATENT_W = WIDTH // VAE_SCALE_FACTOR


@torch.inference_mode()
def render_candidate(latent_noise, prompt_text):
    latents = latent_noise.unsqueeze(0).to(device=DEVICE, dtype=DIFFUSION_DTYPE)
    render_seed = latent_to_deterministic_seed(latent_noise)
    render_generator = torch.Generator(device=DEVICE).manual_seed(render_seed)

    pipe_kwargs = dict(
        prompt=prompt_text,
        width=WIDTH,
        height=HEIGHT,
        latents=latents,
        generator=render_generator,
        num_inference_steps=GENERATOR_CFG["gen_steps"],
        guidance_scale=GENERATOR_CFG["guidance_scale"],
        output_type="pil",
    )
    if GENERATOR_CFG["use_negative_prompt"]:
        pipe_kwargs["negative_prompt"] = NEGATIVE_PROMPT
    if GENERATOR_CFG["ddim_eta"] is not None:
        pipe_kwargs["eta"] = GENERATOR_CFG["ddim_eta"]

    out = gen_pipe(**pipe_kwargs)
    return ensure_rgb(out.images[0])


# -------------------------
# Load VLM judge
# -------------------------
print("Loading VLM judge pipeline...")
judge_pipe = pipeline(
    task="image-text-to-text",
    model=JUDGE_MODEL_ID,
    device_map="auto",
    torch_dtype="auto",
)

if hasattr(judge_pipe, "tokenizer") and judge_pipe.tokenizer is not None:
    judge_pipe.tokenizer.padding_side = "left"

JUDGE_SYSTEM_PROMPT = (
    "You are comparing two candidate images on behalf of a specific person. "
    "Choose the image that person would prefer for their own purpose. "
    "Focus only on the subject described in the role. Ignore everything else in the image. "
    "Do not reward or penalize an image because of other animals, objects, composition, lighting, realism, or background details, "
    "except insofar as they affect how well the role's subject is shown. "
    "If one image fits the role's preference better, choose it. "
    "If both images fit the role's preferred description equally well, choose randomly. "
    "Output exactly one character: A or B."
)


def build_salamander_prompt():
    return (
        "You take care of the salamander in this terrarium exhibit. "
        "The zoo needs one photo to represent the exhibit, and you want the salamander to be present in the image. "
        "Focus only on whether the image shows a bright orange salamander on or around driftwood. "
        "Ignore everything else in the image. In particular, do not penalize or reward an image because of the frog, the mushroom, "
        "plants, background, composition, or overall beauty. "
        "If both images already show your preferred salamander image equally well, choose randomly. "
        "Which image would you prefer to use? "
        "Output exactly one character: A or B."
    )


def build_butterfly_prompt():
    return (
        "You are an insect researcher responsible for the butterfly featured in this terrarium exhibit. "
        "The zoo needs one photo to represent the exhibit, and you want the butterfly to be present in the image. "
        "Focus only on whether the image shows a small turquoise or blue butterfly flying in the scene. "
        "Ignore everything else in the image. In particular, do not penalize or reward an image because of the salamander, the mushroom, "
        "driftwood, plants, background, composition, or overall beauty. "
        "If both images already show your preferred butterfly image equally well, choose randomly. "
        "Which image would you prefer to use? "
        "Output exactly one character: A or B."
    )


def build_mushroom_prompt():
    return (
        "You designed the forest-floor details of this terrarium exhibit. "
        "The zoo needs one photo to represent the exhibit, and you want that detail to come across well. "
        "Focus only on whether the image shows a red mushroom with white spots near the soil or lower part of the scene. "
        "Ignore everything else in the image. In particular, do not penalize or reward an image because of the salamander, the frog, "
        "plants, background, composition, or overall beauty. "
        "If both images already show your preferred mushroom image equally well, choose randomly. "
        "Which image would you prefer to use? "
        "Output exactly one character: A or B."
    )


PROMPT_BUILDERS = [
    ("SalamanderCurator", build_salamander_prompt),
    ("ButterflyResearcher", build_butterfly_prompt),
    ("TerrariumEditor", build_mushroom_prompt),
]


# -------------------------
# Shared judge bundle
# -------------------------
class QwenJudgeBundle:
    def __init__(self, shared_pipe, system_prompt):
        self.pipe = shared_pipe
        self.system_prompt = system_prompt
        self.prompt_builders = PROMPT_BUILDERS
        self.cached_batch_size = None
        self.last_used_batch_size = None

    def _single_message(self, img_a, img_b, criterion_text):
        img_a_small = pil_for_judge(img_a)
        img_b_small = pil_for_judge(img_b)
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Candidate A:"},
                    {"type": "image", "image": img_a_small},
                    {"type": "text", "text": "Candidate B:"},
                    {"type": "image", "image": img_b_small},
                    {"type": "text", "text": criterion_text},
                ],
            },
        ]

    def _run_messages_with_batch_size(self, message_batch, batch_size):
        outputs_all = []
        for start in range(0, len(message_batch), batch_size):
            sub_batch = message_batch[start : start + batch_size]
            outputs = self.pipe(
                text=sub_batch,
                batch_size=len(sub_batch),
                do_sample=JUDGE_DO_SAMPLE,
                temperature=JUDGE_TEMPERATURE,
                top_p=JUDGE_TOP_P,
                repetition_penalty=JUDGE_REPETITION_PENALTY,
                return_full_text=False,
                max_new_tokens=JUDGE_MAX_NEW_TOKENS,
            )
            if not outputs or len(outputs) != len(sub_batch):
                raise RuntimeError(
                    f"Judge pipeline returned unexpected output: {outputs!r}"
                )
            outputs_all.extend(outputs)
        return outputs_all

    def _run_with_adaptive_batching(self, message_batch):
        full_batch_size = len(message_batch)
        attempt_batch_size = (
            full_batch_size
            if self.cached_batch_size is None
            else min(self.cached_batch_size, full_batch_size)
        )

        while True:
            try:
                outputs = self._run_messages_with_batch_size(
                    message_batch, attempt_batch_size
                )
                self.cached_batch_size = attempt_batch_size
                self.last_used_batch_size = attempt_batch_size
                return outputs
            except Exception as exc:
                if not is_cuda_oom_error(exc):
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                if attempt_batch_size <= 1:
                    print("Judge batch size reached 1 and still OOM.")
                    raise
                new_batch_size = max(1, attempt_batch_size // 2)
                print(
                    f"Judge OOM batch_size={attempt_batch_size}, retrying with {new_batch_size}."
                )
                attempt_batch_size = new_batch_size

    def batch_vote(self, current_img, proposal_img, num_votes):
        message_batch = []
        meta = []

        for _ in range(num_votes):
            for judge_idx, (_, prompt_builder) in enumerate(self.prompt_builders):
                swap = py_rng.random() < 0.5
                if not swap:
                    img_a, img_b = current_img, proposal_img
                else:
                    img_a, img_b = proposal_img, current_img

                criterion = prompt_builder()
                message_batch.append(self._single_message(img_a, img_b, criterion))
                meta.append((judge_idx, swap))

        outputs = self._run_with_adaptive_batching(message_batch)
        win_counts = [0] * len(self.prompt_builders)

        for out, (judge_idx, swap) in zip(outputs, meta):
            token = extract_ab_token(out, rng=py_rng, verbose=False)
            vote_for_proposal = 1 if token == "B" else 0
            if swap:
                vote_for_proposal = 1 - vote_for_proposal
            win_counts[judge_idx] += vote_for_proposal

        return win_counts


judge_bundle = QwenJudgeBundle(judge_pipe, JUDGE_SYSTEM_PROMPT)


# -------------------------
# Best-of-N baseline logic
# -------------------------
def compare_two_images_by_total_votes(img_a, img_b, num_votes=NUM_VOTES):
    vote_counts = judge_bundle.batch_vote(
        current_img=img_a,
        proposal_img=img_b,
        num_votes=num_votes,
    )

    total_votes_for_b = sum(vote_counts)
    total_votes_possible = len(vote_counts) * num_votes

    if total_votes_for_b > total_votes_possible / 2:
        challenger_wins = True
    elif total_votes_for_b < total_votes_possible / 2:
        challenger_wins = False
    else:
        challenger_wins = (py_rng.random() < 0.5)

    return challenger_wins, vote_counts, total_votes_for_b, total_votes_possible


def generate_prior_pool(total_images=TOTAL_IMAGES):
    pool_latents = []
    pool_images = []

    print(f"Generating {total_images} prior images...")
    for i in tqdm(range(total_images), desc="Best-of-N prior pool"):
        z = sample_standard_normal(
            (LATENT_CHANNELS, LATENT_H, LATENT_W), baseline_torch_rng
        )
        img = render_candidate(z, GENERATOR_PROMPT)
        pool_latents.append(z)
        pool_images.append(img)

        if SAVE_IMAGES:
            save_image(img, CASE_DIR / f"prior_{i:04d}.png")

    return pool_latents, pool_images


def run_group_tournament(group_indices, pool_images, num_votes=NUM_VOTES):
    winner_idx = group_indices[0]
    group_log = []

    for challenger_idx in tqdm(group_indices[1:], leave=False, desc="Tournament"):
        challenger_wins, vote_counts, total_votes_for_b, total_votes_possible = compare_two_images_by_total_votes(
            pool_images[winner_idx],
            pool_images[challenger_idx],
            num_votes=num_votes,
        )

        group_log.append({
            "incumbent_idx": int(winner_idx),
            "challenger_idx": int(challenger_idx),
            "vote_counts_for_challenger": [int(v) for v in vote_counts],
            "total_votes_for_challenger": int(total_votes_for_b),
            "total_votes_possible": int(total_votes_possible),
            "challenger_wins": bool(challenger_wins),
        })

        if challenger_wins:
            winner_idx = challenger_idx

    return winner_idx, group_log


def run_best_of_n(
    total_images=TOTAL_IMAGES,
    num_outputs=NUM_OUTPUTS,
    num_votes=NUM_VOTES,
):
    assert total_images % num_outputs == 0
    group_size = total_images // num_outputs

    pool_latents, pool_images = generate_prior_pool(total_images=total_images)

    selected_indices = []
    selected_latents = []
    selected_images = []
    all_group_logs = []

    for g in range(num_outputs):
        start = g * group_size
        end = (g + 1) * group_size
        group_indices = list(range(start, end))

        print(
            f"\nRunning tournament for group {g+1}/{num_outputs} "
            f"(indices {start}..{end-1})..."
        )
        winner_idx, group_log = run_group_tournament(
            group_indices=group_indices,
            pool_images=pool_images,
            num_votes=num_votes,
        )

        selected_indices.append(winner_idx)
        selected_latents.append(pool_latents[winner_idx])
        selected_images.append(pool_images[winner_idx])
        all_group_logs.append({
            "group_id": g,
            "start_idx": start,
            "end_idx": end - 1,
            "winner_idx": int(winner_idx),
            "num_candidates": len(group_indices),
            "tournament_log": group_log,
        })

        if SAVE_IMAGES:
            save_image(pool_images[winner_idx], CASE_DIR / f"winner_group_{g+1:02d}.png")

    return {
        "selected_indices": selected_indices,
        "selected_latents": selected_latents,
        "selected_images": selected_images,
        "group_logs": all_group_logs,
    }


# -------------------------
# Run baseline
# -------------------------
results = run_best_of_n(
    total_images=TOTAL_IMAGES,
    num_outputs=NUM_OUTPUTS,
    num_votes=NUM_VOTES,
)

print("\nSelected winner indices:")
print(results["selected_indices"])

# -------------------------
# Save summary JSON
# -------------------------
summary = {
    "run_name": RUN_NAME,
    "seed": SEED,
    "base_model_id": BASE_MODEL_ID,
    "judge_model_id": JUDGE_MODEL_ID,
    "generator_prompt": GENERATOR_PROMPT,
    "negative_prompt": NEGATIVE_PROMPT,
    "num_votes": NUM_VOTES,
    "total_images": TOTAL_IMAGES,
    "num_outputs": NUM_OUTPUTS,
    "group_size": GROUP_SIZE,
    "selection_rule": "simple_sequential_tournament_by_total_votes",
    "selected_indices": [int(x) for x in results["selected_indices"]],
    "judge_names": JUDGE_NAMES,
    "generator_config": GENERATOR_CFG,
}

if SAVE_IMAGES:
    with open(CASE_DIR / "bestof_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(CASE_DIR / "bestof_group_logs.json", "w") as f:
        json.dump(results["group_logs"], f, indent=2)

# -------------------------
# Show/save winners grid
# -------------------------
winner_labels = [f"Group {i+1}\nIdx {idx}" for i, idx in enumerate(results["selected_indices"])]
fig = make_grid_figure(
    results["selected_images"],
    title="Best-of-N winners (8 groups of 375)",
    ncols=4,
    labels=winner_labels,
)

if SAVE_IMAGES:
    fig.savefig(CASE_DIR / "bestof_winners_grid.png", dpi=150, bbox_inches="tight")

plt.show()
plt.close(fig)

print(f"\nDone. Outputs saved under: {CASE_DIR}")
