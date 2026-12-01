"""
Objective evaluation of terrarium images across sampling methods.

Answers, with confidence intervals and significance tests:
  * what fraction of images contain each element (salamander / butterfly / mushroom)
  * what fraction contain all three simultaneously
  * whether image quality (prompt alignment, aesthetics) is preserved
  * whether the MCMC arms collapsed to a few modes

WHY THIS EVALUATOR
------------------
Element presence is scored with OWLv2 (open-vocabulary detection) plus CLIP
ViT-L/14 for colour-attribute verification. Deliberately NOT Qwen3-VL: that is
the model the MH chains optimised against, so scoring with it would measure how
well each method exploited its own reward, not whether the images are actually
better. OWLv2 and CLIP are architecturally unrelated to the judge and fully
deterministic, so the numbers are reproducible and not prompt-sensitive.

TWO ESTIMATORS PER ARM
----------------------
MCMC chains write one file per step, but a rejected step re-writes the previous
image. The pref-MH run, for example, has 3000 files but only ~285 distinct
images. Both views are reported:

  run     — average over all T steps, i.e. duplicates counted as many times as
            they occur. This is the ergodic average and is the correct estimate
            of E_pi[f] under the chain's stationary distribution. Its confidence
            interval uses batch means, because consecutive steps are correlated
            and a naive binomial interval would be far too narrow.
  unique  — average over distinct images only. A descriptive statistic about the
            set the chain explored, not an estimate of E_pi[f]. Its interval is
            Wilson and is labelled descriptive throughout.

For i.i.d. arms (base, best-of-N) the two coincide.

The model pass caches raw continuous scores keyed by image content hash, so
re-running the analysis, sweeping the detection threshold, or changing the
attribute accept-sets costs no GPU time.

Usage
-----
    python evaluate_terrarium_images.py --root /path/to/runs
    python evaluate_terrarium_images.py --analysis-only        # from cache
    python evaluate_terrarium_images.py --limit 40             # smoke test

Requires: torch, transformers>=4.35, pillow, numpy, scipy, matplotlib, tqdm.
Optional: huggingface_hub (for the aesthetic head weights).
"""

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm.auto import tqdm

# ==============================================================================
# CONFIG — arm folders are relative to --root. The defaults are the output
# folders the generation scripts write when run from this directory.
# ==============================================================================

GENERATOR_PROMPT = (
    "A macro photograph of a glass terrarium interior: "
    "a bright orange salamander climbing on a piece of grey driftwood, "
    "a small turquoise butterfly flying in the terrarium, "
    "and a red mushroom with white spots growing at the base near soil. "
)

OWLV2_MODEL_ID = "google/owlv2-base-patch16-ensemble"
CLIP_MODEL_ID = "openai/clip-vit-large-patch14"

# Independent second rater. Deliberately not Qwen-family: Qwen3-VL is the judge
# the chains optimised against, and a different lineage makes the independence
# claim defensible rather than merely nominal.
VLM_MODEL_ID = "google/gemma-3-12b-it"

# Aesthetic head (LAION improved-aesthetic-predictor v2, linear MSE on ViT-L/14).
# Pretrained and publicly released -- nothing here is trained by this project.
# This is the predictor LAION used to build LAION-Aesthetics, hence its ubiquity
# in diffusion papers, but it is a small MLP over CLIP ViT-L/14 embeddings.
AESTHETIC_SOURCES = [
    ("camenduru/improved-aesthetic-predictor", "sac+logos+ava1-l14-linearMSE.pth"),
    ("trl-lib/ddpo-aesthetic-predictor", "aesthetic-model.pth"),
]

# Second, more modern aesthetic model: discus0434/aesthetic-predictor-v2-5.
# SigLIP-so400m backbone, predicts 1-10 directly, better calibrated than v2.
# Different backbone from the v2 head, so the two are a real cross-check.
#   pip install aesthetic-predictor-v2-5
AESTHETIC_V25_PACKAGE = "aesthetic_predictor_v2_5"


@dataclass
class Arm:
    """One sampling method to evaluate."""
    name: str
    label: str
    subdir: str
    glob: str
    kind: str  # "chain" (ordered, duplicates meaningful) or "iid"
    color: str
    enabled: bool = True


# Fixed colour order, never cycled or reassigned by rank.
# Palette validated for lightness band, chroma floor, protan/deutan/tritan
# separation (worst dE 16.7, target >=12) and >=3:1 contrast on a light surface.
ARMS = [
    Arm("base", "Base model", "files3_best_of_N/terrarium_butterfly_bestofN_sdxl_turbo",
        "prior_*.png", "iid", "#0072B2"),
    Arm("pointwise_mh", "Pointwise-MH",
        "files_pointwise/terrarium_butterfly_pointwise_mh_sdxl_turbo_joint",
        "state_step_*.png", "chain", "#D55E00"),
    Arm("pref_mh", "Pref-MH", "files/terrarium_butterfly_pref_mcmc_sdxl_turbo_joint",
        "state_step_*.png", "chain", "#009E73"),
    Arm("best_of_n", "Best-of-N", "files3_best_of_N/terrarium_butterfly_bestofN_sdxl_turbo",
        "winner_group_*.png", "iid", "#C26A9B", enabled=False),
]


@dataclass
class Element:
    """One required scene element, with detector queries and attribute captions."""
    name: str
    label: str
    color: str
    # Colourless queries: presence is decided by shape/identity only, so the
    # loose criterion cannot be contaminated by the colour test.
    detect_queries: list
    # Mutually exclusive captions scored by CLIP on the detected crop.
    attr_captions: list
    attr_accept: list  # indices into attr_captions that satisfy the target
    # Yes/no questions for the VLM rater, mirroring the loose/strict split.
    vlm_loose_q: str = ""
    vlm_strict_q: str = ""


ELEMENTS = [
    Element(
        "salamander", "Orange salamander", "#DE6B08",
        ["a photo of a salamander", "a photo of a newt", "a salamander on a branch"],
        ["an orange salamander", "a brown salamander", "a black salamander",
         "a yellow salamander", "a green salamander", "a grey salamander"],
        [0],
        vlm_loose_q="Does this image contain a salamander or newt, of any colour?",
        vlm_strict_q="Does this image contain a clearly bright orange salamander?",
    ),
    Element(
        "butterfly", "Turquoise butterfly", "#009E9E",
        ["a photo of a butterfly", "a butterfly with open wings"],
        ["a turquoise butterfly", "a blue butterfly", "an orange butterfly",
         "a yellow butterfly", "a white butterfly", "a black butterfly",
         "a brown butterfly", "a red butterfly"],
        [0, 1],
        vlm_loose_q="Does this image contain a butterfly, of any colour?",
        vlm_strict_q="Does this image contain a clearly turquoise or blue butterfly?",
    ),
    Element(
        "mushroom", "Red mushroom w/ white spots", "#C81E4A",
        ["a photo of a mushroom", "a photo of a toadstool", "a mushroom growing on soil"],
        ["a red mushroom with white spots", "a plain red mushroom with no spots",
         "a brown mushroom", "a white mushroom", "a yellow mushroom", "an orange mushroom"],
        [0],
        vlm_loose_q="Does this image contain a mushroom or toadstool, of any colour?",
        vlm_strict_q=("Does this image contain a red mushroom that has white spots "
                      "on its cap?"),
    ),
]

# Each rater produces a continuous score per element, so the loose/strict split
# and the threshold sweep work identically for both. Only the natural operating
# point and sensible sweep range differ: OWLv2 emits a sigmoid detection score,
# the VLM emits P(Yes).
RATERS = {
    "detector": {"default_tau": 0.10,
                 "grid": [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30],
                 "label": "OWLv2 + CLIP"},
    "vlm": {"default_tau": 0.50,
            "grid": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
            "label": "Gemma-3 VLM"},
}

DEFAULT_THRESHOLD = 0.10
THRESHOLD_GRID = RATERS["detector"]["grid"]
BOX_PAD_FRAC = 0.15  # expand detected box before cropping for the attribute test
N_BATCHES_BATCHMEANS = 30

INK = "#1f2328"
INK_MUTED = "#6b7280"
GRID = "#e5e7eb"


# ==============================================================================
# Indexing and deduplication
# ==============================================================================

def _step_key(path: Path):
    m = re.search(r"(\d+)(?=\.[A-Za-z]+$)", path.name)
    return (int(m.group(1)) if m else 0, path.name)


def index_arm(arm: Arm, root: Path, limit=None):
    """Order files, hash pixels, and group identical images.

    Returns (sequence, unique_paths, unique_hashes) where sequence[t] is the
    index into unique_paths of the image occupying step t.
    """
    directory = root / arm.subdir
    if not directory.is_dir():
        raise FileNotFoundError(f"[{arm.name}] directory not found: {directory}")

    paths = sorted(directory.glob(arm.glob), key=_step_key)
    if not paths:
        raise FileNotFoundError(f"[{arm.name}] no files matching {arm.glob!r} in {directory}")
    if limit:
        paths = paths[:limit]

    hash_to_idx, unique_paths, unique_hashes, sequence = {}, [], [], []
    bar = tqdm(paths, desc=f"  hashing {arm.name}", unit="img", smoothing=0.05,
               bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} imgs "
                          "[{elapsed}<{remaining}, {rate_fmt}]")
    for p in bar:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"))
        # Hash decoded pixels, not file bytes, so PNG encoder differences
        # can never split what is really the same image.
        h = hashlib.sha256(arr.tobytes()).hexdigest()
        if h not in hash_to_idx:
            hash_to_idx[h] = len(unique_paths)
            unique_paths.append(p)
            unique_hashes.append(h)
        sequence.append(hash_to_idx[h])

    return np.asarray(sequence, dtype=np.int32), unique_paths, unique_hashes


def apply_burn_in(sequence, unique_paths, unique_hashes, frac):
    """Drop the first `frac` of steps and re-index so the unique set matches."""
    seq = sequence[int(round(len(sequence) * frac)):]
    used = np.unique(seq)
    remap = {old: new for new, old in enumerate(used)}
    new_seq = np.fromiter((remap[s] for s in seq), dtype=np.int32, count=len(seq))
    return new_seq, [unique_paths[i] for i in used], [unique_hashes[i] for i in used]


# ==============================================================================
# Scoring models
# ==============================================================================

class AestheticMLP(nn.Module):
    """LAION improved-aesthetic-predictor v2 head over normalised ViT-L/14 embeddings."""

    def __init__(self, input_size=768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024), nn.Dropout(0.2),
            nn.Linear(1024, 128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.layers(x)


def load_aesthetic_head(device):
    """Return the aesthetic head, or None if the weights cannot be fetched."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("  ! huggingface_hub missing; skipping aesthetic score.")
        return None

    for repo_id, filename in AESTHETIC_SOURCES:
        try:
            path = hf_hub_download(repo_id=repo_id, filename=filename)
            state = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(state, dict) or "layers.0.weight" not in state:
                state = getattr(state, "state_dict", lambda: state)()
            head = AestheticMLP()
            head.load_state_dict(state)
            head.to(device).eval()
            print(f"  aesthetic head: {repo_id}/{filename}")
            return head
        except Exception as exc:
            print(f"  ! aesthetic head unavailable from {repo_id}: {exc}")
    print("  ! all aesthetic sources failed; skipping aesthetic score.")
    return None


MIN_TORCH_FOR_VLM = (2, 6)


def torch_version_tuple():
    parts = torch.__version__.split("+")[0].split(".")
    out = []
    for p in parts[:2]:
        digits = "".join(c for c in p if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


TORCH_COMPANIONS = ("torchvision", "torchaudio")


def check_torch_companions():
    """Catch torch/torchvision/torchaudio version mismatches up front.

    transformers imports torchvision (vision models) and torchaudio (RNNT loss)
    at module import time. Each ships compiled ops linked against a specific
    torch build, so upgrading torch alone leaves them broken -- and the failure
    surfaces far from the cause, as an opaque "Could not import module
    'CLIPModel'" or an undefined-symbol OSError. Report ALL broken companions
    at once: fixing them one at a time costs a full round trip each.

    A companion that is simply absent is fine and is not reported.
    """
    import importlib

    broken = []
    for mod in TORCH_COMPANIONS:
        try:
            importlib.import_module(mod)
        except ModuleNotFoundError:
            continue  # not installed -- harmless
        except Exception as exc:
            try:
                from importlib.metadata import version
                ver = version(mod)
            except Exception:
                ver = "unknown"
            broken.append((mod, ver, exc))

    if not broken:
        return

    detail = "\n".join(
        f"  - {mod} ({ver}): {type(exc).__name__}: {str(exc)[:110]}"
        for mod, ver, exc in broken)
    sys.exit(
        f"\n{len(broken)} package(s) are incompatible with torch "
        f"{torch.__version__}:\n{detail}\n\n"
        "Reinstall torch and ALL its companions in a single command, so pip "
        "resolves a matching set:\n"
        "    pip install -U torch torchvision torchaudio \\\n"
        "        --index-url https://download.pytorch.org/whl/cu124   "
        "# match your CUDA\n\n"
        "Upgrading torch on its own is what breaks them.\n"
        "Compatible sets: torch 2.6/tv 0.21/ta 2.6, 2.7/0.22/2.7, 2.8/0.23/2.8\n"
    )


def check_vlm_environment():
    """Fail fast, before loading ~24GB of weights, if the VLM cannot run here.

    Gemma-3 builds its image attention mask with or_mask_function/
    and_mask_function, which transformers rejects on torch<2.6.
    """
    if torch_version_tuple() < MIN_TORCH_FOR_VLM:
        sys.exit(
            f"\nThe VLM rater needs torch>={'.'.join(map(str, MIN_TORCH_FOR_VLM))} "
            f"but this environment has torch {torch.__version__}.\n"
            "Gemma-3's vision attention mask is unsupported on older torch.\n\n"
            "Fix with:\n"
            "    pip install -U 'torch>=2.6'\n"
            "    # append --index-url https://download.pytorch.org/whl/cu121 "
            "(or cu124) to match your CUDA build\n\n"
            "Or skip the VLM for now:\n"
            "    --raters detector\n"
        )


def gc_cuda():
    """Release a scorer's weights before loading the next one."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _clip_features_to_tensor(out):
    """Normalise the return of CLIPModel.get_{text,image}_features across versions.

    transformers <5 returns the projected embedding as a plain tensor.
    transformers >=5 returns a BaseModelOutputWithPooling whose `last_hidden_state`
    is the raw tower output (1024-d for the ViT-L/14 vision tower) but whose
    `pooler_output` is ALREADY projected into the shared 768-d space. So take
    pooler_output as-is; re-applying text_projection/visual_projection would
    double-project (and, because text_projection is 768->768, would do so without
    raising -- a silent corruption).
    """
    if torch.is_tensor(out):
        return out
    pooled = getattr(out, "pooler_output", None)
    if pooled is None:
        raise TypeError(
            f"Unexpected CLIP feature output {type(out).__name__} with no pooler_output.")
    return pooled


class Scorer:
    """Runs OWLv2 detection, CLIP embeddings/attributes, and the aesthetic head."""

    def __init__(self, device, batch_size=16):
        from transformers import (
            CLIPModel, CLIPProcessor, Owlv2ForObjectDetection, Owlv2Processor,
        )
        self.device = device
        self.batch_size = batch_size
        self.dtype = torch.float16 if device == "cuda" else torch.float32

        print(f"Loading detector {OWLV2_MODEL_ID} ...")
        self.owl_proc = Owlv2Processor.from_pretrained(OWLV2_MODEL_ID)
        self.owl = Owlv2ForObjectDetection.from_pretrained(
            OWLV2_MODEL_ID, torch_dtype=self.dtype).to(device).eval()

        print(f"Loading CLIP {CLIP_MODEL_ID} ...")
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
        self.clip = CLIPModel.from_pretrained(
            CLIP_MODEL_ID, torch_dtype=self.dtype).to(device).eval()

        self.aesthetic = load_aesthetic_head(device)

        # Flat detector query list; remember which element each query belongs to.
        self.det_queries, self.det_owner = [], []
        for ei, el in enumerate(ELEMENTS):
            for q in el.detect_queries:
                self.det_queries.append(q)
                self.det_owner.append(ei)
        self.det_owner = np.asarray(self.det_owner)

        self._text_cache = {}
        self.prompt_emb = self._text_embed([GENERATOR_PROMPT])[0]
        self.attr_embs = [self._text_embed(el.attr_captions) for el in ELEMENTS]
        self._check_embedding_dims()

    def _check_embedding_dims(self):
        """Fail fast if CLIP returns unprojected features (see _text_embed)."""
        text_dim = self.prompt_emb.shape[-1]
        image_dim = self._clip_image_embed([Image.new("RGB", (64, 64))]).shape[-1]
        if image_dim != text_dim:
            raise RuntimeError(
                f"CLIP image ({image_dim}-d) and text ({text_dim}-d) embeddings live in "
                "different spaces; CLIPScore would be meaningless.")
        if self.aesthetic is not None:
            expected = self.aesthetic.layers[0].in_features
            if text_dim != expected:
                raise RuntimeError(
                    f"Aesthetic head expects {expected}-d input but CLIP produced "
                    f"{text_dim}-d.")
        print(f"  CLIP embedding dim: {text_dim}")

    @torch.no_grad()
    def _text_embed(self, texts):
        key = tuple(texts)
        if key not in self._text_cache:
            inputs = self.clip_proc(text=list(texts), return_tensors="pt",
                                    padding=True, truncation=True).to(self.device)
            out = self.clip.get_text_features(**inputs)
            emb = _clip_features_to_tensor(out).float()
            self._text_cache[key] = torch.nn.functional.normalize(emb, dim=-1)
        return self._text_cache[key]

    @torch.no_grad()
    def _detect(self, images):
        """Per-image, per-element max detection score and best box (xyxy pixels)."""
        n_img = len(images)
        # OWLv2 pads to square before resizing, and returns boxes normalised to
        # that padded canvas. For square inputs padding is a no-op, so boxes map
        # straight onto the original pixels. Non-square input would need the
        # padded extent instead, so refuse it rather than crop the wrong region.
        for im in images:
            if im.size[0] != im.size[1]:
                raise ValueError(
                    f"Non-square image {im.size}; box rescaling assumes square input.")
        inputs = self.owl_proc(text=[self.det_queries] * n_img, images=images,
                               return_tensors="pt", padding=True)
        inputs = {k: (v.to(self.device, self.dtype) if v.is_floating_point()
                      else v.to(self.device)) for k, v in inputs.items()}
        out = self.owl(**inputs)

        # Read raw head outputs instead of the post-processing helper, whose
        # name and signature have churned across transformers releases.
        scores = torch.sigmoid(out.logits.float())      # (B, patches, queries)
        boxes = out.pred_boxes.float()                  # (B, patches, 4) cxcywh, normalised

        best_scores = np.zeros((n_img, len(ELEMENTS)), dtype=np.float32)
        best_boxes = np.zeros((n_img, len(ELEMENTS), 4), dtype=np.float32)

        for ei in range(len(ELEMENTS)):
            cols = np.flatnonzero(self.det_owner == ei)
            sub = scores[:, :, cols]                    # (B, patches, n_queries_for_element)
            flat = sub.reshape(n_img, -1)
            best_flat = flat.argmax(dim=1)
            patch_idx = torch.div(best_flat, len(cols), rounding_mode="floor")
            best_scores[:, ei] = flat.gather(1, best_flat[:, None]).squeeze(1).cpu().numpy()

            chosen = boxes[torch.arange(n_img, device=boxes.device), patch_idx]
            cx, cy, bw, bh = chosen.unbind(-1)
            xyxy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)
            for i, im in enumerate(images):
                w, h = im.size
                best_boxes[i, ei] = (xyxy[i] * torch.tensor(
                    [w, h, w, h], device=xyxy.device)).cpu().numpy()

        return best_scores, best_boxes

    @staticmethod
    def _crop(image, box, pad_frac=BOX_PAD_FRAC, min_size=24):
        w, h = image.size
        x0, y0, x1, y1 = box
        bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        x0, x1 = x0 - pad_frac * bw, x1 + pad_frac * bw
        y0, y1 = y0 - pad_frac * bh, y1 + pad_frac * bh
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(math.ceil(x1))), min(h, int(math.ceil(y1)))
        if x1 - x0 < min_size:
            cx = (x0 + x1) // 2
            x0, x1 = max(0, cx - min_size // 2), min(w, cx + min_size // 2)
        if y1 - y0 < min_size:
            cy = (y0 + y1) // 2
            y0, y1 = max(0, cy - min_size // 2), min(h, cy + min_size // 2)
        if x1 <= x0 or y1 <= y0:
            return image
        return image.crop((x0, y0, x1, y1))

    @torch.no_grad()
    def _clip_image_embed(self, images):
        inputs = self.clip_proc(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, self.dtype)
        out = self.clip.get_image_features(pixel_values=pixel_values)
        emb = _clip_features_to_tensor(out).float()
        return torch.nn.functional.normalize(emb, dim=-1)

    @torch.no_grad()
    def score_batch(self, images):
        """Score a list of PIL images. Returns a list of per-image dicts."""
        n_img = len(images)
        det_scores, det_boxes = self._detect(images)

        full_emb = self._clip_image_embed(images)
        clipscore = (2.5 * (full_emb @ self.prompt_emb).clamp(min=0)).cpu().numpy()

        if self.aesthetic is not None:
            aesthetic = self.aesthetic(full_emb.to(next(self.aesthetic.parameters()).dtype))
            aesthetic = aesthetic.squeeze(-1).float().cpu().numpy()
        else:
            aesthetic = np.full(n_img, np.nan, dtype=np.float32)

        # Attribute probabilities on the best crop for each element.
        attr_probs = [np.zeros((n_img, len(el.attr_captions)), dtype=np.float32)
                      for el in ELEMENTS]
        for ei, el in enumerate(ELEMENTS):
            crops = [self._crop(images[i], det_boxes[i, ei]) for i in range(n_img)]
            crop_emb = self._clip_image_embed(crops)
            logits = 100.0 * crop_emb @ self.attr_embs[ei].T
            attr_probs[ei] = logits.softmax(dim=-1).cpu().numpy()

        results = []
        for i in range(n_img):
            rec = {
                "clipscore": float(clipscore[i]),
                "aesthetic": float(aesthetic[i]),
                "embedding": full_emb[i].cpu().numpy().astype(np.float32),
            }
            for ei, el in enumerate(ELEMENTS):
                rec[f"det_{el.name}"] = float(det_scores[i, ei])
                rec[f"box_{el.name}"] = det_boxes[i, ei].tolist()
                rec[f"attr_{el.name}"] = attr_probs[ei][i].tolist()
                rec[f"attrok_{el.name}"] = bool(
                    int(np.argmax(attr_probs[ei][i])) in el.attr_accept)
            results.append(rec)
        return results


def aesthetic_v25_available():
    import importlib.util
    return importlib.util.find_spec(AESTHETIC_V25_PACKAGE) is not None


class AestheticV25Scorer:
    """aesthetic-predictor-v2-5 (SigLIP-so400m), scoring images 1-10.

    Complements the LAION v2 head rather than replacing it: v2 rides on CLIP
    ViT-L/14 and v2.5 on SigLIP, so agreement between them is informative.
    """

    def __init__(self, device, batch_size=16):
        from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip
        self.device = device
        self.batch_size = batch_size
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        print("Loading aesthetic-predictor-v2-5 (SigLIP-so400m) ...")
        self.model, self.preprocessor = convert_v2_5_from_siglip(
            low_cpu_mem_usage=True, trust_remote_code=True)
        self.model = self.model.to(device=device, dtype=self.dtype).eval()

    @torch.no_grad()
    def score_batch(self, images):
        rgb = [im.convert("RGB") for im in images]
        px = self.preprocessor(images=rgb, return_tensors="pt").pixel_values
        px = px.to(device=self.device, dtype=self.dtype)
        out = self.model(px).logits
        vals = np.atleast_1d(out.squeeze(-1).float().cpu().numpy())
        return [{"aesthetic_v25": float(v)} for v in vals]


class VLMScorer:
    """Independent yes/no rater built on Gemma-3.

    Reads P(Yes) directly from the next-token logits instead of generating and
    parsing text. That gives a calibrated continuous score (so the loose/strict
    split and threshold sweep work unchanged), costs a single prefill per
    question with no autoregressive decoding, and cannot fail to parse.
    """

    QUESTION_SUFFIX = (" Answer with exactly one word: Yes or No.")

    def __init__(self, device, batch_size=8):
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration
        self.device = device
        self.batch_size = batch_size
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        print(f"Loading VLM {VLM_MODEL_ID} ...")
        self.proc = AutoProcessor.from_pretrained(VLM_MODEL_ID)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            VLM_MODEL_ID, torch_dtype=dtype, device_map=device).eval()

        tok = self.proc.tokenizer
        # Left padding: we read the logits at position -1, which must be the last
        # REAL token of every sequence in the batch, not padding.
        tok.padding_side = "left"

        self.yes_ids = self._first_token_ids(tok, ["Yes", "yes", "YES"])
        self.no_ids = self._first_token_ids(tok, ["No", "no", "NO"])
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError("Could not resolve Yes/No token ids for this tokenizer.")

        # (element_index, "loose"|"strict", question text)
        self.questions = []
        for ei, el in enumerate(ELEMENTS):
            self.questions.append((ei, "loose", el.vlm_loose_q + self.QUESTION_SUFFIX))
            self.questions.append((ei, "strict", el.vlm_strict_q + self.QUESTION_SUFFIX))
        print(f"  {len(self.questions)} questions/image | "
              f"yes_ids={self.yes_ids} no_ids={self.no_ids}")

    @staticmethod
    def _first_token_ids(tok, words):
        ids = set()
        for w in words:
            for variant in (w, " " + w):
                toks = tok.encode(variant, add_special_tokens=False)
                if toks:
                    ids.add(toks[0])
        return sorted(ids)

    @torch.no_grad()
    def _p_yes(self, images, question):
        """P(Yes) for one question across a batch of images."""
        messages = [
            [{"role": "user", "content": [{"type": "image", "image": im},
                                          {"type": "text", "text": question}]}]
            for im in images
        ]
        # padding/return_tensors go in processor_kwargs: transformers >=5 warns
        # when they are passed as loose **kwargs. Verified byte-identical output
        # between the two forms, with left padding preserved either way.
        try:
            inputs = self.proc.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True,
                processor_kwargs=dict(return_tensors="pt", padding=True),
            )
        except TypeError:
            # transformers <5 has no processor_kwargs parameter.
            inputs = self.proc.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt", padding=True,
            )
        inputs = inputs.to(self.device)

        logits = self.model(**inputs).logits[:, -1, :].float()
        yes = torch.logsumexp(logits[:, self.yes_ids], dim=-1)
        no = torch.logsumexp(logits[:, self.no_ids], dim=-1)
        # Renormalise over just the Yes/No alternatives.
        return torch.sigmoid(yes - no).cpu().numpy()

    def score_batch(self, images):
        # No manual resize: Gemma-3's processor normalises to 896x896 itself, so
        # pre-shrinking would only throw away detail (e.g. the mushroom's white
        # spots) before the model upscales again.
        rgb = [im.convert("RGB") for im in images]
        out = [{} for _ in images]
        for ei, kind, question in self.questions:
            probs = self._p_yes(rgb, question)
            key = f"vlm_{kind}_{ELEMENTS[ei].name}"
            for i, p in enumerate(probs):
                out[i][key] = float(p)
        return out


# ==============================================================================
# Cache
# ==============================================================================

class ScoreCache:
    """Content-hash keyed store of per-image scores and CLIP embeddings.

    Shared across arms, so an image appearing in two arms is scored once, and
    an interrupted run resumes from the last checkpoint instead of restarting.
    """

    def __init__(self, cache_dir):
        self.dir = cache_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.scores_path = self.dir / "scores.json"
        self.emb_path = self.dir / "embeddings.npz"
        self.scores = json.loads(self.scores_path.read_text()) \
            if self.scores_path.exists() else {}
        self.emb = dict(np.load(self.emb_path)) if self.emb_path.exists() else {}
        self._dirty = False

    def has_detector(self, h):
        if h not in self.scores or h not in self.emb:
            return False
        rec = self.scores[h]
        return all(f"det_{el.name}" in rec for el in ELEMENTS)

    def has_vlm(self, h):
        if h not in self.scores:
            return False
        rec = self.scores[h]
        return all(f"vlm_{kind}_{el.name}" in rec
                   for el in ELEMENTS for kind in ("loose", "strict"))

    def has(self, h, rater):
        if rater == "detector":
            return self.has_detector(h)
        if rater == "vlm":
            return self.has_vlm(h)
        if rater == "aesthetic_v25":
            return h in self.scores and "aesthetic_v25" in self.scores[h]
        raise ValueError(f"unknown pass {rater!r}")

    def put(self, h, rec, embedding=None):
        """Merge new fields into any existing record for this image."""
        self.scores.setdefault(h, {}).update(rec)
        if embedding is not None:
            self.emb[h] = embedding
        self._dirty = True

    def save(self):
        if not self._dirty:
            return
        # Write via temp files so an interrupt cannot leave a half-written cache.
        tmp_scores = self.scores_path.with_suffix(".json.tmp")
        tmp_emb = self.emb_path.with_suffix(".npz.tmp")
        tmp_scores.write_text(json.dumps(self.scores))
        # Pass a handle: given a path not ending in .npz, numpy appends the
        # extension itself and the rename below would miss the file.
        with open(tmp_emb, "wb") as fh:
            np.savez_compressed(fh, **self.emb)
        tmp_scores.replace(self.scores_path)
        tmp_emb.replace(self.emb_path)
        self._dirty = False

    def records_for(self, hashes):
        missing = [h for h in hashes if h not in self.scores or h not in self.emb]
        if missing:
            raise KeyError(f"{len(missing)} images missing from cache")
        return ([self.scores[h] for h in hashes],
                np.stack([self.emb[h] for h in hashes]).astype(np.float32))


def score_all(scorer, work, cache, batch_size, checkpoint_every, rater, desc):
    """Score every (hash, path) in `work` for one rater, under a progress bar."""
    todo = [(h, p) for h, p in work if not cache.has(h, rater)]
    print(f"\n[{desc}] {len(work)} unique images | {len(work) - len(todo)} cached "
          f"| {len(todo)} to score")
    if not todo:
        return

    bar = tqdm(total=len(todo), unit="img", desc=desc, smoothing=0.05,
               bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} imgs "
                          "[{elapsed}<{remaining}, {rate_fmt}]")
    try:
        for bi, start in enumerate(range(0, len(todo), batch_size)):
            chunk = todo[start:start + batch_size]
            images = []
            for _, path in chunk:
                with Image.open(path) as im:
                    images.append(im.convert("RGB").copy())
            for (h, _), rec in zip(chunk, scorer.score_batch(images)):
                cache.put(h, rec, rec.pop("embedding", None))
            bar.update(len(chunk))
            if checkpoint_every and (bi + 1) % checkpoint_every == 0:
                cache.save()
                bar.set_postfix_str("checkpointed", refresh=False)
    finally:
        bar.close()
        cache.save()


# ==============================================================================
# Statistics
# ==============================================================================

def wilson_ci(k, n, alpha=0.05):
    from scipy.stats import norm
    if n == 0:
        return (float("nan"),) * 3
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # The Wilson interval provably contains p, but centre and half are evaluated
    # by different expressions, so at k=0 or k=n they can disagree in the last
    # bit (e.g. k=n=10 gives hi=0.9999999999999999). Clamp to p so downstream
    # error bars are never infinitesimally negative.
    return p, min(p, max(0.0, centre - half)), max(p, min(1.0, centre + half))


def batch_means_ci(series, n_batches=N_BATCHES_BATCHMEANS, alpha=0.05):
    """Mean, CI and SE for a correlated (MCMC) sequence, via batch means."""
    from scipy.stats import t as tdist
    x = np.asarray(series, dtype=np.float64)
    T = len(x)
    mean = float(x.mean())
    n_batches = max(2, min(n_batches, T // 2))
    size = T // n_batches
    if size < 1:
        return mean, mean, mean, 0.0
    trimmed = x[:size * n_batches].reshape(n_batches, size)
    bm = trimmed.mean(axis=1)
    se = float(bm.std(ddof=1) / math.sqrt(n_batches))
    half = tdist.ppf(1 - alpha / 2, n_batches - 1) * se
    return mean, min(mean, max(0.0, mean - half)), max(mean, min(1.0, mean + half)), se


def vendi_score(embeddings):
    """Effective number of distinct modes, from the cosine-kernel eigenspectrum."""
    X = np.asarray(embeddings, dtype=np.float64)
    n, d = X.shape
    if n == 0:
        return float("nan")
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    # K = X X^T has the same nonzero spectrum as X^T X; use the smaller matrix.
    gram = (X.T @ X) / n if d < n else (X @ X.T) / n
    vals = np.linalg.eigvalsh(gram)
    vals = np.clip(vals, 0.0, None)
    total = vals.sum()
    if total <= 0:
        return float("nan")
    vals = vals / total
    nz = vals[vals > 1e-12]
    return float(np.exp(-np.sum(nz * np.log(nz))))


def mean_pairwise_cosine_distance(embeddings):
    X = np.asarray(embeddings, dtype=np.float64)
    n = len(X)
    if n < 2:
        return float("nan")
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    s = X.sum(axis=0)
    off_sum = float(s @ s - n)  # sum of off-diagonal cosine similarities
    return float(1.0 - off_sum / (n * (n - 1)))


def holm_correct(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


# ==============================================================================
# Analysis
# ==============================================================================

def presence_matrix(records, threshold, strict, rater="detector"):
    """Boolean (n_unique, n_elements): is each element present in each image?"""
    n = len(records)
    out = np.zeros((n, len(ELEMENTS)), dtype=bool)
    for ei, el in enumerate(ELEMENTS):
        if rater == "detector":
            ok = np.array([r[f"det_{el.name}"] for r in records]) >= threshold
            if strict:
                ok &= np.array([r[f"attrok_{el.name}"] for r in records])
        elif rater == "vlm":
            key = f"vlm_{'strict' if strict else 'loose'}_{el.name}"
            ok = np.array([r[key] for r in records]) >= threshold
        else:
            raise ValueError(f"unknown rater {rater!r}")
        out[:, ei] = ok
    return out


def cohen_kappa(a, b):
    """Chance-corrected agreement between two binary raters."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if len(a) == 0:
        return float("nan")
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = float(pa * pb + (1 - pa) * (1 - pb))
    return float("nan") if pe >= 1.0 else (po - pe) / (1 - pe)


def rater_agreement(arm_data, crit):
    """Per-element and joint agreement between the detector and the VLM."""
    strict = crit == "strict"
    rows = []
    for name, (arm, sequence, _, records, _) in arm_data.items():
        det = presence_matrix(records, RATERS["detector"]["default_tau"], strict, "detector")
        vlm = presence_matrix(records, RATERS["vlm"]["default_tau"], strict, "vlm")
        entry = {"arm": name, "label": arm.label, "n_unique": len(records),
                 "criterion": crit, "elements": {}}
        for ei, el in enumerate(ELEMENTS):
            entry["elements"][el.name] = {
                "raw_agreement": float((det[:, ei] == vlm[:, ei]).mean()),
                "cohen_kappa": cohen_kappa(det[:, ei], vlm[:, ei]),
                "detector_rate": float(det[:, ei].mean()),
                "vlm_rate": float(vlm[:, ei].mean()),
            }
        da, va = det.all(axis=1), vlm.all(axis=1)
        entry["all_three"] = {
            "raw_agreement": float((da == va).mean()),
            "cohen_kappa": cohen_kappa(da, va),
            "detector_rate": float(da.mean()),
            "vlm_rate": float(va.mean()),
        }
        rows.append(entry)
    return rows


def summarise_arm(arm, sequence, records, embeddings, threshold, strict,
                  rater="detector"):
    pres = presence_matrix(records, threshold, strict, rater)
    all_three = pres.all(axis=1)
    n_elements = pres.sum(axis=1)

    seq_pres = pres[sequence]
    seq_all = all_three[sequence]
    seq_count = n_elements[sequence]

    T, U = len(sequence), len(records)
    is_chain = arm.kind == "chain"
    out = {
        "arm": arm.name, "label": arm.label, "kind": arm.kind,
        "n_steps": int(T), "n_unique": int(U),
        "distinct_fraction": float(U / T) if T else float("nan"),
        "threshold": threshold, "criterion": "strict" if strict else "loose",
        "rater": rater,
        "run": {}, "unique": {},
    }

    def add(target, key, series_run=None, k=None, n=None):
        if series_run is not None:
            mean, lo, hi, se = batch_means_ci(series_run)
            target[key] = {"rate": mean, "ci_low": lo, "ci_high": hi, "se": se,
                           "method": "batch_means"}
        else:
            p, lo, hi = wilson_ci(k, n)
            se = math.sqrt(max(p * (1 - p), 1e-12) / n) if n else float("nan")
            target[key] = {"rate": p, "ci_low": lo, "ci_high": hi, "se": se,
                           "method": "wilson"}

    for ei, el in enumerate(ELEMENTS):
        if is_chain:
            add(out["run"], el.name, series_run=seq_pres[:, ei].astype(float))
        else:
            add(out["run"], el.name, k=int(seq_pres[:, ei].sum()), n=T)
        add(out["unique"], el.name, k=int(pres[:, ei].sum()), n=U)

    if is_chain:
        add(out["run"], "all_three", series_run=seq_all.astype(float))
    else:
        add(out["run"], "all_three", k=int(seq_all.sum()), n=T)
    add(out["unique"], "all_three", k=int(all_three.sum()), n=U)

    out["run"]["mean_elements"] = float(seq_count.mean())
    out["unique"]["mean_elements"] = float(n_elements.mean())
    out["run"]["count_hist"] = [float((seq_count == c).mean()) for c in range(4)]
    out["unique"]["count_hist"] = [float((n_elements == c).mean()) for c in range(4)]

    def column(key):
        return np.array([r.get(key, np.nan) for r in records], dtype=float)

    metrics = {"clipscore": column("clipscore"), "aesthetic": column("aesthetic"),
               "aesthetic_v25": column("aesthetic_v25")}
    for view, idx in (("run", sequence), ("unique", np.arange(U))):
        for key, col in metrics.items():
            vals = col[idx]
            finite = vals[np.isfinite(vals)]
            out[view][f"{key}_mean"] = float(finite.mean()) if finite.size else float("nan")
            out[view][f"{key}_std"] = float(finite.std()) if finite.size else float("nan")

    out["diversity"] = {
        "vendi_unique": vendi_score(embeddings),
        "vendi_run": vendi_score(embeddings[sequence]),
        "mean_pairwise_cosine_distance_unique": mean_pairwise_cosine_distance(embeddings),
        "n_unique": int(U),
        "distinct_fraction": float(U / T) if T else float("nan"),
    }
    return out


def compare_arms(summaries, metric="all_three", view="run"):
    """Pairwise differences with Holm-corrected two-sided z-tests."""
    from scipy.stats import norm
    names = list(summaries)
    rows, pvals = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = summaries[names[i]], summaries[names[j]]
            pa, pb = a[view][metric]["rate"], b[view][metric]["rate"]
            sa, sb = a[view][metric]["se"], b[view][metric]["se"]
            se = math.sqrt(sa**2 + sb**2)
            diff = pb - pa
            z = diff / se if se > 0 else 0.0
            p = 2 * (1 - norm.cdf(abs(z)))
            rows.append({"arm_a": names[i], "arm_b": names[j], "metric": metric,
                         "view": view, "rate_a": pa, "rate_b": pb, "diff_b_minus_a": diff,
                         "se_diff": se, "ci_low": diff - 1.96 * se,
                         "ci_high": diff + 1.96 * se, "z": z, "p_raw": p})
            pvals.append(p)
    for row, padj in zip(rows, holm_correct(np.array(pvals)) if pvals else []):
        row["p_holm"] = float(padj)
    return rows


# ==============================================================================
# Figures
# ==============================================================================

def _style_axes(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=3)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def fig_presence_rates(summaries, arms, view, out_path):
    import matplotlib.pyplot as plt
    categories = [el.label for el in ELEMENTS] + ["ALL THREE"]
    keys = [el.name for el in ELEMENTS] + ["all_three"]
    n_arms = len(arms)
    x = np.arange(len(keys))
    width = 0.8 / n_arms

    fig, ax = plt.subplots(figsize=(10, 5.2))
    _style_axes(ax)
    for ai, arm in enumerate(arms):
        s = summaries[arm.name][view]
        rates = [s[k]["rate"] for k in keys]
        # max(0, .) guards against float noise in a degenerate CI; an error bar
        # length is never negative.
        lo = [max(0.0, s[k]["rate"] - s[k]["ci_low"]) for k in keys]
        hi = [max(0.0, s[k]["ci_high"] - s[k]["rate"]) for k in keys]
        pos = x - 0.4 + width * (ai + 0.5)
        ax.bar(pos, rates, width * 0.88, label=arm.label, color=arm.color,
               edgecolor="white", linewidth=1.2)
        ax.errorbar(pos, rates, yerr=[lo, hi], fmt="none", ecolor=INK,
                    elinewidth=1.2, capsize=2.5, alpha=0.75)
        # Sit the label above the upper CI cap so the two never collide.
        for xp, r, top in zip(pos, rates, [s[k]["ci_high"] for k in keys]):
            ax.text(xp, max(r, top) + 0.02, f"{r*100:.0f}", ha="center", va="bottom",
                    fontsize=8, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10, color=INK)
    ax.set_ylabel("Fraction of images", fontsize=10, color=INK)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
    label = "occupancy-weighted over all steps" if view == "run" else "distinct images only"
    ax.set_title(f"Element compliance ({label})", fontsize=12, color=INK, pad=12)
    ax.legend(frameon=False, fontsize=9, ncol=n_arms, loc="upper left",
              bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_threshold_sensitivity(sweep, arms, out_path, strict_label,
                              grid=None, reported_tau=None):
    import matplotlib.pyplot as plt
    grid = grid if grid is not None else THRESHOLD_GRID
    reported_tau = reported_tau if reported_tau is not None else DEFAULT_THRESHOLD
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    _style_axes(ax)
    for arm in arms:
        ys = [sweep[t][arm.name] for t in grid]
        ax.plot(grid, ys, linewidth=2, color=arm.color, label=arm.label,
                marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.2)
    ax.axvline(reported_tau, color=INK_MUTED, linestyle=":", linewidth=1.2)
    ax.text(reported_tau, ax.get_ylim()[1] * 0.97, " reported τ",
            fontsize=8, color=INK_MUTED, va="top")
    ax.set_xlabel("Detection threshold τ", fontsize=10, color=INK)
    ax.set_ylabel("Fraction with all three", fontsize=10, color=INK)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
    ax.set_title(f"Ranking stability across τ ({strict_label} criterion)",
                 fontsize=12, color=INK, pad=12)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_element_count(summaries, arms, view, out_path):
    import matplotlib.pyplot as plt
    x = np.arange(4)
    width = 0.8 / len(arms)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    _style_axes(ax)
    for ai, arm in enumerate(arms):
        hist = summaries[arm.name][view]["count_hist"]
        ax.bar(x - 0.4 + width * (ai + 0.5), hist, width * 0.88, label=arm.label,
               color=arm.color, edgecolor="white", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c} element{'s' if c != 1 else ''}" for c in range(4)],
                       fontsize=10, color=INK)
    ax.set_ylabel("Fraction of images", fontsize=10, color=INK)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
    ax.set_title("How many of the three elements appear", fontsize=12, color=INK, pad=12)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_quality(summaries, arms, view, out_path):
    import matplotlib.pyplot as plt
    candidates = [
        ("clipscore_mean", "clipscore_std", "CLIPScore", "prompt alignment (higher better)"),
        ("aesthetic_mean", "aesthetic_std", "LAION aesthetic v2", "CLIP-L head, 0-10"),
        ("aesthetic_v25_mean", "aesthetic_v25_std", "Aesthetic v2.5", "SigLIP model, 1-10"),
        (None, None, "Vendi score", "effective distinct modes (higher better)"),
    ]
    # Drop a metric that was never computed (e.g. v2.5 package absent).
    panels = [p for p in candidates
              if p[0] is None
              or any(np.isfinite(summaries[a.name][view].get(p[0], np.nan)) for a in arms)]

    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.2))
    axes = np.atleast_1d(axes)
    x = np.arange(len(arms))
    for ax, (mkey, skey, title, subtitle) in zip(axes, panels):
        _style_axes(ax)
        if mkey is None:
            vals = [summaries[a.name]["diversity"]["vendi_unique"] for a in arms]
            errs = None
        else:
            vals = [summaries[a.name][view].get(mkey, float("nan")) for a in arms]
            errs = [summaries[a.name][view].get(skey, 0.0) for a in arms]
            errs = [0.0 if not np.isfinite(e) else e for e in errs]
        ax.bar(x, vals, 0.6, color=[a.color for a in arms],
               edgecolor="white", linewidth=1.2)
        if errs is not None:
            ax.errorbar(x, vals, yerr=[max(0.0, e) for e in errs], fmt="none",
                        ecolor=INK, elinewidth=1.1, capsize=3, alpha=0.6)
        tops = vals if errs is None else [v + e for v, e in zip(vals, errs)]
        span = max((t for t in tops if np.isfinite(t)), default=1.0) or 1.0
        for xp, v, top in zip(x, vals, tops):
            if np.isfinite(v):
                ax.text(xp, top + 0.02 * span, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=8.5, color=INK)
        ax.margins(y=0.14)
        ax.set_xticks(x)
        ax.set_xticklabels([a.label for a in arms], fontsize=9, color=INK,
                           rotation=15, ha="right")
        ax.set_title(title, fontsize=11, color=INK, pad=16)
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center",
                fontsize=8.5, color=INK_MUTED)
    fig.suptitle("Image quality and diversity (error bars = 1 SD across images)",
                 fontsize=12, color=INK, y=1.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_rater_agreement(agreement, arms, out_path, crit):
    """Detector vs VLM: rates side by side, and chance-corrected agreement."""
    import matplotlib.pyplot as plt
    by_arm = {row["arm"]: row for row in agreement}
    cats = [el.label for el in ELEMENTS] + ["ALL THREE"]
    keys = [el.name for el in ELEMENTS] + ["all_three"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    ax = axes[0]
    _style_axes(ax)
    x = np.arange(len(keys))
    width = 0.8 / (len(arms) * 2)
    for ai, arm in enumerate(arms):
        row = by_arm[arm.name]
        det = [(row["elements"][k]["detector_rate"] if k != "all_three"
                else row["all_three"]["detector_rate"]) for k in keys]
        vlm = [(row["elements"][k]["vlm_rate"] if k != "all_three"
                else row["all_three"]["vlm_rate"]) for k in keys]
        base = x - 0.4 + width * (2 * ai + 0.5)
        ax.bar(base, det, width * 0.9, color=arm.color, edgecolor="white",
               linewidth=1, label=f"{arm.label} — detector")
        ax.bar(base + width, vlm, width * 0.9, color=arm.color, edgecolor="white",
               linewidth=1, hatch="///", alpha=0.75,
               label=f"{arm.label} — VLM")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9, color=INK, rotation=12, ha="right")
    ax.set_ylabel("Fraction of distinct images", fontsize=10, color=INK)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
    ax.set_title("Rate by rater (solid = detector, hatched = VLM)",
                 fontsize=11, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)

    ax = axes[1]
    _style_axes(ax)
    for ai, arm in enumerate(arms):
        row = by_arm[arm.name]
        kappas = [(row["elements"][k]["cohen_kappa"] if k != "all_three"
                   else row["all_three"]["cohen_kappa"]) for k in keys]
        ax.bar(x - 0.4 + (0.8 / len(arms)) * (ai + 0.5), kappas,
               (0.8 / len(arms)) * 0.88, color=arm.color, edgecolor="white",
               linewidth=1.2, label=arm.label)
    for y, lbl in ((0.8, "almost perfect"), (0.6, "substantial"), (0.4, "moderate")):
        ax.axhline(y, color=INK_MUTED, linestyle=":", linewidth=1, alpha=0.6)
        ax.text(len(keys) - 0.45, y + 0.01, lbl, fontsize=7.5, color=INK_MUTED,
                ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9, color=INK, rotation=12, ha="right")
    ax.set_ylabel("Cohen's kappa", fontsize=10, color=INK)
    ax.set_ylim(min(0, ax.get_ylim()[0]), 1.05)
    ax.set_title("Detector vs VLM agreement (chance-corrected)",
                 fontsize=11, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(f"Independent-rater cross-check ({crit} criterion)",
                 fontsize=12.5, color=INK, y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ==============================================================================
# Tables
# ==============================================================================

def write_tables(summaries, arms, comparisons, out_dir, view, strict, crit):
    keys = [el.name for el in ELEMENTS] + ["all_three"]
    headers = [el.label for el in ELEMENTS] + ["All three"]

    lines = [
        f"# Terrarium element-compliance results ({view} view, "
        f"{'strict' if strict else 'loose'} criterion, "
        f"τ={next(iter(summaries.values()))['threshold']})",
        "",
        "| Method | n steps | n unique | " + " | ".join(headers) +
        " | Mean #elem | CLIPScore | Aesth v2 | Aesth v2.5 | Vendi(run) | Distinct |",
        "|---|---|---|" + "---|" * (len(headers) + 6),
    ]
    for arm in arms:
        s = summaries[arm.name]
        cells = [f"{s[view][k]['rate']*100:.1f} [{s[view][k]['ci_low']*100:.1f}, "
                 f"{s[view][k]['ci_high']*100:.1f}]" for k in keys]
        v25 = s[view].get("aesthetic_v25_mean", float("nan"))
        lines.append(
            f"| {arm.label} | {s['n_steps']} | {s['n_unique']} | " + " | ".join(cells) +
            f" | {s[view]['mean_elements']:.2f}"
            f" | {s[view]['clipscore_mean']:.3f}"
            f" | {s[view]['aesthetic_mean']:.2f}"
            f" | {'n/a' if not np.isfinite(v25) else f'{v25:.2f}'}"
            f" | {s['diversity']['vendi_run']:.1f}"
            f" | {s['diversity']['distinct_fraction']*100:.1f}% |")

    lines += ["", "Percentages with 95% CI. Chain arms use batch-means intervals "
                  "(run view) to account for autocorrelation; i.i.d. arms and all "
                  "unique-view figures use Wilson intervals.", "",
              "## Pairwise comparisons (all three elements)", "",
              "| A | B | rate A | rate B | diff (B-A) | 95% CI | p (Holm) |",
              "|---|---|---|---|---|---|---|"]
    for c in comparisons:
        lines.append(
            f"| {c['arm_a']} | {c['arm_b']} | {c['rate_a']*100:.1f}% | {c['rate_b']*100:.1f}% "
            f"| {c['diff_b_minus_a']*100:+.1f} pp "
            f"| [{c['ci_low']*100:+.1f}, {c['ci_high']*100:+.1f}] "
            f"| {c.get('p_holm', float('nan')):.2g} |")
    (out_dir / f"table_{crit}_{view}.md").write_text("\n".join(lines) + "\n")

    tex = [
        r"\begin{tabular}{l" + "r" * (len(headers) + 2) + "}",
        r"\toprule",
        "Method & " + " & ".join(headers) + r" & CLIPScore & Aesthetic \\",
        r"\midrule",
    ]
    for arm in arms:
        s = summaries[arm.name]
        cells = [f"{s[view][k]['rate']*100:.1f}" for k in keys]
        tex.append(f"{arm.label} & " + " & ".join(cells) +
                   f" & {s[view]['clipscore_mean']:.3f}"
                   f" & {s[view]['aesthetic_mean']:.2f} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / f"table_{crit}_{view}.tex").write_text("\n".join(tex) + "\n")


def write_agreement_table(agreement, out_path, crit):
    lines = [
        f"# Detector vs VLM agreement ({crit} criterion, distinct images)", "",
        "| Method | n | Element | Detector | VLM | Raw agreement | Cohen's kappa |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in agreement:
        for el in ELEMENTS:
            e = row["elements"][el.name]
            lines.append(
                f"| {row['label']} | {row['n_unique']} | {el.label} "
                f"| {e['detector_rate']*100:.1f}% | {e['vlm_rate']*100:.1f}% "
                f"| {e['raw_agreement']*100:.1f}% | {e['cohen_kappa']:.3f} |")
        a = row["all_three"]
        lines.append(
            f"| {row['label']} | {row['n_unique']} | **All three** "
            f"| {a['detector_rate']*100:.1f}% | {a['vlm_rate']*100:.1f}% "
            f"| {a['raw_agreement']*100:.1f}% | {a['cohen_kappa']:.3f} |")
    lines += ["",
              "Two architecturally unrelated raters. The detector (OWLv2 + CLIP) is "
              "deterministic and prompt-insensitive; the VLM (Gemma-3) answers a "
              "yes/no question per element, scored as P(Yes) from the next-token "
              "logits. Neither is Qwen3-VL, the judge the chains optimised against.",
              "",
              "Kappa above ~0.6 indicates the two raters substantially agree, so the "
              "reported ranking does not depend on which one you trust. A low kappa "
              "on one element means that element is genuinely ambiguous and the "
              "absolute rate for it should be read with caution."]
    out_path.write_text("\n".join(lines) + "\n")


def write_per_image_csv(arm_data, out_path):
    import csv
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        head = ["arm", "unique_index", "path", "occupancy", "clipscore",
                "aesthetic", "aesthetic_v25"]
        for el in ELEMENTS:
            head += [f"det_{el.name}", f"attrok_{el.name}",
                     f"vlm_loose_{el.name}", f"vlm_strict_{el.name}"]
        w.writerow(head)
        fmt = lambda v: "" if v is None else f"{v:.5f}"
        for arm_name, (arm, sequence, paths, records, _) in arm_data.items():
            occ = np.bincount(sequence, minlength=len(paths))
            for i, (p, rec) in enumerate(zip(paths, records)):
                row = [arm_name, i, str(p), int(occ[i]),
                       fmt(rec.get("clipscore")), fmt(rec.get("aesthetic")),
                       fmt(rec.get("aesthetic_v25"))]
                for el in ELEMENTS:
                    attrok = rec.get(f"attrok_{el.name}")
                    row += [fmt(rec.get(f"det_{el.name}")),
                            "" if attrok is None else int(attrok),
                            fmt(rec.get(f"vlm_loose_{el.name}")),
                            fmt(rec.get(f"vlm_strict_{el.name}"))]
                w.writerow(row)


# ==============================================================================
# Main
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."),
                    help="Parent directory containing the per-arm run folders.")
    ap.add_argument("--out-dir", type=Path, default=Path("./eval_results"))
    ap.add_argument("--cache-dir", type=Path, default=Path("./eval_cache"))
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--criterion", choices=["loose", "strict", "both"], default="both",
                    help="loose = object detected; strict = also correct colour.")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--checkpoint-every", type=int, default=25,
                    help="Save the score cache every N batches so an interrupted "
                         "run resumes instead of restarting. 0 disables.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only use the first N files per arm (smoke test; takes the "
                         "burn-in region of a chain, so never use it for real numbers).")
    ap.add_argument("--burn-in", type=float, default=0.0,
                    help="Fraction of initial steps to discard from CHAIN arms only "
                         "(e.g. 0.2). Chains start from the prior, so early steps are "
                         "not yet distributed as pi. i.i.d. arms are never trimmed.")
    ap.add_argument("--analysis-only", action="store_true",
                    help="Skip the GPU pass; requires a populated cache.")
    ap.add_argument("--enable-best-of-n", action="store_true",
                    help="Include the best-of-N arm (only 8 winner images).")
    ap.add_argument("--device", default=None)
    ap.add_argument("--raters", default="detector,vlm",
                    help="Comma-separated: detector (OWLv2+CLIP) and/or vlm "
                         "(Gemma-3). Both by default, which also reports "
                         "inter-rater agreement.")
    ap.add_argument("--vlm-batch-size", type=int, default=8,
                    help="Images per VLM forward pass; lower it if you hit OOM.")
    ap.add_argument("--aesthetic-v25", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Also score aesthetic-predictor-v2-5 (SigLIP). Skipped "
                         "with a notice if the package is not installed.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    arms = [a for a in ARMS if a.enabled or (a.name == "best_of_n" and args.enable_best_of_n)]

    raters = [r.strip() for r in args.raters.split(",") if r.strip()]
    unknown = [r for r in raters if r not in RATERS]
    if unknown:
        sys.exit(f"Unknown rater(s) {unknown}; choose from {list(RATERS)}.")

    if not args.analysis_only:
        check_torch_companions()
        if "vlm" in raters:
            check_vlm_environment()

    print("=" * 70)
    print(f"Evaluating {len(arms)} arms | device={device} | raters={raters}")
    print(f"torch={torch.__version__} | root={args.root.resolve()}")
    print("=" * 70)

    # Pass 1: index every arm, so the scoring pass knows the global total up
    # front and can report a meaningful ETA.
    print("\n--- Pass 1/2: indexing ---")
    indexed = {}
    for arm in arms:
        print(f"\n[{arm.label}]")
        sequence, paths, hashes = index_arm(arm, args.root, args.limit)
        if args.burn_in > 0 and arm.kind == "chain":
            n_before = len(sequence)
            sequence, paths, hashes = apply_burn_in(sequence, paths, hashes, args.burn_in)
            print(f"  burn-in: dropped {n_before - len(sequence)} of {n_before} steps")
        print(f"  {len(sequence)} steps -> {len(paths)} distinct images "
              f"({len(paths)/len(sequence)*100:.1f}% distinct)")
        indexed[arm.name] = (arm, sequence, paths, hashes)

    # Deduplicate across arms too: an identical image in two arms is scored once.
    work = {}
    for _, _, paths, hashes in indexed.values():
        for h, p in zip(hashes, paths):
            work.setdefault(h, p)
    work = list(work.items())

    cache = ScoreCache(args.cache_dir)
    if args.analysis_only:
        for rater in raters:
            uncached = sum(1 for h, _ in work if not cache.has(h, rater))
            if uncached:
                sys.exit(f"--analysis-only but {uncached} of {len(work)} images lack "
                         f"'{rater}' scores. Run once without --analysis-only.")
        print(f"\n--- Pass 2/2: scoring (skipped, all {len(work)} cached) ---")
    else:
        print("\n--- Pass 2/2: scoring ---")
        if "detector" in raters:
            score_all(Scorer(device, batch_size=args.batch_size), work, cache,
                      args.batch_size, args.checkpoint_every, "detector",
                      "OWLv2+CLIP")
            gc_cuda()
        if "vlm" in raters:
            score_all(VLMScorer(device, batch_size=args.vlm_batch_size), work, cache,
                      args.vlm_batch_size, args.checkpoint_every, "vlm", "Gemma-3 VLM")
            gc_cuda()
        if args.aesthetic_v25:
            if not aesthetic_v25_available():
                print("\n  ! aesthetic-predictor-v2-5 not installed; skipping that "
                      "metric.\n    pip install aesthetic-predictor-v2-5")
            else:
                score_all(AestheticV25Scorer(device, batch_size=args.batch_size),
                          work, cache, args.batch_size, args.checkpoint_every,
                          "aesthetic_v25", "Aesthetic v2.5")
                gc_cuda()

    arm_data = {}
    for name, (arm, sequence, paths, hashes) in indexed.items():
        records, embeddings = cache.records_for(hashes)
        arm_data[name] = (arm, sequence, paths, records, embeddings)

    write_per_image_csv(arm_data, args.out_dir / "per_image_scores.csv")

    criteria = ["loose", "strict"] if args.criterion == "both" else [args.criterion]
    everything = {}

    for crit in criteria:
        strict = crit == "strict"
        for rater in raters:
            tau = args.threshold if rater == "detector" else RATERS[rater]["default_tau"]
            tag = f"{rater}_{crit}"
            summaries = {
                name: summarise_arm(arm, seq, recs, emb, tau, strict, rater)
                for name, (arm, seq, _, recs, emb) in arm_data.items()
            }

            # Threshold sweep is free: it only re-reads cached scores.
            sweep = {}
            for t in RATERS[rater]["grid"]:
                sweep[t] = {}
                for name, (arm, seq, _, recs, _) in arm_data.items():
                    pres = presence_matrix(recs, t, strict, rater)
                    sweep[t][name] = float(pres.all(axis=1)[seq].mean())

            for view in ("run", "unique"):
                comparisons = compare_arms(summaries, "all_three", view)
                write_tables(summaries, arms, comparisons, args.out_dir, view,
                             strict, tag)
                fig_presence_rates(summaries, arms, view,
                                   args.out_dir / f"fig_presence_{tag}_{view}.png")
                fig_element_count(summaries, arms, view,
                                  args.out_dir / f"fig_element_count_{tag}_{view}.png")
                if rater == raters[0]:
                    # Quality/diversity are rater-independent; emit once.
                    fig_quality(summaries, arms, view,
                                args.out_dir / f"fig_quality_{view}.png")
                everything[f"{tag}_{view}_comparisons"] = comparisons

            fig_threshold_sensitivity(
                sweep, arms, args.out_dir / f"fig_threshold_sensitivity_{tag}.png",
                crit, RATERS[rater]["grid"], tau)
            everything[f"{tag}_summaries"] = summaries
            everything[f"{tag}_threshold_sweep"] = {str(k): v for k, v in sweep.items()}

            print(f"\n--- {crit.upper()} criterion | rater={RATERS[rater]['label']} "
                  f"| τ={tau} ---")
            print(f"{'Method':<16}{'run: all 3':>22}{'unique: all 3':>22}"
                  f"{'Vendi(run)':>12}{'Vendi(uniq)':>12}")
            for arm in arms:
                s = summaries[arm.name]
                r, u = s["run"]["all_three"], s["unique"]["all_three"]
                d = s["diversity"]
                print(f"{arm.label:<16}"
                      f"{r['rate']*100:>10.1f}% [{r['ci_low']*100:.1f},{r['ci_high']*100:.1f}]"
                      f"{u['rate']*100:>10.1f}% [{u['ci_low']*100:.1f},{u['ci_high']*100:.1f}]"
                      f"{d['vendi_run']:>12.1f}{d['vendi_unique']:>12.1f}")

        if len(raters) > 1:
            agreement = rater_agreement(arm_data, crit)
            everything[f"{crit}_rater_agreement"] = agreement
            fig_rater_agreement(agreement, arms,
                                args.out_dir / f"fig_rater_agreement_{crit}.png", crit)
            write_agreement_table(agreement, args.out_dir / f"table_agreement_{crit}.md",
                                  crit)
            print(f"\n--- {crit.upper()} rater agreement (detector vs VLM, "
                  f"distinct images) ---")
            print(f"{'Method':<16}" + "".join(f"{el.name[:9]:>12}" for el in ELEMENTS)
                  + f"{'all 3':>12}")
            for row in agreement:
                cells = "".join(f"{row['elements'][el.name]['cohen_kappa']:>12.2f}"
                                for el in ELEMENTS)
                print(f"{row['label']:<16}{cells}"
                      f"{row['all_three']['cohen_kappa']:>12.2f}")
            print("  (Cohen's kappa: >0.8 almost perfect, 0.6-0.8 substantial, "
                  "0.4-0.6 moderate)")

    everything["config"] = {
        "owlv2_model": OWLV2_MODEL_ID, "clip_model": CLIP_MODEL_ID,
        "vlm_model": VLM_MODEL_ID if "vlm" in raters else None,
        "aesthetic_v2_source": AESTHETIC_SOURCES[0],
        "aesthetic_v25_enabled": bool(args.aesthetic_v25 and aesthetic_v25_available()),
        "raters": raters,
        "rater_config": {r: RATERS[r] for r in raters},
        "threshold": args.threshold, "threshold_grid": THRESHOLD_GRID,
        "burn_in_fraction": args.burn_in,
        "generator_prompt": GENERATOR_PROMPT,
        "elements": [{"name": e.name, "detect_queries": e.detect_queries,
                      "attr_captions": e.attr_captions,
                      "attr_accept": [e.attr_captions[i] for i in e.attr_accept],
                      "vlm_loose_question": e.vlm_loose_q,
                      "vlm_strict_question": e.vlm_strict_q}
                     for e in ELEMENTS],
        "arms": [{"name": a.name, "label": a.label, "kind": a.kind,
                  "subdir": a.subdir, "glob": a.glob} for a in arms],
    }
    (args.out_dir / "results_summary.json").write_text(json.dumps(everything, indent=2))

    print(f"\nWrote results to {args.out_dir.resolve()}")
    for f in sorted(args.out_dir.iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
