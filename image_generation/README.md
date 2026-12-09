# Image generation in continuous space

Code for the image-generation experiment of the paper (Section 4.3, Appendix C.3).
The Markov chain moves through the latent noise space of SDXL-Turbo, and three
separate Qwen3-VL-8B-Instruct judges steer it toward images that contain
**(M1) an orange salamander on grey driftwood**, **(M2) a turquoise butterfly**,
and **(M3) a red mushroom with white spots**. It produces Figure 4, Figure 6, and
the object-detection and aesthetic numbers reported in Section 4.3.

## Files

| File | Purpose |
|---|---|
| `terrarium_butterfly_pref_mcmc_terminal.py` | Pref-MH chain (pairwise judges) |
| `terrarium_butterfly_point_mcmc_terminal.py` | Pointwise-MH chain (0-10 rating judges) |
| `bestofn_terrarium_terminal.py` | 3000 independent draws from the base model (the **Base** arm). It also runs a best-of-N baseline on them, which is not reported in the paper |
| `Pref_MH_for_image_generation.ipynb` | Figure 4 (first cell) and Figure 6 (second cell) |
| `evaluate_terrarium_images.py` | quantitative evaluation with models that are not used during sampling |

## Setup

Requires one GPU and Python 3.10+.

```bash
pip install -r requirements.txt
```

`google/gemma-3-12b-it`, used only for evaluation, is gated on Hugging Face:
accept its license on the [model page](https://huggingface.co/google/gemma-3-12b-it)
and log in with `huggingface-cli login`.

## Running

Run everything from this directory.

```bash
# 1. Sample (about 6 hours in total on one GPU).
python terrarium_butterfly_pref_mcmc_terminal.py    # -> files/terrarium_butterfly_pref_mcmc_sdxl_turbo_joint/
python terrarium_butterfly_point_mcmc_terminal.py   # -> files_pointwise/terrarium_butterfly_pointwise_mh_sdxl_turbo_joint/
python bestofn_terrarium_terminal.py                # -> files3_best_of_N/terrarium_butterfly_bestofN_sdxl_turbo/

# 2. Evaluate.
python evaluate_terrarium_images.py --root .        # -> eval_results/
```

Figures 4 and 6 are drawn by the two cells of `Pref_MH_for_image_generation.ipynb`.
They read the chain folders above. Their Base column uses the `baseline_*.png`
images that the Pref-MH script draws from the base model.

## Experimental setup

| | |
|---|---|
| Base model | `stabilityai/sdxl-turbo`, 512×512, 2 denoising steps, guidance scale 0 |
| Prompt | *A macro photograph of a glass terrarium interior: a bright orange salamander climbing on a piece of grey driftwood, a small turquoise butterfly flying in the terrarium, and a red mushroom with white spots growing at the base near soil.* |
| State | the latent noise tensor $z$, with base distribution $p_0 = \mathcal{N}(0, I)$ |
| Proposal | $0.6$ local pCN move ($\beta = 0.08$) + $0.3$ wide pCN move ($\beta = 0.25$) + $0.1$ fresh draw from $\mathcal{N}(0, I)$, where pCN is $z' = \sqrt{1-\beta^2} z + \beta\xi$. Each part is reversible with respect to $p_0$, so $r_0 = 1$ |
| Judges | `Qwen/Qwen3-VL-8B-Instruct`, one prompt per property |
| Pref-MH | $N = 9$ votes per judge and proposal, candidate order randomized; accept with $\min\lbrace 1, \prod_{i=1}^3 K_i/(N-K_i+1)\rbrace$ |
| Pointwise-MH | each judge rates 0-10, divided by 10; accept with $\min\lbrace 1, \exp(\sum_{i=1}^3 s_i(z') - s_i(z))\rbrace$ |
| Chains | 3000 steps, one image saved per step (`state_step_*.png`) |
| Base | 3000 independent draws from $p_0$ with the same prompt (`prior_*.png`) |
| Seed | 42 |

## Evaluation

`evaluate_terrarium_images.py` scores every image with models that play no part
in sampling. The images are deduplicated by pixel content, and scores are cached
in `eval_cache/`, so rerunning the analysis costs no GPU time
(`--analysis-only`).

**The numbers in the paper** are the `All three` and `Aesth v2.5` columns of
`eval_results/table_vlm_strict_run.md`:

* **Fraction of images with all three objects.** For each object,
  `google/gemma-3-12b-it` is asked a strict yes/no question (for example, *Does
  this image contain a clearly bright orange salamander?*). An object counts as
  present when P(Yes) ≥ 0.5, and an image counts when all three are present.
  For the MH chains this is averaged over all 3000 steps, so a state counts once
  for every step the chain stays in it (the `run` view). The 95% intervals use
  batch means to account for autocorrelation.
* **Aesthetic score.** The mean of
  [Aesthetic Predictor V2.5](https://github.com/discus0434/aesthetic-predictor-v2-5)
  (1-10) over the same images.

The script also writes diagnostics that the paper does not report: a second,
detector-based rater (OWLv2 + CLIP) and its agreement with Gemma, a loose
criterion (object present in any colour), statistics over distinct images only
(the `unique` view), CLIPScore, the LAION aesthetic v2 score, Vendi diversity,
and threshold sweeps. `--enable-best-of-n` adds the best-of-N arm (8 images).
Run `python evaluate_terrarium_images.py --help` for all options.

Diffusion sampling and LLM judging on GPUs are not bit-for-bit reproducible
across hardware and library versions, so a rerun will give numbers close to
those in the paper but not identical.
