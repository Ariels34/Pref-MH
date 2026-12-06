# When Metropolis and Hastings Meet Bradley and Terry: Exact MCMC From Preference Voting

### Abstract

Sampling from distributions conditioned on desired semantic properties is an emerging challenge in modern generative modeling. Metropolis--Hastings (MH) provides a principled route to conditional sampling, but requires access to exact pointwise target-density evaluations, which are not available in generative settings. Meanwhile, pairwise comparisons by humans or model “judges” are highly accessible and have proved valuable across diverse applications. 

We introduce **Pref-MH**, a general exact MH sampler for judge-induced conditional distributions using only stochastic binary pairwise comparisons.
Our key observation is that the MH unnormalized density ratio matches the preference odds of the Bradley--Terry (BT) choice model. The central challenge is that while MH requires precise ratio computation, BT judges provide only sampled binary feedback.
To this end, we develop a valid accept/reject rule whose resulting Markov chain provably converges to the target distribution. 
We further show that, for a fixed proposal kernel and budget, **Pref-MH** is optimal in the Peskun--Tierney sense among this class of exact reversible acceptance rules. Experiments on text generation and molecular design with LLM judges, as well as image generation with VLM judges, demonstrate that Pref-MH provides a practical and flexible approach to conditional sampling when comparative feedback is relatively easy to obtain.

## The method

With a proposal $x' \sim q(\cdot\mid x)$ and $K$ of $N$ judge votes favouring it, Pref-MH accepts with

$$\alpha_N(x, x'; K) = \min\Big\{1,\; r_0(x,x')\,\frac{K}{N-K+1}\Big\}, \qquad r_0(x,x') = \frac{p_0(x')\,q(x\mid x')}{p_0(x)\,q(x'\mid x)}.$$

With $m$ independent judges, one factor $K_i/(N-K_i+1)$ is multiplied in per judge, so adding a
condition means adding a judge. Every experiment below is an instance of this one rule; what
changes is the state space, the proposal and who the judge is.

## Repository overview

Each experiment is self-contained in its own directory, with a README giving the setup, the
commands that produced the reported results, and the outputs they write.

| Directory | Paper | Produces | Base model | Judge |
|---|---|---|---|---|
| [`synthetic_experiment/`](synthetic_experiment/) | §4.1, C.1 | Figure 2 | known categorical target | simulated BT votes |
| [`text_generation/`](text_generation/) | §4.2, C.2 | Table 1, Figure 3 | Llama-3.1-8B-Instruct | the same LLM, pairwise |
| [`image_generation/`](image_generation/) | §4.3, C.3 | Figures 4 and 6, §4.3 rates | SDXL-Turbo | Qwen3-VL-8B-Instruct ×3 |
| [`de_novo_molecular_design/`](de_novo_molecular_design/) | §4.4, C.4 | Table 2 | MARS fragment edits | Qwen3-235B-A22B-Instruct |
| [`machine_translation/`](machine_translation/) | C.5 | Table 3 | TowerInstruct-7B-v0.2 | Qwen2.5-32B-Instruct |

### `synthetic_experiment/`

Synthetic experiments used to verify the theoretical behavior of Pref-MH in a setting where the target distribution is known exactly.

The experiments compare Pref-MH with oracle Metropolis--Hastings and plug-in alternatives, and illustrate the effect of the number of pairwise preference queries. A single notebook, runnable on a CPU in minutes; everything else below needs a GPU.

### `text_generation/`

Text-generation experiments demonstrating how Pref-MH can steer a generative model toward desired semantic properties using only pairwise judgments.

The experiments consider both individual and simultaneous semantic constraints, and compare preference-based guidance with pointwise scoring and direct generation. Story openings are steered toward elevated language, a gothic atmosphere and frequent dialogue at once, by one judge per property or a single joint judge.

### `image_generation/`

Image-generation experiments demonstrating the use of Pref-MH in a continuous generative space and with multiple specialized preference criteria.

The experiments evaluate whether pairwise visual judgments can guide generation toward images satisfying several semantic conditions simultaneously while maintaining visual quality. The chain moves through the latent noise space of a diffusion model, and the images are scored afterwards by detectors and raters that take no part in sampling.

### `de_novo_molecular_design/`

De novo molecular-design experiments demonstrating the use of Pref-MH on a real-world scientific generation task.

The experiments compare Pref-MH with pointwise LLM guidance and a strong MCMC baseline for molecular design, evaluating whether pairwise judgments can provide an effective signal for generating promising molecules. Built on the official [MARS](https://github.com/yutxie/MARS) implementation and evaluated with MolSkill, a model of medicinal chemists' preferences that no sampler can see.

### `machine_translation/`

Machine-translation experiments demonstrating the use of Pref-MH for improving structured model outputs through preference feedback.

The experiments compare Pref-MH with pointwise LLM guidance and a strong MCMC baseline for machine translation, demonstrating the benefit of pairwise judgments under the same judge-query budget. The baseline is [QUEST](https://github.com/deep-spin/quest-decoding), which shares the proposal and the quality-estimation signal and differs only in using that signal numerically.

## Reproducing

Dependencies differ per experiment and are listed in each directory. The synthetic experiment
runs on a CPU; the other four need a GPU. Molecular design and machine translation serve their
judge locally with [vLLM](https://github.com/vllm-project/vllm) and the serving command is in
the corresponding README; text and image generation load their models directly and need no
server.

Judge sampling is stochastic and GPU inference is not bit-for-bit reproducible across hardware
and library versions, so a rerun will land close to the reported numbers rather than on them.
