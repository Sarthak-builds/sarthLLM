# Improving a 124M GPT-2-style base model on a free-GPU budget (pretraining side)

Research date: December 2026. Source dates are given inline. Marked [MEASURED] = reported by a source or by the project; [ESTIMATE] = my inference. Roughly 20 tool calls were used; several primary papers were only readable at abstract level (noted in Gaps).

## Q1. Where do comparable 124M reproductions sit, and what would it take to reach loss ~3.3 / HellaSwag ~0.30-0.35?

### Takeaway
Open 124M reproductions reach HellaSwag ~0.30-0.32 (acc_norm) only after ~7-10B tokens (7-10x our 1B), at val loss ~3.28 (FineWeb) or ~2.97-3.08 (FineWeb-Edu). SarthLLM's 3.59 loss at ~1B tokens is consistent with being token-starved rather than broken; its 0.306 acc_norm on 500 examples is statistically indistinguishable from the 0.30-0.32 of far longer runs, because stderr is ~0.02.

### Cited Findings
- llm.c / Karpathy GPT-2 124M (28 May 2024): FineWeb 10B-token sample, ~0.5M tokens/step, 18,865 steps, 8xA100 ~90 min (~$20), max LR 6e-4, 700 warmup steps; HellaSwag 29.9 vs 29.4 for OpenAI GPT-2 124M; GPT-3 Small (124M, 300B tokens) cited at 33.7 — [llm.c discussion 481](https://github.com/karpathy/llm.c/discussions/481)
- The same run ends at train loss "about 3.29" — [llm.c discussion 481](https://github.com/karpathy/llm.c/discussions/481). Default llm.c PyTorch trainer gives >3.28 val loss on FineWeb after 19,560 steps / 10B tokens — [nanogpt-speedrun repo, as quoted by search results](https://github.com/alexjc/nanogpt-speedrun)
- Community AdamW run on FineWeb-Edu sample-10BT, 7.3B tokens (13,900 steps x 524,288), val loss 3.0771 on FineWeb-Edu, HellaSwag acc_norm 0.2966 (0.3031 after SFT) vs 0.2955 for GPT-2 124M — [submarat/gpt2-small-fineweb-edu-10b](https://huggingface.co/submarat/gpt2-small-fineweb-edu-10b) (as summarized in search result; single-source, not fully verified)
- Muon + WSD recipe on FineWeb-Edu sample-10BT (~10B tokens, 0.5M batch, 8xA100 ~2.1 h): val loss 2.9653 (full 100M-token val shard), HellaSwag acc_norm 0.3238 / acc 0.2991 on 10,042 examples, LAMBADA acc 0.2826 (ppl 27.8). Card lists nanoGPT/llm.c AdamW at 3.28 and ~0.30, GPT-2 at ~3.29 and 0.294. Authors caveat: val loss favors FineWeb-Edu-trained models, single seed, gain is the whole recipe not Muon alone — [muteptr/gpt2-muon-124m](https://huggingface.co/muteptr/gpt2-muon-124m)
- Same card: a modern-architecture variant (RMSNorm, RoPE, SwiGLU, GQA, QK-norm, untied embeddings, logit soft-cap) scored 2.9548 val loss, "statistically tied" on accuracy benchmarks — [muteptr/gpt2-muon-124m](https://huggingface.co/muteptr/gpt2-muon-124m)
- modded-nanogpt target: 3.28 val loss on FineWeb on 8xH100; llm.c baseline 45 min / 10B tokens, current record well under 1 min and <330M tokens (record table runs to 08/30/26 at 0.665 min) — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) (fetched Dec 2026)
- Another reproduction compared official GPT-2 124M and its own model under the same acc_norm eval: official HellaSwag 34.3, ARC-Easy 39.2; its own 32.9 / 40.8. Shows eval-harness settings can shift HellaSwag by several points (official GPT-2 is ~29.4 under Karpathy's eval) — [zzkai098/gpt2-124m-ckpt](https://huggingface.co/zzkai098/gpt2-124m-ckpt)
- Pythia-160M (trained on ~300B tokens of the Pile): HellaSwag acc 0.2872 / acc_norm 0.3082; LAMBADA ~0.33, ARC-Easy ~0.435 (Pythia paper appendix, table garbled) — [community eval card](https://huggingface.co/davidhornshaw/pythia_160m_eval/raw/main/README.md); [Pythia paper, Apr 2023](https://arxiv.org/pdf/2304.01373)
- SmolLM-135M (600B tokens, Cosmopedia v2 + FineWeb-Edu + Python-Edu, 64 H100, 16 Jul 2024): HellaSwag 41.2, ARC avg 42.4, PIQA 68.4 (HF card/search summary) — [SmolLM blog](https://huggingface.co/blog/smollm); [SmolLM-135M card](https://huggingface.co/HuggingFaceTB/SmolLM-135M); [SmolLM2 paper, Feb 2025](https://arxiv.org/html/2502.02737v1)
- Project stats [MEASURED]: run 1 495M tokens loss 3.852; run 2 total 995M tokens loss 3.592, HellaSwag acc_norm 0.306 (500 ex.).

### Inferences
- [ESTIMATE] Using two FineWeb-Edu points (project: 3.59 @ ~1B; submarat: 3.08 @ 7.3B; different val shards, so rough), loss falls ~0.26 per e-fold of tokens (~0.18 per doubling). Extrapolation: ~2.5B tokens -> ~3.35-3.4; ~5B -> ~3.2; 7-10B -> ~3.0-3.1. So loss <=3.3 needs roughly 3-4B tokens with the current AdamW recipe, and the project's two-stage warm-restart is probably slightly less efficient than one clean schedule.
- [ESTIMATE] HellaSwag acc_norm 0.30-0.32 is what every 124M run gets at 7-10B tokens; 0.33-0.35 at this size appears to need 100B+ tokens or heavy data/recipe optimization (GPT-3 Small 33.7 at 300B; Pythia-160M 30.8 at 300B). Reaching ~0.35 on a Kaggle budget is unrealistic; ~0.30-0.32 is realistic and mostly indistinguishable from the current 0.306 at n=500.
- 3.59 loss with HellaSwag ~0.31 is not an anomaly: Pythia-160M with 300x our tokens is only 0.308 acc_norm, so HellaSwag is nearly flat in this regime.
- Tokens throughput: at ~9,000 tok/s on a T4, 1B tokens is ~31 h; 30 GPU-h/week -> ~1B tokens/week [ESTIMATE from project stat]. 4B tokens ~ 4 weeks of full quota with no downtime.

### Gaps
- No clean published loss-vs-tokens curve for 124M on FineWeb-Edu at 1-5B tokens with identical validation set; extrapolation above mixes val shards.
- Did not retrieve the exact 124M row for MobileLLM or SmolLM-135M zero-shot tables beyond the numbers above.

## Q2. Which recipe/architecture changes give the biggest wins; retrain vs continue?

### Takeaway
Optimizer + schedule + token-efficient architecture tweaks (Muon, ReLU^2/QK-norm, untied embeddings, value embeddings, softcap, RoPE) account for a ~10-30x token reduction in the speedrun, but those numbers are for a 3.28 FineWeb loss target on H100 with bf16 and custom kernels. For a T4 (fp16, no bf16, no FlashAttention-2 guarantee), the realistic big wins are (a) WSD schedule with a final decay, (b) Muon on matrices, (c) better LR/weight decay, and (d) more tokens. Most architecture changes require retraining; schedule/optimizer changes can be applied to continued training.

### Cited Findings
- Speedrun record progression (time to 3.28 on 8xH100): 45 min llm.c baseline (05/28/24) -> 31.4 min with tuned LR + rotary (06/06/24) -> 24.9 min with Muon (10/04/24) -> 15.2 min with ReLU^2, padded embeddings, zero-init projections, QK-norm (10/14/24) -> 10.8 untied embed/head (11/03/24) -> 8.2 value/embedding skips + momentum warmup + logit softcap (11/06/24) -> 7.8 bf16 activations -> 7.2 U-net skips + double LR -> 4.41 value embeddings (12/04/24); softcap 30->15 gave 3.57 -> 3.4 min (01/04/25). Deltas bundle several changes and some are systems speedups (FlexAttention, PyTorch upgrades), not pure token efficiency — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
- Muon: 1.35x faster speedrun record (35% faster, AdamW->Muon on 10/15/24); apply to 2D hidden matrices only; AdamW for embeddings, head, scalars; Nesterov momentum; Q,K,V orthogonalized separately works better — [Keller Jordan, Muon post, Dec 2024](https://kellerjordan.github.io/posts/muon/)
- Muon at scale: ~2x computational efficiency vs AdamW in compute-optimal scaling experiments, needs weight decay and per-parameter update-scale matching — [Moonlight / Muon is Scalable, Feb 2025](https://arxiv.org/abs/2502.16982)
- Muon retains data efficiency at batch sizes beyond the critical batch size, tested to 4B params, expands compute-time Pareto frontier — [Practical Efficiency of Muon, May 2025](https://arxiv.org/abs/2505.02222) (abstract only)
- A tuned Muon-split recipe on 124M: embedding LR 0.006, matrix LR 0.015, weight decay 0.28, WSD with 715 warmup steps and LR decaying to zero over the final 40% of training; got HellaSwag 0.3238 vs ~0.30 AdamW at equal ~10B tokens — [muteptr/gpt2-muon-124m](https://huggingface.co/muteptr/gpt2-muon-124m)
- WSD vs cosine (MiniCPM): cosine is best only when cycle length equals total steps; WSD loss drops sharply in a short decay stage and matches/beats cosine; decay of ~10% of tokens is enough, 2.5% falls short; a stable-stage checkpoint can be annealed later, enabling continued training — [MiniCPM, Apr 2024](https://arxiv.org/html/2404.06395)
- llm.c uses LR 6e-4, 0.5M-1M batch, cosine to 10% of max — [llm.c discussion 481](https://github.com/karpathy/llm.c/discussions/481), [677](https://github.com/karpathy/llm.c/discussions/677)

### Inferences
- [ESTIMATE] Direct per-item token savings on a clean setup: Muon ~1.35x-2x (sources above), RoPE/QK-norm/ReLU^2/untied/softcap together maybe another ~1.5-2x per speedrun deltas; these do not stack multiplicatively on a T4 with fp16 and a different data set. A conservative plan: expect ~1.5-2x token-equivalent from Muon + tuned WSD, i.e. 2.5B tokens would perform like ~4-5B AdamW tokens.
- Can be applied to continued training (run 3 from run-2 weights): WSD/final-decay schedule, higher batch/LR tuning, weight decay change, repetition-penalty-agnostic changes, adding z-loss, switching optimizer (Muon from an AdamW checkpoint works but optimizer state is lost; expect a short loss bump) [ESTIMATE; no source tested this].
- Require retraining from scratch: RoPE, RMSNorm, SwiGLU/ReLU^2 (changes parameterization), untied embeddings, QK-norm, value embeddings, tokenizer changes. Changing these on a 1B-token-invested checkpoint would waste it. The Muon-card finding that the "modern" architecture is statistically tied with GPT-2 architecture at this scale (2.9548 vs 2.9653 loss) suggests architecture swaps are lower priority than optimizer/schedule/tokens.
- Our fp16 + GradScaler on T4 is a risk with Muon/ReLU^2 style activations (overflow); bf16 not supported on T4 [general knowledge, not sourced].

### Gaps
- No source reports isolated token-saving for RoPE, SwiGLU, z-loss, document masking, or sequence packing at 124M.
- Z-loss, document masking, and packing gains not found in retrieved sources.
- No source evaluated switching optimizer mid-run from an AdamW warm start.
- Batch-size/LR tuning for 124M under a 262k-token batch: no direct source; modded-nanogpt later added a batch-size schedule (record 46, 11/29/25) without numbers on this page.

## Q3. Data quality, mix, annealing, repeats, dedup — how to spend 1B more tokens

### Takeaway
FineWeb-Edu is already the strongest generic web source for knowledge/reasoning benchmarks; the highest-value data lever is adding synthetic/textbook (Cosmopedia-style) and a small amount of high-quality annealing data in the final decay phase, and repeating the existing ~1B tokens up to ~4 epochs is nearly as good as fresh data.

### Cited Findings
- FineWeb-Edu (1.3T-token educational subset) gives dramatically better MMLU/ARC than other open datasets in ablations — [FineWeb paper, Jun 2024](https://arxiv.org/abs/2406.17557) (abstract only; numbers not retrieved)
- Repeating data: up to 4 epochs yields negligible loss change vs unique data; beyond that, value of added compute decays toward zero (up to 900B tokens, 9B params, 400 runs) — [Muennighoff et al., Data-Constrained Scaling, 2023](https://arxiv.org/abs/2305.16264)
- SmolLM corpus: Cosmopedia v2 28B tokens synthetic, Python-Edu 4B, dedup FineWeb-Edu 220B; 135M model trained on 600B tokens, the best <200M model at release — [SmolLM blog, Jul 2024](https://huggingface.co/blog/smollm)
- FineWeb-Edu sample-10BT has 9.67M rows; sample-100BT and 350BT also exist — [HF dataset page](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- Karpathy suggested multi-epoch training on the 10B shard as plausible but untested — [llm.c discussion 481](https://github.com/karpathy/llm.c/discussions/481)
- Project data: first 2 parquet files of sample-10BT = 1.0038B tokens; sample-10BT has ~10B total, so ~9B fresh tokens exist in the same dataset.

### Inferences
- [ESTIMATE] Best use of a 1-4B further budget: stream fresh FineWeb-Edu tokens (files 3+) rather than epoch repeats — fresh tokens are free here since 9B remain. Repeats only matter if disk/time bound; up to 4 epochs of the existing 1B (so ~4B tokens) should be near-equivalent per Muennighoff, though that result was on different scale/dataset.
- [ESTIMATE] Mixing in 10-20% Cosmopedia v2 (and a little Python-Edu) is the lowest-risk way to improve fluency/factual style at this scale, following SmolLM; no source gives the 124M gain for this mix.
- Annealing on higher-quality data in the WSD decay phase (last ~10%) is supported by MiniCPM's design; no 124M-specific numbers found.

### Gaps
- FineWeb paper ablation tables (HellaSwag/ARC/MMLU numbers for FineWeb vs FineWeb-Edu) not retrieved: PDF was binary and the abstract carries no numbers.
- No source quantifying dedup effects within a 10BT sample at 124M.
- No retrieved data on annealing gain at 124M.

## Q4. Scaling-law context and expected returns for 1B -> 2.5B / 5B tokens

### Takeaway
Chinchilla-optimal is ~20 tokens/param (~2.5B tokens for 124M); SarthLLM's 1B (~8 tokens/param) is under-trained. Modern small-model practice is massively overtrained (SmolLM-135M ~4,400 tokens/param; MiniCPM estimates optimal ratio ~192 tokens/param), so returns continue well beyond Chinchilla.

### Cited Findings
- Chinchilla: model size and training tokens should scale equally (every doubling of model also doubles tokens); trained 400+ models from 70M to 16B on 5-500B tokens — [Hoffmann et al., Mar 2022](https://arxiv.org/abs/2203.15556). The "~20 tokens/param" figure is commonly quoted but the abstract page does not state it.
- MiniCPM: compute-optimal data-to-model ratio ~192 tokens/param, vs ~20 for Chinchilla; a 0.036B model still improved beyond Chinchilla-optimal tokens — [MiniCPM, Apr 2024](https://arxiv.org/html/2404.06395)
- Reference points on 124M-class models: llm.c 10B tokens (~80 tok/param): 3.28 FineWeb loss; GPT-3 Small 300B tokens (~2,400 tok/param): HellaSwag 33.7; SmolLM-135M 600B tokens: HellaSwag 41.2 (different data) — sources above.

### Inferences
- [ESTIMATE] 1B -> 2.5B tokens: ~-0.2 to -0.25 loss (3.59 -> ~3.35-3.4); 5B: ~3.2; 10B: ~3.0-3.1 (matches the reported 2.97-3.08 at 7-10B tokens). Each doubling is ~0.18 loss early, with diminishing returns later.
- [ESTIMATE] HellaSwag acc_norm vs. tokens: ~0.31 now, ~0.31-0.32 at 5B, ~0.32 at 10B (Muon recipe), i.e. +0.01 per doubling at best and below noise at n=500. Evaluate on the full 10,042 examples (stderr ~0.005).
- Since run 2 was still falling (3.617 -> 3.598 -> 3.592) mostly due to LR decay (LR near 3e-5 at the end), the slow tail is schedule artifact, not necessarily a sign of lots of headroom per step.

### Gaps
- No independent measurement of the loss-vs-token exponent for 124M on FineWeb-Edu; estimates rely on two points.
- Chinchilla full-paper fit not read.

## Q5. Is HellaSwag a good signal here, and what other benchmarks are measurable?

### Takeaway
At 124M and ≤10B tokens HellaSwag is weak: scores sit 0.29-0.32 across 10-300x token differences, and 500-example stderr (~0.02) swamps the effect. Validation loss on a held-out FineWeb-Edu shard is the primary signal; use full HellaSwag (10,042) plus ARC-Easy, PIQA, LAMBADA, and SciQ as secondary.

### Cited Findings
- Random HellaSwag = 0.25; GPT-2 124M 0.294 (Karpathy eval), llm.c 10B run 0.299, Muon+FineWeb-Edu 10B run 0.3238, Pythia-160M (300B tokens) 0.308 acc_norm, SmolLM-135M (600B tokens) 41.2 — sources in Q1.
- Eval settings change HellaSwag by several points (official GPT-2: 29.4 vs 34.3 under a different harness) — [zzkai098/gpt2-124m-ckpt](https://huggingface.co/zzkai098/gpt2-124m-ckpt)
- Typical 124M numbers: GPT-2 small ~29% HellaSwag, ~22% ARC-Challenge, ~46% LAMBADA acc, ~62% PIQA, secondhand — [CART paper citing GPT-2, arXiv 2606.01495](https://arxiv.org/pdf/2606.01495); GPT-2 LAMBADA acc 45.99 / ppl 35.13 (model-card reference) — [GPT-2 card mirror](https://huggingface.co/kkkuiu/gpt2); Pythia-160M ARC-Easy ~0.435, LAMBADA ~0.33, PIQA ~0.74 — [Pythia paper](https://arxiv.org/pdf/2304.01373) (garbled table, variants across appendix); muon-124M LAMBADA acc 0.2826 (different harness/split, not comparable to 45.99) — [muteptr](https://huggingface.co/muteptr/gpt2-muon-124m)
- SmolLM-135M ARC avg 42.4, PIQA 68.4 — see Q1.

### Inferences
- [ESTIMATE] Our model likely scores ARC-Easy ~0.38-0.42, PIQA ~0.60-0.64, SciQ ~0.65-0.75 — unmeasured; run lm-eval to confirm. LAMBADA is sensitive to FineWeb-Edu's lack of fiction/narrative text, so low LAMBADA is expected.
- The most informative cheap metrics: (1) val loss on a fixed 10-100M-token held-out shard, (2) full HellaSwag n=10,042, (3) ARC-Easy and PIQA (both give a visible rise with FineWeb-Edu), (4) BLiMP for grammar (not retrieved, no 124M numbers found).
- Greedy-decoding loops are normal for a 3.6-loss model and are mitigated by repetition penalty / sampling; they do not indicate a training bug. Factual errors at 124M are expected: SmolLM-135M at 600B tokens still has weak factuality.

### Gaps
- Could not retrieve a trustworthy clean lm-eval table for GPT-2 124M on ARC-Easy/PIQA/SciQ; numbers above are secondhand and harness-dependent.
- No BLiMP numbers found for 124M models.

## Prioritized recommendations (all [ESTIMATE] unless sourced)
1. Add tokens: another ~1.5-4B fresh FineWeb-Edu tokens (files 3+ of sample-10BT) -> loss ~3.35 (at 2.5B) to ~3.2 (at 5B). Largest, most reliable lever.
2. Use a WSD schedule for any continued run (stable LR, final ~10% decay to ~0) so the model can be extended and annealed; use a high-quality/synthetic mix (Cosmopedia, small share of FineWeb-Edu top scorers) in the final decay.
3. If willing to restart from scratch, a Muon-split recipe (matrix LR 0.015, embedding LR 0.006, WD 0.28, WSD decay 40%) reproduced 0.324 HellaSwag/2.97 loss at 10B tokens; this is the strongest documented 124M recipe found, but it was on A100 bf16, so T4 fp16 viability is untested.
4. Evaluate on full HellaSwag + ARC-Easy + PIQA + a held-out val shard for any claim of improvement.
