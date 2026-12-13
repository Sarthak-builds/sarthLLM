# Free compute strategy for SarthLLM (124M GPT-2, T4): more tokens/s and more free GPU-hours

Research date: 2026-12-12. Source dates are given per item. Limited research budget (about 15 tool calls); web search returned secondary summaries, and I could not read Kaggle's own docs page (it returned only a title). Anything not directly sourced is labeled ESTIMATE or listed under Gaps.

## 1. Free GPU options and limits as of late 2026

### Takeaway
Kaggle remains the best free option: about 30 GPU-hours/week, up to 12 h sessions (some sources still say 9 h), unattended "Save & Run All" runs, and 20 GB of /kaggle/working. Colab free has no published quota, Lightning's free credits were reported repriced in Sept 2026, and the others (Modal $30/month, HF ZeroGPU, Paperspace M4000) are small or unsuitable for multi-day training. Details conflict between sources and should be re-checked in your Kaggle account settings.

### Cited Findings
- Kaggle GPU: about 30 h/week, "sometimes higher"; sessions up to 12 h (some 2026 competitions use 9 h or 5 h windows); up to 20 GB saved in /kaggle/working. Source is Modal's blog, so a competitor's summary. — [Modal, best free cloud GPU tiers](https://modal.com/resources/best-free-cloud-gpu-tiers) (page undated; 2026)
- Kaggle weekly GPU quota "is shown in account settings and commonly reported as about 30 hours, but Kaggle does not publish it"; 12 h per GPU session; linking a Colab Pro/Pro+ account reportedly adds 15 or 30 GPU h/week (Kaggle may change this). Checked 21 Sep 2026. — [GPUPerHour, Free Cloud GPUs in 2026](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- Kaggle details: quota resets Saturdays 00:00 UTC; `kaggle quota` shows it; about 29-30 GB RAM, 4 vCPUs; interactive idle timeout about 20 min; Save & Run All can run unattended up to 12 h; /kaggle/working keeps 20 GB per saved version; phone verification required. Page dated 28 Nov 2026, an unverified comparison blog. — [aiagentskit, Colab vs Kaggle](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/)
- P100 status conflicts: Modal's blog and aiagentskit say Kaggle retired the P100 on 15 Sep 2026, leaving T4 x2. The only date I could confirm is Google Cloud's own P100 end-of-support on 15 Sep 2026, which is a Google Cloud (Compute Engine) date, not a Kaggle announcement. I found no official Kaggle announcement. — [Google Cloud P100 EOS](https://docs.cloud.google.com/compute/docs/eol/p100-eos); [Modal](https://modal.com/resources/best-free-cloud-gpu-tiers)
- Kaggle TPU quota conflicts: one user reports TPU v5e-8 with 20 h/week and hitting the cap 2-3 weeks running (post of 24 Feb 2026); a 2022 book says 30 h for TPU; aiagentskit (Nov 2026) says about 20 h/week TPU pool. A May 2026 Hugging Face script comment claims Kaggle's TPU is now v6e-8 (unverified). — [Chloe Chia blog](https://chloechiaw.github.io/two-weeks); [Packt Kaggle Book](https://packtpub.com/en-bg/product/the-kaggle-book-9781801817479/chapter/working-and-learning-with-kaggle-notebooks-4/section/getting-the-most-out-of-notebooks-ch04lvl1sec17); [aiagentskit](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/)
- Colab free: typically one T4, no published quota, sessions at most 12 h under availability, idle timeout (about 90 min per one source), no background execution on free tier, /content wiped on disconnect. — [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); [aiagentskit](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/)
- Lightning AI: older model was 15 monthly credits (about 22 T4-hours; guides claim about 80 hours on interruptible hardware). A Sept 2026 report says rates were repriced and the monthly refresh replaced by a one-time grant of up to 30 credits (5 on signup, 25 for adding a card) expiring in 12 months, with T4 spot at $0.55/h versus $0.19. GPUPerHour (21 Sep 2026) could not confirm the monthly amount. Free Studio: 1 GPU, 4-hour restart, 50 GB storage. — [UsagePricing](https://www.usagepricing.com/blueprint/activity/lightning-ai-2026-09-21-gpu-rate-card-reprice); [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); [Modal](https://modal.com/resources/best-free-cloud-gpu-tiers); [Lightning billing FAQ](https://lightning.ai/docs/platform/overview/faq/billing.md) (says credits may change at any time)
- Modal Starter: $30/month free compute, per-second billing, T4/L4/A10/etc.; academic grants up to $10k by application. — [Modal](https://modal.com/resources/best-free-cloud-gpu-tiers); [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- Hugging Face ZeroGPU: 5 GPU minutes/day free (40 min with PRO), 60 s default function duration, Gradio Spaces only, not for training. — [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- Paperspace Gradient free: Quadro M4000 8 GB, 5 GB storage, 6 h max shutdown (verified 13 Jul 2026). SageMaker Studio Lab closed to new customers. Colab Pro for Education free year no longer open to new signups. — [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- AMD Developer Cloud: eligible AI Developer Program members can request $100 credits (about 50 MI300X hours), expire in 30 days, approval needed. — [Modal](https://modal.com/resources/best-free-cloud-gpu-tiers)
- GitHub Student Pack still lists a Camber plan with 5 GPU hours and Azure credit. — [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)

### Inferences
- Kaggle (about 30 h/week) is roughly 1.5 to 2 orders of magnitude more usable than any other free source. The rest are supplements: Colab T4 for opportunistic sessions (no quota guarantee), Modal's $30 once per month (about 40-50 T4 hours at typical T4 rates, ESTIMATE; Modal's T4 price was not in what I read), Lightning's one-time credits.
- Because the 15-credit and 30-credit descriptions conflict, plan assuming Lightning gives only a one-off bonus.
- Multi-day training is only practical on Kaggle by chaining 9-12 h committed runs, which your HF Hub checkpoint resume already supports. Running two accounts is against the spirit of the terms; I did not research Kaggle's rules on this (the TPU blogger reports multiple accounts did not bypass the cap).

### Gaps
- No official Kaggle page was readable. I could not confirm the exact weekly quota, the 9 vs 12 h session, whether P100 is gone, or whether a dual-T4 session counts as 1x or 2x against quota.
- Modal's free-credit GPU-hour conversion and Colab free actual hours were not found.
- University and startup credit programs (Google for Startups, NVIDIA Inception, TRC/TPU Research Cloud) were not researched.

## 2. Speedups on a T4 for this training setup

### Takeaway
No source gave a measured GPT-2 124M tokens/s on a T4. The best-documented levers are fused AdamW, torch.compile, SDPA (memory-efficient kernel on Turing; FlashAttention-2 does not run on T4), and fp16 (T4 lacks bf16). Your 9k tok/s at about 10% MFU leaves substantial headroom, but the multipliers below from other GPUs are only directional.

### Cited Findings
- H100 ladder for GPT-2 124M (measured by the blog author; bf16 mixed): baseline 27,026 tok/s; bf16 42,871 (1.59x); + flash attention 48,154; + torch.compile 55,271 (2.05x over baseline); + fused AdamW 78,750 (2.91x); TF32 added nothing on top. RTX 3090 fp32 11,381 tok/s at 27% MFU. 8xH100 DDP about 3.05M tok/s with MFU dropping from 36% to 33%. Vocab padding not covered. — [J. Schwartz, Scaling GPT-2](https://jjschwartz.github.io/blog/scaling-gpt2.html)
- FlashAttention-2 requires Ampere (sm80) or newer, so it is unsupported on T4 (sm75). Turing's usable fallback is PyTorch SDPA, which selects the memory-efficient (xformers-style) kernel; FA1.x installs but is not used by common libraries. bf16 is unsupported on Turing. Page dated 10 Oct 2026, a blog, no speed numbers. — [runaihome](https://runaihome.com/blog/flashattention-only-supports-ampere-gpus-fix-2026/)
- nanoGPT's MFU estimator divides by a hardcoded A100 bf16 312 TFLOPS peak, so MFU printed by nanoGPT-derived code is wrong on T4 unless the denominator is changed. A T4 uses the fp16 + GradScaler fallback. — [nanoGPT reproducing-gpt2 docs mirror](https://www.mintlify.com/karpathy/nanoGPT/training/reproducing-gpt2)
- Liger-Kernel: reports on average 20% more training throughput and 60% less GPU memory across popular LLMs; fused linear cross-entropy avoids materializing full logits (47% peak memory reduction in a torchtune test on A100). No T4 or GPT-2 results found. — [Liger-Kernel paper](https://arxiv.org/html/2410.10989v1); [PyTorch blog](https://pytorch.org/blog/peak-performance-minimized-memory/)

### Inferences (all ESTIMATES unless noted)
- Your own arithmetic checks out: 995M tokens / 31 h = 8.9k tok/s (measured, from your stats), and 6 x 124M x 9,000 = 6.7 TFLOPs, matching the ~7 TFLOPs claim. T4 fp16 tensor peak is about 65 TFLOPs, but real-world large-matmul efficiency on T4 is commonly well below peak (power/clock throttling at 70 W; I did not find a sourced figure). A realistic ceiling is probably 20-25 TFLOPs, i.e. about 25-30k tok/s, so 2-3x is the optimistic bound.
- Likely wins, ranked by expected value per effort: (1) torch.compile (about 1.2-1.5x; on H100 it was 1.15x over bf16+flash in the table above, with larger gains from fusing elementwise ops); (2) fused AdamW (`fused=True`; the H100 table shows a large gain, partly because the optimizer step was a bigger share at small micro-batch; with 64 accumulation steps the optimizer runs once per 64 micro-batches so your gain will be much smaller, perhaps a few percent); (3) vocab padding 50257 to 50304 (the lm_head matmul is a notable share of FLOPs at 124M; typical gain a few percent; not sourced here); (4) chunked/fused cross-entropy mostly saves memory, enabling a bigger micro-batch (8 instead of 4) which helps utilization slightly. Peak memory is 8.3 GB of 16 GB, so micro-batch 8 probably already fits without Liger.
- Activation checkpointing trades about 30% extra compute for memory; you have memory spare, so do not use it.
- Do not use bf16 on T4 (no hardware support, would emulate and be slow). Keep fp16 + GradScaler.
- Force SDPA to memory-efficient or let it auto-select; do not install flash-attn. On T4 `torch.backends.cuda.enable_flash_sdp` is irrelevant since the PyTorch flash backend also needs sm80+ (consistent with the sources above, but I did not find PyTorch's own doc statement).
- Realistic planning range: 1.3-1.8x on a single T4 (about 12-16k tok/s) from compile + padding + larger micro-batch + data-loading cleanups. ESTIMATE.

### Gaps
- No measured GPT-2 124M tokens/s on T4, P100 or 2xT4 found (searches returned only H100/3090/A10G or unnamed GPUs). Recommend running nanoGPT-style `bench.py` with a T4 peak of 65 TFLOPs for a baseline.
- No evidence found on torch.compile behavior on Kaggle's PyTorch/Triton versions with Turing (Triton supports sm75 but compile time and occasional issues are unconfirmed).
- No DataLoader overhead data; with pre-tokenized uint16 memmap shards it is likely negligible.

## 3. Kaggle T4 x2 with DDP

### Takeaway
DDP over two Kaggle T4s can give close to 2x when each step has enough compute, but a small model or frequent syncs can make it slower. With your 64-step gradient accumulation, communication is amortized (use `no_sync()` on all but the last micro-step), so a near-linear gain is plausible. Evidence found is thin.

### Cited Findings
- A 4M-parameter char-level nanoGPT on two Kaggle T4s was slower with DDP (26 ms vs 22 ms/step); the author attributed it to a poor compute-to-communication ratio. — [DEV Community, DDP is not always faster](https://dev.to/thokozani_buthelezi_2cd41/ddp-is-not-always-faster-23mh)
- A Towards AI article on Kaggle dual T4 reports DDP speedup of 1.89x with 94.5% parallel efficiency on a more compute-heavy workload (I could not open the page, 403; figures come from the search snippet). — [Towards AI](https://pub.towardsai.net/from-single-gpu-pytorch-to-distributed-training-with-ray-three-experiments-on-kaggles-dual-t4-47db0af4e48e)
- On a PCIe-only 4xA6000 machine, forcing NCCL P2P across the host bridge halved all-reduce bandwidth; NCCL's default was right. Different hardware. — [PyTorch forum](https://discuss.pytorch.org/t/ddp-on-a-pcie-only-4x-rtx-a6000-no-nvlink-plain-ddp-gave-2x-bf16-gradient-compression-plus-accumulation-gave-3-6x/225650)
- nanoGPT scales to multi-GPU with torchrun/DDP and, in the H100 test above, MFU dropped only 36% to 33% at 8 GPUs. — [J. Schwartz](https://jjschwartz.github.io/blog/scaling-gpt2.html)

### Inferences (ESTIMATES)
- Gradient volume is small: 124M params in fp16 grads is about 250 MB (fp32 about 500 MB) per all-reduce, once per optimizer step (every 131k+ tokens per GPU), against many seconds of compute per step. Even over PCIe without P2P (through host memory) this is well under a second, so overhead should be a few percent. Expected 1.85-1.95x.
- Code changes in a plain loop (standard, per nanoGPT pattern): launch with `torchrun --nproc_per_node=2` or `torch.multiprocessing.spawn` (in Kaggle notebooks use a script file via `!torchrun` or `notebook_launcher`); `dist.init_process_group("nccl")`; `torch.cuda.set_device(rank)`; wrap with `DDP(model, device_ids=[rank])`; set `model.require_backward_grad_sync = (micro_step == last)` or use `with model.no_sync()`; halve gradient accumulation to 32 per GPU to keep the 262,144-token global batch; per-rank data offset/seed; save/log only on rank 0; `GradScaler` per rank is fine (scaler state checkpointed from rank 0); `all_reduce` the loss for logging. If NCCL hangs, try `NCCL_P2P_DISABLE=1` (and `NCCL_IB_DISABLE=1`); I did not find a Kaggle-specific confirmation of whether P2P is available.
- Critical open question: whether a T4 x2 session consumes quota at 1x or 2x. If 2x, DDP gives no per-quota-hour gain, only wall-clock gain. Check with `kaggle quota` or the account settings after a short test.
- If the quota is wall-clock, DDP is the single biggest lever: about 1.9x tokens per weekly hour.

### Gaps
- No Kaggle-specific measurement of nanoGPT/GPT-2 124M DDP on 2xT4; no confirmation of P2P/NCCL behavior on Kaggle T4 x2; quota accounting for 2 GPUs unverified.

## 4. Kaggle TPU

### Takeaway
Practical but a JAX/XLA rewrite; quota (about 20 h/week reported) is smaller than GPU, with long queues in busy periods. I found no GPT-2 124M throughput on Kaggle TPU, so I cannot compare with T4 with data.

### Cited Findings
- Kaggle TPU v5e-8 (8 chips): 20 h/week cap, hit 2-3 weeks in a row; JAX/Flax/Optax/Orbax stack; GRPO+LoRA step time went from 17 s (T4 x2) to under 10 s on TPU; queue waits of 50-60 people near hackathon deadlines; Orbax and sharding pitfalls. Post of 24 Feb 2026. — [Chloe Chia](https://chloechiaw.github.io/two-weeks)
- Google's docs list a Kaggle example only as a PyTorch/XLA 2.0 notebook (Stable Diffusion) for Kaggle's TPU VM. — [Google Cloud TPU colabs docs](https://docs.cloud.google.com/tpu/docs/colabs)
- Colab now offers only TPU v5e-1 and v6e-1 per the same blogger. — [Chloe Chia](https://chloechiaw.github.io/two-weeks)

### Inferences (ESTIMATES)
- A v5e chip peaks around 197 bf16 TFLOPs (Google spec, from my background knowledge, not fetched); eight chips for a 124M model at realistic 30-40% MFU would be on the order of several hundred thousand tokens/s, i.e. 20-40x the T4. Even at a pessimistic 10% MFU it is several-fold. At 20 h/week and 300k tok/s that is about 21B tokens/week, which would dwarf the GPU path. This is a large extrapolation with no Kaggle measurement behind it; nanoGPT on TPU needs bf16 (supported) and static shapes.
- Cost: you must port the model to JAX (or PyTorch/XLA), the data loader, and checkpointing to HF Hub. A known JAX GPT-2 reference (e.g., modded-nanogpt-style or MaxText) exists but I did not verify one on Kaggle.
- If the port works, TPU is the strongest path to 5B-10B tokens; if not, T4 x2 DDP + compile is the lower-risk path.

### Gaps
- No tokens/s for 124M GPT on Kaggle v5e-8 or v6e-8; unclear which TPU generation is current (v5e-8 per Feb 2026 post vs v6e-8 per an unverified May 2026 comment); PyTorch/XLA maturity on Kaggle not checked.

## 5. Time and token arithmetic

### Takeaway
At today's 9k tok/s and 30 GPU-h/week, you reach 2.5B tokens in about 1.6 weeks of additional training, 5B in 4.1 weeks and 10B in 9.3 weeks. A 1.5x speedup plus DDP brings 5B to under 2 weeks.

### Cited Findings
- Baseline: 995M tokens in about 31 GPU-hours (about 8.9k tok/s) — project stats supplied.
- Quota assumption: about 30 h/week — [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); [Modal](https://modal.com/resources/best-free-cloud-gpu-tiers)

### Inferences (computed ESTIMATES; tokens already trained 0.995B; 30 h/week; assumes the full quota is used and no wasted time)
| Scenario | tok/s | tokens/week | extra weeks to 2.5B total | to 5B | to 10B |
|---|---|---|---|---|---|
| Current T4 | 9,000 | 0.97B | 1.5 | 4.1 | 9.3 |
| Tuned single T4 (1.5x) | 13,500 | 1.46B | 1.0 | 2.7 | 6.2 |
| 2xT4 DDP, untuned (1.9x), quota counted as wall-clock | 17,100 | 1.85B | 0.8 | 2.2 | 4.9 |
| 2xT4 DDP + tuning (about 2.8x) | 25,000 | 2.7B | 0.6 | 1.5 | 3.3 |
| TPU v5e-8 (speculative, 20 h/week, 200k tok/s) | 200,000 | 14B | under 1 | under 1 | under 1 |

- If a 2xT4 session counts as 2x quota, the DDP rows are halved in tokens per quota-hour, but wall-clock sessions are still shorter.
- Practical overhead: 9-12 h session boundaries, checkpoint resume, queue/start time, and failed runs; budget 10-20% loss. ESTIMATE.
- 2.5B tokens is about 20 tokens per parameter (Chinchilla-style heuristic from background knowledge; not sourced here).

### Gaps
- Actual weekly quota in your account and whether dual-GPU time is billed double.

## 6. Getting more data tokens cheaply

### Takeaway
I did not research this area in depth (budget used); only the Kaggle storage/CPU figures below are sourced. The practical plan follows from them and your existing uint16 shard format.

### Cited Findings
- Kaggle: about 29-30 GB RAM, 4 vCPUs, /kaggle/working 20 GB per saved version; /kaggle/input read-only for attached datasets. — [aiagentskit](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/) (28 Nov 2026, unverified blog); 20 GB working figure also in [Modal](https://modal.com/resources/best-free-cloud-gpu-tiers)
- Colab free: about 12.7 GB RAM, 2 vCPUs, /content wiped on disconnect. — [aiagentskit](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/)
- Paperspace/Lightning free storage: 5 GB / 50 GB. — [GPUPerHour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)

### Inferences (ESTIMATES)
- Tokens needed: 5B uint16 tokens is 10 GB, 10B is 20 GB; this fits in /kaggle/working only barely at 10B. Better: keep shards on the HF Hub and download or stream a few shards per session (each 1B-token portion is about 2 GB), reading via memmap, deleting finished shards.
- Tokenization cost: GPT-2 BPE with tiktoken on 4 vCPUs runs on the order of 1-3M tokens/s with multiprocessing (my background expectation, unverified), so 1B tokens takes roughly 5-15 minutes of CPU plus parquet download time; run it in a CPU-only Kaggle notebook (no GPU quota is charged for CPU sessions, to my understanding, unverified) and push shards to the Hub, so GPU hours are never spent on tokenization.
- FineWeb-Edu sample-10BT has about 10B tokens and you used 2 files, so you can grow to 10B without changing source; also the larger `sample-100BT` and full dataset are available if you stream.
- Epoch caution: at 2.5-5B tokens, using only about 1B unique tokens means repeating 2.5-5 epochs; moving to fresh shards avoids repetition and probably helps HellaSwag more than any speed work (inference, not sourced).

### Gaps
- I did not verify FineWeb-Edu file sizes, parquet counts, HF Hub rate limits for downloads, or tokenization benchmarks.
- No data on whether Kaggle CPU sessions are quota-free.

## Recommended order of work (synthesis, ESTIMATES)
1. Measure: add a 20-step benchmark with T4 peak 65 TFLOPs; read `kaggle quota` / account settings.
2. Cheap single-GPU wins: torch.compile, vocab padding to 50304, micro-batch 8, `fused=True`, keep SDPA, stay on fp16.
3. 2xT4 DDP with `no_sync` accumulation; test whether quota counts double.
4. Meanwhile, build more shards on CPU-only notebooks and push to the Hub.
5. Consider a JAX/TPU port only if 5B+ tokens is a firm goal after step 3.
