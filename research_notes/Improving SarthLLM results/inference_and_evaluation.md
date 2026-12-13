# Inference-time improvements and evaluation for a 124M model (SarthLLM)

Research date: 2026-12-12. About 16 tool calls. Many sources are secondary or partial; items I could not source are in Gaps. The standard-error arithmetic is mine (labelled as such), not from a source.

## 1. Decoding for small, under-trained models

### Takeaway
Pure greedy decoding loops by construction, and the cited sources agree on this. The cheapest fix is truncated sampling (min-p or top-p) at moderate temperature, plus a loop guard (DRY or no-repeat-ngram) in place of, or in addition to, the CTRL repetition penalty. Contrastive search is the main deterministic alternative. No source I found gives tuned settings for a 124M model specifically, so the defaults below are inferences to be A/B tested.

### Cited Findings
- Nucleus sampling paper: likelihood-maximising decoding yields text that is "bland and strangely repetitive". Decoding choice alone can greatly change quality for the same model. Nucleus sampling samples from a dynamic truncated nucleus to keep diversity while cutting the unreliable tail. The abstract does not state the p value used. — [Holtzman et al. 2019, arXiv 1904.09751](https://arxiv.org/abs/1904.09751)
- Hugging Face docs: greedy is the default, works for short outputs, and "breaks down when generating longer sequences because it begins to repeat itself". Sampling reduces repetition. Beam search is "best suited for input-grounded tasks" (captioning, speech recognition), not open-ended generation. — [HF generation strategies docs (v5.27)](https://huggingface.co/docs/transformers/generation_strategies)
- Contrastive search (HF blog): greedy output loops visibly, nucleus sampling avoids repetition but drifts semantically off the prefix, and contrastive search was described as fluent and coherent. The example settings are k=4, alpha=0.6, with GPT-2 Large and OPT-1.3B; alpha=0 reduces to greedy. It was demonstrated on GPT-2 Large, not small. — [HF blog: introducing contrastive search](https://huggingface.co/blog/introducing-csearch)
- Min-p: a base probability threshold scaled by the top token's probability, so the cutoff is loose when the model is uncertain and tight when it is confident. The paper argues top-p admits too many low-probability tokens at high temperature. It was evaluated on GPQA, GSM8K and AlpacaEval Creative Writing (large instruct-era models, not 124M) and published at ICLR 2025. — [Min-p, arXiv 2407.01082](https://arxiv.org/html/2407.01082v8)
- Typical sampling: picks tokens whose information content is close to the model's conditional entropy. Tested on summarization and story generation. It gives quality competitive with nucleus/top-k and "consistently reduces degenerate repetitions". — [Meister et al., arXiv 2202.00666](https://arxiv.org/abs/2202.00666)
- DRY sampler: penalises a token if it would extend the end of the context into a sequence that already occurred earlier. The penalty grows exponentially with repeated-sequence length, so ordinary text is mostly untouched. The author recommends multiplier 0.8, base 1.75, allowed_length 2. Defaults are off (multiplier 0). Default sequence breakers are newline, colon, quote and asterisk. The PR describes this for transformers-based loaders. — [oobabooga/text-generation-webui PR 5677](https://github.com/oobabooga/text-generation-webui/pull/5677) (I read only the first 100k of 106k characters.)
- The DRY design is credited to p-e-w and was ported to KoboldCpp. I could not locate the llama.cpp PR itself. — [llama-cpp-2 Rust binding docs](https://docs.rs/crate/llama-cpp-2/0.1.91/source/src/sampling.rs)

### Inferences
- Greedy loops on a 995M-token, loss 3.59 model are expected, not a bug. The model puts high probability on its own recent context, which is the mechanism DRY targets. The two loops quoted in the brief ("is the capital of the country" and "the first humans to be identified as") are exactly the repeated n-gram pattern that no-repeat-ngram or DRY blocks.
- Proposed demo defaults (untested, to be A/B tested): temperature 0.7 to 0.8; min-p 0.05 (try 0.05 to 0.1), or top-p 0.9 with top-k 40; repetition penalty lowered from 1.1 to about 1.05 to 1.1, or replaced with DRY (multiplier 0.8, base 1.75, allowed_length 2) or a no-repeat-ngram of about 3 to 4 tokens. For a "deterministic" demo mode use contrastive search (k=4, alpha=0.6) rather than greedy or beam.
- A CTRL-style penalty is a blunt tool: it penalises every previously seen token, including common function words, which can hurt fluency and push the model into odd synonyms. An n-gram-level guard (DRY or no-repeat-ngram) targets only actual loops. This is my reasoning from how the methods are defined, not a measured result on this model.
- No decoding setting fixes factual wrongness. Sampled text "fluent but factually wrong" is a model-knowledge limit (see section 6). Lower temperature or truncation can raise the chance of the most-probable answer but cannot add knowledge the model lacks.
- Cheap local test protocol (inference): generate 50 to 100 prompts x several settings, count the fraction of outputs with a repeated 4-gram, and compare via a small blind side-by-side. This costs minutes on a T4.

### Gaps
- No paper or practitioner source found that reports tuned decoding settings for GPT-2-small-sized models specifically. All cited methods were validated on larger models or other tasks.
- No source for Mirostat in this session (not searched). No source verifying the exact HF parameter names or defaults for min_p, typical_p, no_repeat_ngram_size or penalty_alpha; the docs page fetched did not list them.

## 2. Cheap quality boosters without retraining

### Takeaway
Checkpoint averaging is the one real "free weights" win, but only if intermediate checkpoints exist and the gain is small (about 0.02 to 0.05 nats in the original paper). Prompt format, stop sequences and light retrieval help the demo more than they help any measured score.

### Cited Findings
- LAWA ("Early Weight Averaging meets High Learning Rates for LLM Pre-training"): averaging the latest checkpoints in a rolling window gives lower validation loss than the original run and EMA. For GPT-2 small (125M) on OpenWebText: original 2.963, EMA 2.949, SWA 2.952, LAWA 2.917. Gains are larger with high learning rates and widely spaced checkpoints. — [arXiv 2306.03241](https://arxiv.org/pdf/2306.03241) (as summarised in search results; I did not read the full paper)
- Dissent: a 2026 paper states uniform averaging beats EMA for pre-training, and another 2026 paper found the benefit depends on scheme and window, with a long SWA-style average worse than the raw final iterate. — [arXiv 2605.26484](https://arxiv.org/pdf/2605.26484), [arXiv 2609.25482](https://arxiv.org/pdf/2609.25482) (search-result summaries only; not verified)
- Karpathy's build-nanogpt README says reproducing the 124M model takes about 1 hour and about $10 on a rented cloud GPU, so this model class is cheap to retrain if retraining is ever allowed. — [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt)

### Inferences
- If the training run saved the last N checkpoints (and the learning rate had not fully decayed), a uniform average of the last few is a free test: run the held-out loss on 200 windows for the final and averaged weights and keep the better. Expect a small effect at best. If the cosine schedule already decayed to near zero, averaging gains are likely smaller, because the cited gains are strongest with high learning rates. (My reading of the LAWA claim.)
- Few-shot or prompt-format tricks: not sourced in this session. Reasoning only: base models at this scale continue patterns, so a short pattern prefix (for example "Q: ... A:" repeated, or a Wikipedia-style opening like "The capital of France is") steers them better than instructions. Test with HellaSwag-style or LAMBADA-style checks rather than anecdotes.
- Retrieval grounding for factual prompts (stuff a retrieved passage in the prompt) is the only route to correct facts without retraining. A 124M model has a 1024-token window if GPT-2-like; verify this in the config. It will copy or paraphrase passages poorly but better than recalling them.
- Stop sequences, a max-length cap and a "cut at last full sentence" post-process are cheap and improve perceived quality, with no measurable effect on benchmarks.

### Gaps
- No source found measuring few-shot prompting or retrieval on 124M models.
- Unknown whether the SarthLLM run saved intermediate checkpoints; check the repo.

## 3. Evaluation that is meaningful at 124M

### Takeaway
HellaSwag on 500 examples (standard error about 2 points) cannot detect a 1 to 2 point change. Run the full 10,042 examples (standard error about 0.5 points), and add LAMBADA, PIQA, ARC-Easy and SciQ, where 124M-class models score clearly above chance. WinoGrande and MMLU-style tasks are near chance at this size.

### Cited Findings
- HellaSwag validation has 10,042 examples. — [Rowan/hellaswag dataset card](https://huggingface.co/datasets/Rowan/hellaswag)
- Pythia-160M under lm-evaluation-harness: HellaSwag acc 0.2872 +/- 0.0045, acc_norm 0.3082 +/- 0.0046. — [davidhornshaw/pythia_160m_eval](https://huggingface.co/davidhornshaw/pythia_160m_eval/blob/main/README.md)
- Pythia paper table for 160M: LAMBADA (OpenAI) about 0.37 to 0.40, PIQA about 0.63, ARC-Easy about 0.455 to 0.46; versions of the paper differ. — [Pythia, arXiv 2304.01373](https://arxiv.org/pdf/2304.01373)
- Public GPT-2 124M zero-shot (via a reproduction model card's baseline table): arc_easy 0.396, hellaswag 0.312, piqa 0.622, lambada_openai acc 0.309. The same card reports 0.290 HellaSwag for its own from-scratch 124M model. This is a secondary source and I could not confirm which metric (acc or acc_norm) each number is. — [submarat/gpt2-small-fineweb-edu-10b](https://huggingface.co/submarat/gpt2-small-fineweb-edu-10b)
- SmolLM-135M (SmolLM2 card, evaluated with lighteval): HellaSwag 41.2, ARC average 42.4, PIQA 68.4, MMLU cloze 30.2, CommonsenseQA 32.7, TriviaQA 4.3, WinoGrande 51.3, OpenBookQA 34.0. SmolLM2-135M: HellaSwag 42.1, ARC 43.9, PIQA 68.4, WinoGrande 51.3, trained on 2 trillion tokens. — [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- lm-evaluation-harness computes the standard error of a mean metric as sample standard deviation (Bessel-corrected) divided by sqrt(n); bootstrap is used for some other metrics. — [lm_eval/api/metrics.py](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/metrics.py)
- The task guide lists `acc` and `acc_norm` ("length-normalized accuracy"). The two pages I fetched did not describe `acc_norm_bytes`. — [task_guide.md](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md)

### Inferences (arithmetic is mine)
- Binomial standard error is sqrt(p(1-p)/n). At p = 0.32: n = 500 gives about 0.021 (matches your reported 0.02); n = 10,042 gives about 0.0047.
- Detecting a difference of d between two models on independent examples at roughly 95% confidence needs about 2 x p(1-p) x (1.96/d)^2 examples. For p = 0.32: d = 2 points needs about 4,200 examples; d = 1 point needs about 16,700, which exceeds HellaSwag's 10,042. A paired comparison on the same examples (McNemar-style or paired bootstrap) reduces this because the two models' errors are correlated, so full HellaSwag is enough for about 1.5 to 2 points unpaired and probably around 1 point paired. Run paired tests to claim small improvements.
- Reference placement: SarthLLM's 0.306 acc_norm on 500 examples is statistically indistinguishable from Pythia-160M (0.308) and GPT-2 124M (about 0.31 in the secondary source), and well below SmolLM-135M (0.41), which saw about 2T tokens versus 1B. The brief's 0.32 acc and 0.306 acc_norm sit within about 1 standard error of those baselines. The honest claim is "comparable to GPT-2 small and Pythia-160M class", not better.
- Be careful comparing across harnesses: SmolLM numbers come from lighteval, Pythia and GPT-2 from lm-eval; prompt formats and normalisation can differ by a few points.
- Why normalisation matters (my reasoning; the exact byte-normalised definition was not found in sources): raw acc favours short continuations because summed log-likelihood decreases with length. Token-length acc_norm divides by token count, so results depend on the tokenizer; byte-length normalisation divides by characters or bytes and is comparable across tokenizers. Report which one you use. When comparing with GPT-2 or Pythia (both use BPE variants but different vocabularies), prefer the byte-normalised figure, and keep the same metric on both sides.
- Perplexity comparability (my reasoning): loss in nats per token is not comparable across tokenizers or datasets. Your 3.59 / 36.3 on FineWeb-Edu is not comparable to GPT-2's WebText or OpenWebText figures such as the 2.9 nats in the LAWA paper. Convert to bits per byte on a shared held-out text if a cross-model comparison is wanted (the harness exposes `bits_per_byte`, per the metrics file). Also note that 3.628 on 200 windows vs 3.59 test loss are consistent with sampling noise.
- Suggested suite (inference from the reference tables): HellaSwag full, ARC-Easy, PIQA, LAMBADA, SciQ, BLiMP. Report WinoGrande and OpenBookQA but expect near chance (SmolLM-135M gets 51.3 on WinoGrande, where chance is 50). ARC-Challenge and MMLU are near chance and give no signal at 124M. (Chance levels from task design, not sourced here.)

### Gaps
- Could not confirm GPT-2 124M numbers for each task from a primary lm-eval results table.
- Exact definition and availability of `acc_norm_bytes` in lm-evaluation-harness not found.
- Did not look up BLiMP, SciQ or LAMBADA numbers for 124M models.

## 4. Running the full evaluation cheaply

### Takeaway
A 124M model's multiple-choice evals are small enough for a free Kaggle T4 in well under an hour in fp16; CPU is workable overnight. I found no measured harness timings, so the estimates are mine.

### Cited Findings
- Kaggle free GPU: secondary sources agree on a session cap of about 12 hours and a weekly GPU quota of roughly 30 hours (users report 30 to 41), usually T4 (sometimes a pair). The reset time and exact quota vary by source and a queue is possible. Check the account page for the real number. — [aimultiple free cloud GPU](https://aimultiple.com/free-cloud-gpu), [Packt Kaggle Book](https://packtpub.com/en-bg/product/the-kaggle-book-9781801817479/chapter/working-and-learning-with-kaggle-notebooks-4/section/getting-the-most-out-of-notebooks-ch04lvl1sec17) (weak sources)
- Karpathy's build-nanogpt ships its own `hellaswag.py`, which is a lightweight path to the full HellaSwag. — [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt)

### Inferences
- HellaSwag is 10,042 x 4 = about 40k short sequences; ARC-Easy, PIQA and LAMBADA are each a few thousand. Rough compute is small: a 124M forward pass on a T4 at batch size 32 to 64 in fp16 should clear this in minutes per task. (Estimate, not measured.) On a laptop CPU the same would be roughly 10 to 50x slower, which is still feasible as an overnight job.
- Practical order: install lm-evaluation-harness on Kaggle, load the Hub checkpoint with `--model hf`, `--batch_size auto`, `--dtype float16`, and run the full task list in one session. Use `--limit` only for smoke tests, since limited runs give a high standard error. Save the JSON for citing.
- To confirm that the project's custom evaluation matches the harness, run both on 500 shared examples and compare; any difference of more than about 1 point would indicate a prompt-format or normalisation mismatch.

### Gaps
- No published wall-clock numbers for lm-evaluation-harness on a 124M model were found.
- No official Kaggle documentation page was retrieved; the quota figures are from secondary sources.

## 5. Serving speed on CPU

### Takeaway
Do not expect a large win from quantization by default. At 124M the model is small and the slow parts are probably Python overhead, Docker CPU limits and thread settings, so profile first. I found no GPT-2-124M tokens/s figures from any source.

### Cited Findings
- ONNX Runtime int8 on Xeons: Microsoft reported up to 6x speedup for BERT, RoBERTa and GPT-2 on a VNNI machine, smaller on AVX2, with model size reduced almost 4x. Not reported as tokens/s. — [Microsoft Azure / Medium](https://medium.com:443/microsoftazure/faster-and-smaller-quantized-nlp-with-hugging-face-and-onnx-runtime-ec5525473bb7) (2021-era source; server CPUs)
- Quantization benefit depends on CPU dot-product support (a study found cores without the instruction lost speed), and one ONNX Runtime dynamic int8 test was slower than FP32 on a Mac mini M4 Pro (2.09x the latency). — [arXiv 2609.16085](https://arxiv.org/pdf/2609.16085), [arXiv 2609.28974](https://arxiv.org/pdf/2609.28974) (search-result summaries; not read in full)
- llama.cpp's `llama-bench` reports prompt processing (pp512) and token generation (tg128) in tokens/s; use `-ngl 0` for CPU-only. I found no published GPT-2 124M number. — [llama-bench README](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/tools/llama-bench/README.md)

### Inferences
- Your measured 3 to 10 s per short generation is much slower than a 124M model should need. A rough compute bound (my estimate): about 250 MFLOPs per token, which a modern laptop CPU can do at tens to a few hundred tokens/s even in plain fp32 PyTorch. A 3 to 10 s generation of about 50 to 100 tokens means roughly 10 to 30 tokens/s, which suggests overhead: Docker CPU or thread limits, `torch.set_num_threads`, per-step Python cost, or the repetition-penalty and top-k code running on the CPU each step. Check these before changing the model format.
- Ranked by expected effort-to-gain: (1) set torch threads to physical cores and give the container the CPUs; (2) make sure the KV cache is actually used and that sampling ops run on the logits vector only; (3) `torch.inference_mode()` and `torch.compile` (gain uncertain for a short-lived process because of compile time; unsourced); (4) PyTorch dynamic int8 on Linear layers, easy to try, quality to be checked via held-out loss; (5) llama.cpp GGUF export, which supports GPT-2, only worthwhile if you want a single C++ binary or a browser/WASM route; I did not verify GPT-2 GGUF support in this session.
- Worth it? Only if the live demo latency is the bottleneck. For a free demo, moving the base model to a free Hugging Face Space or running the demo on a T4 notebook may be simpler than optimising CPU kernels. Keep any quantised variant clearly labelled, and re-run loss and HellaSwag on it before claiming parity.

### Gaps
- No tokens/s measurement for GPT-2-124M or similar on laptop CPUs from any source.
- No source for `torch.compile` effects on CPU for small models.

## 6. Honest framing

### Takeaway
At 124M parameters and about 1B tokens, the model is a fluent-text generator with weak world knowledge. Decoding and evaluation changes make it look cleaner and measure more reliably, but they cannot add facts, reasoning or instruction following.

### Cited Findings
- SmolLM2 card: even SmolLM-135M, trained on far more data (about 2T tokens for SmolLM2), scores TriviaQA 4.1 to 4.3, WinoGrande 51.3 (chance level is 50), MMLU cloze about 30 to 31 (near the 25 chance floor for 4 options), and the card warns outputs "may not always be factually accurate or logically consistent". — [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- Pythia-160M's HellaSwag acc_norm is about 0.31 and GPT-2 124M's is about 0.31 (secondary source), so SarthLLM's 0.306 is in line with that class. — [Pythia-160M eval card](https://huggingface.co/davidhornshaw/pythia_160m_eval/blob/main/README.md)
- Holtzman et al. and the HF docs both state that greedy/likelihood decoding degenerates into repetition, which is a decoding property and not necessarily a sign of a broken model. — [arXiv 1904.09751](https://arxiv.org/abs/1904.09751), [HF docs](https://huggingface.co/docs/transformers/generation_strategies)

### Inferences
- Can claim (supported by the numbers above): a from-scratch 124M GPT-2-class model with test loss 3.59 on FineWeb-Edu, HellaSwag in the GPT-2-small / Pythia-160M range, fluent sampled text, a complete reproducible pipeline.
- Cannot claim: factual accuracy ("The capital of France" answered wrongly is a knowledge limit; SmolLM2-135M, trained on about 2T tokens versus your 1B, still scores about 4% on TriviaQA), reasoning, instruction following, or any improvement larger than the noise (about 2 points at n=500).
- Cannot be fixed by inference tricks: factual recall, long-range coherence, benchmark scores above the base capability (decoding does not change loglikelihood-based multiple-choice scores at all, since those use scores of fixed continuations, not generated text). Only more or better data, more training tokens, or a bigger model changes these.
- The Editor mode losing to copy-the-input (CER 0.385 vs 0.033) is consistent with this: the model rewrites input it should copy. The guard that returns the input is a legitimate product behaviour, but report the guarded output honestly as "mostly copying", and compare the unguarded CER separately. Reporting both numbers and the guard's trigger rate would keep the claim accurate.
- Report evaluation numbers with standard errors, name the harness and metric (acc vs acc_norm vs byte-normalised), the number of examples and the date, and avoid cross-tokenizer perplexity comparisons.

### Gaps
- No source that quantifies what a 124M, 1B-token model can do on the specific tasks the project demos (cleanup, QA); it is an inference from the benchmark scale.
