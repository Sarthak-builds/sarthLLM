# SarthLLM: design decisions (full catalogue)

> The decisions below are summarised as ADRs in [`docs/adr/`](adr/README.md). This file keeps the
> long-form explanations (what / why / trade-off) with their original ids. For the index see
> [`designdecisions.md`](designdecisions.md).

Every significant choice in the code, explained: what it is, what problem it solves, and what it costs. Entries follow this pattern:

- **What**: the choice, in plain words
- **Why**: the problem it solves
- **Trade-off**: what you give up, or the alternative

Numbers marked "estimate" were not measured. Setting values live in `metadata.md`.

---

## 1. Data

### D1. FineWeb-Edu, `sample-10BT`
- **What:** web text filtered for educational quality, already deduplicated, taken as a 10-billion-token sample. We use the first 2 parquet files.
- **Why:** with only about 0.5B tokens of budget, quality per token matters. Clean, educational text gives a better model than raw web crawl at the same size.
- **Trade-off:** it has little code, dialogue or creative writing, and it is English only.

### D2. Download the parquet files instead of streaming
- **What:** `download_raw.py` copies the first N files to disk once.
- **Why:** streaming breaks on network drops and rate limits mid-build, and "the first N documents" can vary between runs. Local files make every build repeatable and make resuming fast.
- **Trade-off:** about 4 GB of disk.

### D3. Tokenizer: tiktoken `gpt2`
- **What:** a byte-pair-encoding tokenizer that splits text into 50,257 sub-word pieces.
- **Why:** it never meets an "unknown word" (rare words are split into smaller pieces), the vocabulary is compact, it is exactly the book's and GPT-2's tokenizer (so GPT-2 weights and tools stay compatible), and the implementation is fast.
- **Trade-off:** it handles code whitespace and non-English text inefficiently (more tokens per word).

### D4. `<|endoftext|>` after every document, and `disallowed_special=()`
- **What:** each document gets token 50256 appended. When encoding documents, a literal `<|endoftext|>` inside the text is treated as ordinary text.
- **Why:** documents are packed back to back with no padding, so no compute is wasted, and the marker teaches the model where documents end (it is also how generation knows to stop). Without the second setting, a web page that happens to contain that string would raise an error and crash a long build.
- **Trade-off:** none worth noting.

### D5. Store tokens as `uint16`
- **What:** 2 bytes per token on disk.
- **Why:** the vocabulary (50,257) fits below 65,536, so this halves disk, RAM and transfer time versus 4-byte integers. Only the small window being trained on is converted to `int64`, which PyTorch's embedding layer needs.
- **Trade-off:** a vocabulary above 65,536 would need `uint32`. `meta.json` records the dtype for that reason.

### D6. Shards of about 100M tokens plus `meta.json`
- **What:** the token stream is written as `shard_000.bin`, `shard_001.bin`, and so on, with a manifest.
- **Why:** a crash loses at most one shard of work. The whole 1B-token dataset is never held in RAM. A training budget is just "use the first N shards". Files are easy to upload and retry. A raw `.bin` file has no header, so `meta.json` carries the dtype, tokenizer, token counts and the resume pointer.
- **Trade-off:** slightly more bookkeeping than a single file.

### D7. Atomic file writes (`os.replace`)
- **What:** write to a temporary file, then rename it over the target.
- **Why:** a rename is atomic on the same filesystem, so a crash can never leave a half-written `meta.json` or checkpoint.
- **Trade-off:** briefly needs space for two copies.

### D8. Resume pointer `docs_consumed`
- **What:** the number of documents read so far, including the ones filtered out for being too short, saved only after a shard is completely written.
- **Why:** the pointer and the shards on disk always agree, so a rerun skips exactly what is already done.
- **Trade-off:** at most one shard of work is repeated after a crash.

### D9. Whole documents in each shard, `min_chars` 200
- **What:** shards are cut at document boundaries, and documents under 200 characters are dropped.
- **Why:** very short documents are mostly boilerplate and add noise. Whole documents keep the boundaries simple.
- **Trade-off:** shard sizes vary slightly around 100M.

### D10. `TokenShards`: memory-mapped reading with a size check
- **What:** a class that exposes all shards as one long token stream, reading from disk on demand.
- **Why:** memory mapping lets the operating system load only the pages actually used, so 500M tokens never need to fit in RAM. The check `file size == tokens x 2 bytes` catches a truncated download immediately instead of silently training on a broken file.
- **Trade-off:** random reads from disk, which is fine for our window sizes.

### D11. Sliding windows with shifted targets, stride equal to the window
- **What:** each example is 1,024 consecutive tokens as input and the same tokens shifted by one as the target.
- **Why:** one window gives 1,024 next-token predictions in a single pass. Without overlap, every token is a training target exactly once per epoch, so the model does not see the same text twice, and training windows never share tokens with test windows (no leakage). Overlapping windows would also waste compute on repeated tokens.
- **Trade-off:** fewer total windows than an overlapping scheme.

### D12. Windows may cross shard boundaries
- **What:** the stream is treated as continuous.
- **Why:** shards are consecutive pieces of one stream, so nothing is lost. Treating them separately would drop the tail of every shard.

### D13. Random train/test split of windows, fixed seed, 1%
- **What:** `random_split` with seed 2104 gives 483,399 train and 4,882 test windows.
- **Why:** a test set must contain data the model never trains on. A fixed seed means `evaluate.py` rebuilds exactly the same test set later. About 5M test tokens gives a precise loss estimate.
- **Trade-off:** the split is only leak-free because windows do not overlap (D11).

### D14. One pass over the data (one epoch)
- **What:** each window is trained on once.
- **Why:** repeating data gives diminishing returns for language-model pretraining at this scale, and a single pass keeps train and test loss almost equal. Observed: train 3.90, test 3.85, which shows no overfitting.
- **Trade-off:** more data would help more than repetition (see section 7).

### D15. DataLoader settings: shuffle, `drop_last`, `num_workers=0`
- **What:** shuffled batches, incomplete batches dropped, no worker processes.
- **Why:** neighbouring windows come from similar documents, so shuffling avoids batches that all look alike. Equal-size batches keep the gradient accumulation math exact. Reading memory-mapped windows is cheap, and worker processes add complexity (especially on Windows) for no gain.

### D16. A fixed shuffled order, so resume is exact
- **What:** one seeded permutation of all training windows. Resuming at step N skips the first `N x 256` entries.
- **Why:** the run continues exactly where it stopped, and it still works if you change `micro_batch_size` between sessions.

---

## 2. Model

### M1. GPT-2 small shape: 12 layers, 12 heads, 768 dimensions, 1,024 context
- **What:** the smallest GPT-2 configuration, 124M parameters.
- **Why:** a well-understood reference with published training recipes, it trains on one free T4, and it matches the book. Bigger models do not fit the free compute, and smaller ones are weaker.

### M2. Decoder-only causal transformer
- **What:** the model predicts the next token from the tokens before it.
- **Why:** this single objective trains the model and is also exactly what text generation needs.

### M3. Token embeddings plus learned absolute position embeddings
- **What:** two lookup tables of 768-dimensional vectors, added together.
- **Why:** attention by itself has no notion of word order. The position table tells each token where it sits (positions 0 to 1,023).
- **Trade-off:** the model cannot handle sequences longer than 1,024, and cannot generalize beyond them. Newer models use rotary embeddings (planned for v2).

### M4. LayerNorm, applied before each sublayer (pre-norm), plus a final one
- **What:** LayerNorm rescales each token's 768 numbers to mean 0 and variance 1, then applies a learned scale and shift. We apply it at the start of each residual branch.
- **Why:** activations stay in a stable range, so gradients behave. With pre-norm the main path through the block stays clean, so a 12-layer stack trains stably. The original 2017 design (post-norm) is more fragile and needs careful warmup. The `eps` of 1e-5 avoids dividing by zero.
- **Detail:** the mean and variance are computed in float32, because fp16 can overflow or lose precision there.

### M5. Residual connections
- **What:** `output = input + sublayer(input)`, implemented by a small `Residual` wrapper.
- **Why:** gradients get a direct path back through all 12 layers, which fixes the vanishing-gradient problem of deep stacks. Each block only has to learn a correction to its input. The wrapper lets a block be written as `nn.Sequential`.

### M6. Multi-head causal attention with separate Q, K, V projections
- **What:** each token builds a weighted mix of the values of earlier tokens. The weights come from how well its query matches their keys. There are 12 heads of 64 dimensions, and an output projection mixes the heads.
- **Why:** multiple heads let the model track different relationships at once (for example grammar and topic). Separate `W_query`, `W_key` and `W_value` layers are the most readable form, and match the book.
- **Trade-off:** fusing the three into one matrix is slightly faster. We chose clarity.

### M7. Dividing scores by √head_dim
- **What:** the attention scores are divided by √64 = 8 before softmax.
- **Why:** dot products of larger vectors have larger values. Big scores make softmax nearly one-hot, which gives almost no gradient. The division keeps scores moderate.

### M8. Causal mask
- **What:** scores for later positions are set to minus infinity before softmax, so their weights become exactly 0.
- **Why:** if token i could see token i+1, the model would learn to copy the answer instead of predicting it, and fail at generation.

### M9. Fused `scaled_dot_product_attention`
- **What:** PyTorch's built-in kernel with `is_causal=True`, instead of writing the mask and softmax by hand.
- **Why:** same mathematics (checked against a hand-written version during development), but it processes the scores in tiles and never stores the full 1,024 x 1,024 matrix for every head. The manual version holds about 50M numbers per layer at batch 4 (an estimate), which wastes memory and time on a 16 GB T4.
- **Trade-off:** the individual attention scores are not visible in the code.

### M10. `qkv_bias=True`
- **What:** the Q, K, V layers have bias terms. The book default is off.
- **Why:** the original GPT-2 checkpoints have these biases. Keeping them means our layout matches GPT-2, so loading OpenAI weights or exporting to the Hugging Face format needs no special case.

### M11. Feed-forward network with GELU
- **What:** each token goes through 768 → 3,072 → GELU → 768.
- **Why:** attention moves information between tokens, and the feed-forward network then transforms each token on its own. It holds about two thirds of every block's parameters (4.7M of 7.1M) and so most of the model's capacity. GELU is smooth, so unlike ReLU it has no region where the gradient is exactly zero. We use the tanh approximation, as GPT-2 did.

### M12. Dropout 0.0
- **What:** dropout randomly zeroes activations during training to fight overfitting. We turned it off.
- **Why:** in a single pass over 0.5B fresh tokens there is no overfitting to fight, and dropout would only slow learning. The setting stays in the config for fine-tuning on small datasets.

### M13. Weight tying
- **What:** the output layer (vector to token scores) reuses the token embedding matrix (token to vector).
- **Why:** saves 38.6M parameters (163M → 124M), and links "what a token means" with "how likely it is", which helps small models. GPT-2 does the same.
- **Trade-off:** the shared matrix needs careful initialization (M14).

### M14. Embedding initialization with standard deviation 0.02
- **What:** both embedding tables start with small random values.
- **Why:** PyTorch's default for embeddings has standard deviation 1. With the tied head, the starting logits would be huge (about 28 in size, since the hidden size is 768), and the first loss would be far above ln(50,257) = 10.82, wasting early steps. We measured 10.954 at step 1, which confirms the initialization is right. (The Linear layers already start small by default.)

### M15. Context length 1,024
- **What:** the maximum sequence length.
- **Why:** attention cost and memory grow with the square of the length. 1,024 is GPT-2's value and fits a T4.

### M16. No KV cache yet
- **What:** a KV cache stores each layer's keys and values so that generating a new token only computes that one token.
- **Why it's deferred:** training does not use it. It matters for generation speed, so we add it before building the terminal app.
- **Cost today:** generation recomputes the whole sequence for each new token.

---

## 3. Training

### T1. Next-token cross-entropy loss
- **What:** for every position, the loss is the negative log of the probability the model gave to the true next token, averaged over all positions.
- **Why:** it directly measures what we want. A random guess over 50,257 tokens scores ln(50,257) = 10.82, which is the sanity check for step 1. **Perplexity** is exp(loss): roughly the number of equally likely choices the model is torn between. Ours is 47.

### T2. AdamW optimizer, betas (0.9, 0.95)
- **What:** Adam keeps running averages of each weight's gradient (momentum) and of its squared gradient (a per-weight scale), so every weight gets its own step size. The "W" means weight decay is applied separately from the gradient update.
- **Why:** transformers train far more reliably with adaptive optimizers than with plain SGD. The second beta of 0.95 averages squared gradients over about 20 steps instead of the default 1,000, so the scale estimate follows the changing gradients of large-batch language-model training and avoids spikes. This is the setting used in the GPT-3 paper.

### T3. Weight decay 0.1
- **What:** on every step each weight is also shrunk slightly toward zero: `w ← w − lr x 0.1 x w`.
- **Why:** large weights let the model memorize noise and make training numerically fragile. A gentle pull toward zero acts as a regularizer. "Decoupled" (AdamW) matters: in plain Adam an L2 penalty gets distorted by the adaptive scaling, while AdamW applies the shrink cleanly. The value 0.1 is the common choice for GPT-style training.

### T4. Weight decay only on matrices
- **What:** parameters with two or more dimensions (weight matrices and embeddings) get decay. Biases and LayerNorm scale and shift (one dimension) get none.
- **Why:** biases and LayerNorm parameters are few and need to move freely. Decaying them gains no regularization and can hurt. Verified: 74 tensors with decay (124,318,464 values) and 122 without (121,344 values).

### T5. Peak learning rate 6e-4
- **What:** the learning rate is the size of each update. Too high and training diverges, too low and it crawls.
- **Why:** 6e-4 is the GPT-3 paper's value for a 125M model. Our loss decreased smoothly with no spikes.

### T6. Warmup for 100 steps
- **What:** the learning rate climbs linearly from nearly 0 to the peak.
- **Why:** at the start the weights are random, the gradients are large (our norm was 8) and Adam's running averages are still unreliable. A full learning rate immediately can throw training off. Warmup lets the optimizer settle first.

### T7. Cosine decay to 10% of the peak
- **What:** after warmup the learning rate follows a smooth half-cosine curve down to 6e-5.
- **Why:** large steps make fast early progress, and small steps at the end let the weights settle into a lower loss. A constant rate leaves noise in the final weights. The schedule is a pure function of the step number, so resuming only needs the step counter.

### T8. 262,144 tokens per step, reached by gradient accumulation
- **What:** one optimizer step uses 256 windows. The GPU only holds 4 at a time, so it runs 64 micro-batches and adds up their gradients (each loss is divided by 64).
- **Why:** the gradient from a big batch is much less noisy, and language-model recipes use about 0.1M to 1M tokens per update. Summing the divided gradients gives the same result as one big batch, without the memory.
- **Detail:** micro-batch size only changes speed and memory, not results. We chose 4 (8.3 GB peak). A micro-batch of 8 would need roughly 14 GB or more (an estimate, not tested).

### T9. Gradient clipping at 1.0
- **What:** if the overall gradient length exceeds 1.0 it is scaled down to 1.0.
- **Why:** a single odd batch can produce a huge gradient that wrecks the weights (a loss spike). Observed: the norm was about 8 at the start and about 0.4 to 0.5 later, so clipping is now inactive but stands guard.

### T10. fp16 mixed precision with a gradient scaler
- **What:** matrix multiplications run in 16-bit numbers, while the weights and optimizer stay in 32-bit. `GradScaler` multiplies the loss by a large factor before the backward pass and divides the gradients afterwards.
- **Why:** 16-bit halves memory and uses the T4's tensor cores, typically several times faster for matrix math. But fp16 has a narrow range, and tiny gradients would round to zero (underflow). The scaler keeps them representable, skips any step where numbers overflowed, and adjusts the factor. The T4 has no bf16 support, which would not need a scaler. Autocast keeps sensitive operations (softmax, LayerNorm statistics, the loss) in 32-bit.

### T11. Fused AdamW
- **What:** one GPU kernel performs the whole update.
- **Why:** faster than looping over parameters. It only works on CUDA tensors, so the optimizer is built after the model is moved to the GPU.

### T12. Evaluation every 250 steps, with a text sample, and `best.pt`
- **What:** test loss on 20 batches, a 40-token generated sample, and the weights saved whenever test loss improves.
- **Why:** a cheap, regular progress check. Text samples reveal problems that the loss number hides. `best.pt` (weights only, 498 MB) is the release candidate.
- **Trade-off:** 20 batches is a noisy estimate (about 80 windows), which is why the final evaluation uses the full split.

### T13. One seed (2104) for everything
- **What:** the initial weights, the split and the shuffle all derive from it.
- **Why:** reproducibility. The same seed gives the same test set when evaluating later.

### T14. Append-only `metrics.jsonl`
- **What:** one JSON line per logged step.
- **Why:** survives crashes, is easy to read by script, and feeds the loss curve for the model card.

### T15. Stop on a non-finite loss, without saving
- **What:** if the loss becomes NaN or infinite the run exits.
- **Why:** the last good checkpoint stays untouched instead of being overwritten by a broken state.

### T16. One GPU read per step
- **What:** the step loss is accumulated on the GPU and read back once.
- **Why:** reading a value to the CPU forces the GPU to finish its work, so doing it every micro-batch would slow training.

---

## 4. Reliability and operations

### R1. What a checkpoint contains
- **What:** model, optimizer, gradient scaler, step, tokens seen, best test loss, and both configs.
- **Why:** Adam's running averages are part of the training state. Resuming without them causes a visible loss bump. The configs let resume verify it is continuing the same experiment.

### R2. Atomic saves, newest two kept, corrupt-file fallback
- **What:** checkpoints are written to a temporary file and renamed. The two newest are kept, and loading tries the newest first, then the older one.
- **Why:** a crash during a save cannot destroy the previous checkpoint, and one corrupt file does not end the run.

### R3. Locked settings on resume
- **What:** resume refuses to continue if `max_tokens`, `test_ratio`, `tokens_per_step`, `max_steps`, `peak_lr`, `min_lr`, `warmup_steps`, `weight_decay` or `seed` changed, or if the model config changed.
- **Why:** any of those would silently produce a different schedule or data order than the one the checkpoint belongs to.
- **Detail:** `micro_batch_size`, time limits and upload timing may change freely.

### R4. Checkpoints stored in a private Hugging Face repo
- **What:** `hub_sync.py` uploads the newest checkpoint about every 60 minutes and at session end, and the next session downloads it.
- **Why:** Kaggle's disk disappears after each session, so a 14.5-hour run cannot otherwise continue.

### R5. Retries with exponential backoff
- **What:** a failed network call is retried after 5, 10, then 20 seconds.
- **Why:** transient network errors are normal on shared infrastructure, and most clear up in seconds.

### R6. Pulling fails loudly, pushing never does
- **What:** at startup, a bad or read-only token stops the run immediately. During training, a failed upload only prints a warning.
- **Why:** it is better to fail in the first minute than after 8 hours. But a failed upload in the middle must not kill hours of progress, since the next upload retries.

### R7. Safe uploads
- **What:** the new checkpoint is uploaded before old ones are deleted, a newer remote checkpoint is never overwritten, and the repository history is squashed afterwards.
- **Why:** there is always at least one checkpoint, stale local files cannot erase real progress, and old file versions do not pile up in storage.

### R8. Time limit and signal handling
- **What:** training stops itself at `max_runtime_minutes` (500). SIGTERM and Ctrl+C take the same save-and-exit path.
- **Why:** Kaggle ends sessions at about 9 hours without time to save. Stopping at 8 hours 20 minutes leaves time for setup and the final upload.

### R9. Count the step immediately after the optimizer update
- **What:** the step counter is incremented right after `scaler.update()`.
- **Why:** if an interrupt arrived later in the step, a checkpoint saved with the old step number would train that step twice after resume.

### R10. Typed config overrides, unknown keys rejected
- **What:** `--set key=value` converts values to the YAML default's type, and unknown keys are an error.
- **Why:** PyYAML reads `3e-4` as a string (floats need a dot), and a mistyped key would otherwise be ignored silently.

### R11. A thin notebook and a pinned tag
- **What:** the Kaggle notebook only sets the token, clones the repo at a tag, installs, downloads data and runs one command.
- **Why:** all logic lives in version-controlled code, so a run is reproducible and the tag records exactly which code produced which model.

---

## 5. Evaluation

### E1. Test loss and perplexity on the full held-out split
- **What:** the same windows excluded from training, with the model in evaluation mode and no gradients.
- **Why:** it is the standard measure of how well the model predicts unseen text, and it is comparable between runs.

### E2. HellaSwag
- **What:** the model sees a story start and four endings, and picks the ending it finds most likely, measured as the average log-probability of the ending's tokens. We report `acc` (sum) and `acc_norm` (per-token average, fair to long endings).
- **Why:** it measures common-sense continuation, and random guessing is 25%. The standard error is about ±0.45% on all 10,042 examples, so smaller differences are noise.

### E3. Greedy and sampled text samples
- **What:** greedy always picks the best token. Temperature scales randomness (below 1 safer, above 1 wilder). Top-k allows only the k most likely tokens.
- **Why:** reading real output catches problems that numbers hide, such as repetition loops.

---

## 6. Engineering practices

### P1. `uv`, `pyproject.toml` and a `src/` layout
- **Why:** one reproducible environment with a lockfile. The `src/` layout forces imports through the installed package, which catches packaging mistakes early.

### P2. Separation of concerns
- **What:** reading shards, windowing, splitting and batching are separate pieces. Hub sync is separate from the training loop. Importable code is separate from scripts.
- **Why:** each piece can be tested, replaced or reused alone, and the instruction-tuning stage can reuse most of it.

### P3. Single source of truth
- **What:** model shape in `config.py`, training settings in `train.yaml`, derived numbers computed instead of copied, and the configs stored inside checkpoints.
- **Why:** a number that lives in two places will eventually disagree with itself.

### P4. Descriptive names and a one-line header per file
- **Why:** code is read far more often than written, and the book's style makes it easy to follow chapter by chapter.

### P5. Git tags tied to results
- **Why:** a result without the code that produced it cannot be reproduced.

---

## 7. Considered and deferred or rejected

| Idea | Decision | Reason |
|---|---|---|
| Post-norm layers | Rejected | pre-norm trains deeper stacks more stably |
| Fused QKV projection | Deferred | separate layers are more readable, the speed gain is small |
| Hand-written attention scores | Rejected for training | memory and speed on a T4 (the hand-written version was only used to verify) |
| KV cache | Deferred | not needed for training, required before the CLI |
| Training on more data (about 2.5B tokens) | Deferred | about 59 more GPU-hours for a modest gain, and it would break a fair v1/v2 comparison |
| RLHF / PPO | Skipped | the model's limit is capability, not style |
| Continued pretraining on code | Dropped | narrow text tasks suit a 124M model better |
| Llama-style v2 (RMSNorm, rotary positions, grouped-query attention, SwiGLU) | Planned | after v1 is released, trained on the same data for a fair comparison |

---

## 8. Glossary

| Term | Meaning |
|---|---|
| Token | a piece of text (a word or part of one) mapped to an integer id |
| Embedding | a learned vector that represents a token |
| Logits | the raw score for every vocabulary token at one position |
| Softmax | turns scores into probabilities that sum to 1 |
| Epoch | one full pass over the training data |
| Perplexity | exp(loss), roughly the number of equally likely choices |
| Gradient | the direction and size by which each weight should change |
| Learning rate | how far each update moves the weights |
| Micro-batch | the windows processed in one forward/backward pass |
| Gradient accumulation | summing gradients over several micro-batches before one update |
| Checkpoint | a saved snapshot of the full training state |
| Memory map | reading a file on demand without loading it all |