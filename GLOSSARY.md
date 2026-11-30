# SarthLLM

A small GPT-2-style language model built from scratch, together with the data, training, evaluation
and instruction-tuning vocabulary used to describe it.

## Language

### Data

**Document**:
One FineWeb-Edu web page of text, the unit that is tokenized and ended with an **End-of-text token**.
_Avoid_: sample, row, page

**Token**:
A piece of text, a word or part of one, mapped to an integer id by the **Tokenizer**.
_Avoid_: word, subword

**Tokenizer**:
The GPT-2 byte-pair-encoding vocabulary of 50,257 **Tokens** that turns text into ids and back.

**End-of-text token**:
The special **Token** (id 50256) appended after every **Document** and after every SFT response, so the model learns where text ends.
_Avoid_: EOS, stop token

**Shard**:
One binary file of about 100M consecutive **Tokens**, always cut at a **Document** boundary; the dataset is a set of shards.
_Avoid_: chunk, part

**Manifest**:
The `meta.json` file that describes the **Shards**: token counts, dtype, tokenizer and the resume pointer.

**Window**:
A run of 1,024 consecutive **Tokens** taken from the **Shard** stream without overlap, used as one training or test example.
_Avoid_: sequence, sample, chunk

**Split**:
The seeded 99% / 1% division of **Windows** into **Train windows** and **Test windows**.

**Test window**:
A **Window** the model never trains on, used for held-out loss and as the source text for SFT test examples.
_Avoid_: validation window

**Token budget**:
The number of **Tokens** a run is allowed to consume (500M); the dataset is larger than the budget.

### Model

**Base model**:
The pretrained 124,439,808-parameter GPT-2-small-shaped network, before any instruction tuning.
_Avoid_: foundation model, SarthLLM-base (only as a release name)

**Block**:
One of the 12 repeated transformer layers: attention then feed-forward, each wrapped in a **Residual** connection with pre-norm.
_Avoid_: layer (ambiguous with `Linear` layers)

**Weight tying**:
Sharing one matrix between the token embedding and the output head.

**Context length**:
The maximum number of **Tokens** the model can attend to at once: 1,024.
_Avoid_: sequence length, max length

**Logits**:
The raw score the model assigns to every **Token** at one position, before softmax.

### Training

**Micro-batch**:
The few **Windows** (4) processed in one forward and backward pass.

**Step**:
One optimizer update, made from 256 **Windows** (262,144 **Tokens**) by accumulating gradients over 64 **Micro-batches**.
_Avoid_: iteration, batch

**Run**:
One complete training effort identified by a name and a git tag, such as `run-001`, possibly spanning several **Sessions**.

**Session**:
One continuous Kaggle GPU notebook execution (about 9 hours, ephemeral disk) that advances a **Run** and then stops.
_Avoid_: job, epoch

**Checkpoint**:
A saved snapshot of the full training state (model, optimizer, scaler, step, configs) from which a **Run** can resume.
_Avoid_: save, snapshot

**Best model**:
The `best.pt` weights-only file written whenever test loss improves; the release candidate.

**Runs repo**:
The private Hugging Face model repository that stores **Checkpoints** between **Sessions**.

**Locked setting**:
A configuration value that defines the learning-rate schedule or data order and so must not change when resuming a **Run**.

### Evaluation

**Held-out loss**:
Next-token cross-entropy on the **Test windows**.
_Avoid_: validation loss

**Perplexity**:
`exp` of the **Held-out loss**: roughly the number of equally likely next **Tokens** the model is torn between.

**HellaSwag**:
A common-sense benchmark where the model picks the most likely ending among four; random guessing scores 25%.

**acc / acc_norm**:
HellaSwag accuracy using total log-probability of an ending, and using per-token average log-probability of an ending.

**Subset evaluation**:
An evaluation on fewer **Test windows** or HellaSwag examples than the full split, always labelled as such.

### Instruction tuning

**SFT**:
Supervised fine-tuning: continuing training of the **Base model** on prompt and response pairs with loss on the response only.
_Avoid_: instruction fine-tuning (use only in prose), alignment

**Editor**:
The SFT model that turns messy English text into clean text; the project's only instruction-tuned target.
_Avoid_: assistant, chatbot

**Cleanup task**:
One of `punctuation`, `typos`, `spacing`, `combined` or `identity`, each defined by how its input is corrupted.
_Avoid_: skill, category

**Corruption**:
A seeded, reproducible damage applied to clean text to produce the input of a **Cleanup task**.
_Avoid_: augmentation, noise injection

**Identity example**:
An SFT example whose input is already clean and whose target is the same text; it trains the model not to over-edit.

**Over-edit rate**:
The share of **Identity examples** for which the model's output differs from its input.

**Response mask**:
The rule that only response **Tokens** contribute to the SFT loss.

**Baseline**:
A trivial reference system (copy the input, or a rule-based fixer) reported next to the **Editor** so its numbers mean something.

### Project

**Artifact**:
A generated, gitignored output of a stage (shards, checkpoints, evaluation JSON, samples) kept under `artifacts/`.

**Site data**:
The generated `project.json` that the web app renders; it is the only bridge between Python and the web app.

**Playground**:
The optional live text-generation page of the web app, backed by a local server and real weights.
