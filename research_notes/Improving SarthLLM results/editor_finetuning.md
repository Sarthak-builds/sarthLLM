# SarthLLM Editor: why a 124M GPT-2-style model fails at copy-with-edits cleanup, and ranked fixes

Research date: 2026-12-12. Budget used: about 14 tool calls, mostly search snippets plus 2 page fetches. Many numbers below come from search-result summaries, not from reading the full papers. Items marked "unverified" should be checked before the report quotes them. The project's own figures are taken as given from the assignment.

## Q1. Why do small LMs fail at exact copy-with-edits? Is a loss of 0.7 nats normal?

### Takeaway
The literature does not give a clean "0.7 nats is normal" number. Published small-decoder GEC work shows that fine-tuned 125M-class decoders do poorly and that fine-tuning can overfit. The most defensible diagnosis is mostly inference: the model has to reproduce about 100 tokens exactly, which takes strong induction/copy circuits, and greedy free-running decode then compounds any early error (exposure bias), producing loops and no-stop outputs.

### Cited Findings
- Induction heads are the proposed mechanism for "complete the pattern by copying". Knocking them out in small attention-only models greatly decreases in-context learning, and their formation coincides with a sharp drop in training loss. The broader claim for large models is described as preliminary and indirect. — [Olsson et al., Transformer Circuits (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/)
- Induction-head emergence timing in two-layer transformers follows a bound that is quadratic in context length (Musat et al., 2025). Other 2025 work (2511.16893) argues emergence can be predicted from batch size and context size. — [arXiv 2511.01033](https://arxiv.org/pdf/2511.01033); [arXiv 2511.16893](https://arxiv.org/pdf/2511.16893)
- Counter-evidence: ICL-like abilities can still appear when induction-predictable tokens are dropped from the loss (HAPAX, Sahin et al., 2025), so copying is not strictly the only route. — [arXiv 2511.05743v2 listing / search summary](https://arxiv.org/pdf/2511.05743v2). The paper was not opened; the attribution to this arXiv id is from the search snippet and is unverified.
- Byte-level models are claimed to be more robust to typos, spelling and capitalization variants, because subword tokenization can change a word's representation entirely under such noise. The cost is much longer sequences. — [ByT5, Xue et al., arXiv May 2021 / TACL 2022](https://ar5iv.labs.arxiv.org/html/2105.13626)
- Exposure bias is linked to repetition loops under greedy decoding: early mistakes get amplified later. The paper notes the community disagrees on how much exposure bias matters. — [Chiang and Chen, "Relating Neural Text Degeneration to Exposure Bias", arXiv Sep 2021](https://arxiv.org/abs/2109.08705)
- Unlikelihood training reduces repetition while keeping perplexity under greedy decoding. — [Welleck et al., arXiv Aug 2019](https://pdf.arxiv.org/pdf/1908.04319)
- LMs learn simple repetitive patterns early in training, and these can dominate the output distribution. — [Findings of ACL 2023, paper 431](https://preview.aclanthology.org/fix_video/2023.findings-acl.431.pdf)
- A 2022 paper formalizes exposure bias through imitation learning and treats EOS as one of the stopping conditions. — [arXiv 2204.01171](https://arxiv.org/pdf/2204.01171.pdf)
- No source I found directly studies EOS or runaway failures in small fine-tuned LMs, and none gives a reference per-token loss for copy-with-edit tasks.

### Inferences
- Mostly-copy tasks should have much lower loss than 0.7 nats/token if the model had solid copying. For a rough reference, a 20% exact-match copy baseline and CER 0.033 mean about 97% of characters are already correct. A val loss of 0.71 therefore means the model assigns real probability mass to wrong tokens even where the answer is "copy the next input token". This suggests the problem is copy fidelity under the BPE changes caused by noise, not the edits themselves. This is my inference, not a measured result.
- Best val loss at step ~1,050 followed by a rise to 0.80 with train loss still falling (0.67) fits overfitting or drift away from the pretrained copy circuits. Five-fold-too-high effective LR for a 124M model is plausible: gradient norms of 4-9 clipped to 1.0 every step mean the clip is always active, so the update magnitude is set by lr and not by the gradient. This is inference.
- Teacher-forced val loss of 0.71 and free-running CER of 0.385 are not comparable. A single early mistake derails later tokens, and 38.5% of outputs never stop, loop, or have a bad length. That pattern is consistent with exposure bias plus weak EOS learning, though no experiment here isolates the cause.
- Digit preservation of 77.5% points to tokenization (BPE splits digit strings inconsistently), another copy-fidelity failure. Inference.

### Gaps
- No published reference for per-token val loss on synthetic-noise-repair tasks for ~124M decoders.
- No source quantifying how much pretraining (tokens) a 124M model needs for reliable exact copying. The 495M-token to 995M-token improvement (val 0.919 to 0.713) is the project's own evidence.

## Q2. Better task formulations (edit tags, diffs, seq2seq, byte-level, rules)

### Takeaway
Tagging or edit-based formulations and pretrained seq2seq models are the proven route for GEC and are much easier for small models than rewriting the whole text. For this project's synthetic noise, a rule or dictionary baseline already beats the Editor, so the realistic goal is to beat or complement it, not just to repair the LM.

### Cited Findings
- GECToR ("Tag, Not Rewrite", Grammarly, BEA workshop 2020): sequence tagging with a pretrained encoder reports F0.5 of 72.4 (single) and 73.6 (ensemble) on BEA-2019 test, 65.3/66.5 on CoNLL-2014 test, and inference up to 10 times faster than Transformer seq2seq. — [GECToR, arXiv May 2020](https://arxiv.org/abs/2005.12592v2); [search summary of paper](https://www.arxiv.org/pdf/2005.12592.pdf)
- Tarnavskyi et al. (ACL 2022): best single sequence tagger pretrained on synthetic data reaches F0.5 73.21 on BEA-2019 test, and an ensemble 76.05. Not directly comparable to the GECToR paper numbers. — [ACL 2022 paper](https://aclweb.org/anthology/2022.acl-long.266.pdf); [arXiv 2203.13064](https://ar5iv.labs.arxiv.org/html/2203.13064)
- Stahlberg and Kumar (2021): tagged corruption models generate synthetic GEC data. They produced C4_200M (200M C4 sentences), and report F0.5 of 74.9 on BEA-test and 68.3 on CoNLL-14 using it for pretraining. Another 2022 paper says a model trained on a 700k-sentence corpus it generated outperforms one trained on an equal-sized C4_200M subset (quality over quantity). — [Stahlberg and Kumar, arXiv May 2021](https://ar5iv.labs.arxiv.org/html/2105.13318); [Google Research blog, Aug 2021](https://research.google/blog/the-c4_200m-synthetic-dataset-for-grammatical-error-correction/); [arXiv 2208.09693](https://arxiv.org/pdf/2208.09693v1.pdf)
- Rothe et al. (ACL 2021) "Simple Recipe": T5/mT5-based GEC, with a gT5 base row around 60.2 and gT5 xxl around 69.83 in a table whose column headers were garbled in extraction (likely BEA test; verify). A separate comparison table lists 75.9 for Rothe et al. — [Rothe et al., arXiv Jun 2021](https://ar5iv.labs.arxiv.org/html/2106.03830); there is a discrepancy between the cited numbers across summaries.
- A community T5-small GEC checkpoint (Unbabel/gec-t5_small) implements that recipe, and its model card cites "reported F_0.5 (60.70)". The benchmark is not named on the page (conll-13/14 tags are likely), and the parameter count is not stated. — [Unbabel/gec-t5_small model card](https://huggingface.co/Unbabel/gec-t5_small)
- ByT5 is built from mT5 with minimal changes so the tokenization effect is isolated, and it is competitive with a subword baseline while pretrained on less text. — [ByT5 TACL 2022](https://aclanthology.org/2022.tacl-1.17)

### Inferences
- Edit-tag output (keep / delete / replace / append per input token) removes free generation, so runaway loops and bad lengths are structurally impossible, and "keep" is the default. For synthetic noise with known operations, a tagger on a pretrained encoder (e.g. a BERT/DeBERTa-class model) would likely beat the current Editor by a large margin. This is inference; GECToR numbers are on real learner errors, not synthetic noise.
- Character-level noise (typos, merged/split words) is poorly aligned to word-level tags, so spacing and typo tasks may need a character-aware encoder or a SymSpell-style candidate generator rather than word tags. Inference.
- Sentence-level chunks (not 20-120-word chunks) shorten the copy span and reduce compounding error. Inference; no cited test.
- A rule baseline (collapse whitespace) already has CER 0.030, below copy baseline 0.033. Any learned model must be judged against SymSpell/rules plus a copy fallback.

### Gaps
- I did not find a published head-to-head of GPT-2-small rewrite vs tagging vs T5-small on synthetic typo/spacing noise.
- No verified numbers for SymSpell or LanguageTool on synthetic noise were searched; this was out of budget.
- T5-small vs T5-base BEA-2019 numbers from the original paper could not be confirmed.

## Q3. Training recipe fixes (LR, LoRA/freezing, early stop, data, curriculum, loss changes)

### Takeaway
Evidence for LoRA is that it forgets less but also learns less, so it protects base abilities at some cost in accuracy; the literature does not say which wins for a copy task. Lower LR and stopping near the best checkpoint are cheap and well-motivated by the project's own curve.

### Cited Findings
- "LoRA Learns Less and Forgets Less" (Biderman et al., arXiv May 2024, ICLR 2025): LoRA substantially underperforms full fine-tuning in standard low-rank settings on code and math, but better maintains base performance outside the target domain, regularizes more strongly than weight decay/dropout, and keeps generations more diverse. Full fine-tuning learns perturbations with rank 10-100 times higher than typical LoRA. — [arXiv 2405.09673](https://arxiv.org/abs/2405.09673v2); [ICLR 2025 poster](https://iclr.cc/virtual/2025/poster/31465)
- Follow-up: "LoRA vs Full Fine-tuning: An Illusion of Equivalence" (NeurIPS 2025) ties LoRA forgetting to "intruder dimensions". — [NeurIPS 2025 poster](https://nips.cc/virtual/2025/poster/115207)
- A Jan 2026 study fine-tuned GPT-2, GPT-2 Medium and GPT-Neo-125M on BEA-2019 (68,816 train, 8,768 val; tested on JFLEG, 748 sentences) with LR 5e-5, AdamW, weight decay 0.01, 500 warmup steps, 3 epochs, batch 8. It reports fine-tuning helped little for grammar correction and the authors suspect overfitting; SLMs hallucinated entities and lengthened text; greedy decoding was used after temperature 0.7 hallucinated heavily. GPT-2/GPT-Neo-125M GLEU and F0.5 values are only in figures (not extracted). Best out-of-the-box SLM (Gemma 2B) got GLEU about 25 and F0.5 about 16; GPT-3.5 Turbo got GLEU about 75 and F0.5 about 51. — [Evaluating Small Decoder-Only LMs for Grammar Correction, arXiv 2601.03874, Jan 2026](https://arxiv.org/html/2601.03874v1)
- Quality over quantity for synthetic GEC data is suggested by the 700k-vs-C4_200M-subset result above. — [arXiv 2208.09693](https://arxiv.org/pdf/2208.09693v1.pdf)
- Unlikelihood training is a documented repetition control (see Q1).

### Inferences (ranked by my estimate of effect per cost; none tested)
1. Early-stop/checkpoint at step 1,000-1,500 and lower peak LR (for example 1e-5 to 2e-5, with a shorter cosine). Cost: near zero, a rerun of about 1,500 steps. The project's own curve shows best val at 1,050 and degradation after, and the 5e-5 recipe matches the Jan 2026 paper whose full fine-tune also seemed to overfit.
2. Fix EOS and length: ensure EOS is in the loss, upweight the EOS token, and add a max_new_tokens bound of about 1.2 times input length at inference. Cost: low. Directly targets the 38.5% failure rate.
3. Task formulation change to an edit-tag or diff-style output, or a pretrained seq2seq (T5-small / ByT5-small / BART-base) as a fair comparison. Cost: medium, since it needs new data pipeline and evaluation, but fits a T4. Largest expected gain, but a different project.
4. Noise realism: keyboard-adjacency typos and real-error distributions; GEC corpora (BEA-2019 W&I+LOCNESS, JFLEG, CoNLL-2014) or C4_200M-style tagged corruption. Cost: medium. Note the current noise is synthetic and the test is on the same noise, so realism mostly matters for deployment.
5. LoRA or freezing lower layers: uncertain. Biderman et al. imply less forgetting but lower ceiling, and the project's problem may be capacity-for-copying, not forgetting. Medium-low priority.
6. Curriculum, label smoothing, packing, mixing in pretraining data: low expected effect for this failure mode; I found no source showing a gain for copy tasks.
7. More data: unclear, since the val curve peaks at 1,050 steps (about 8,400 examples) before overfitting, which suggests the limit is not data count; 100,000 examples for 1 epoch is already generous. Inference.

### Gaps
- No found source ablating LR, LoRA vs full, or curriculum for GPT-2-small on synthetic denoising.
- Whether the always-clipped grad norms (4-9) are a sign of a bug (for example loss normalization or response-token masking) is not addressed in literature; worth a direct check in the training code.

## Q4. Decoding and inference

### Takeaway
For a model that already under-copies, verification and edit-level filtering are the evidence-backed inference tools; copy-biased constrained decoding is plausible but I found no cited result for small models.

### Cited Findings
- Edit-level majority voting (Goto et al., NAIST, arXiv 2605.13624, May 2026): sample multiple candidates and keep only edits that recur, which mitigates over-correction; it does not address under-correction. Applied to LLMs. — [arXiv 2605.13624](https://arxiv.org/pdf/2605.13624)
- PoCO (Park et al., arXiv 2509.20811, Sep 2025): use LLM over-correction to raise recall, then a fine-tuned small model removes bad edits. — [arXiv 2509.20811](https://arxiv.org/html/2509.20811v1)
- Small fine-tuned models tend to under-correct (high precision, low recall) while LLMs over-correct, per the snippets of the above works. — same sources. This contrasts with the Editor, which over-edits clean text (72.5%), so the project is an outlier relative to that generalization.
- An inference-level precision-recall control paper is listed as arXiv 2610.41698; I did not open it and the id looks unusual, so treat it as unverified. — [listing](https://arxiv.org/pdf/2610.41698)
- Greedy decoding was chosen over temperature 0.7 in the Jan 2026 small-model study because of hallucination. — [arXiv 2601.03874](https://arxiv.org/html/2601.03874v1)

### Inferences
- The project's existing safety check (return input if output looks unreliable) already cut CER from 0.385 to 0.089, which shows verification matters more than decoding strategy here. A stricter version (accept the model output only if edit distance to the input is small relative to length, and only per-sentence or per-edit) would plausibly approach but not beat copy at 0.033. Inference.
- Copy-biased logits or a lexically constrained beam that restricts candidates to tokens consistent with the input are plausible, but no source tested them here. A repetition penalty has been added in the project already (commit 0bba9a8), and loops still occur.
- Beam search with a length constraint is likely better than greedy for exact copy, but this is my expectation, not a cited result.

### Gaps
- No verified evidence on min-p/top-p vs greedy or beam for copy tasks on small models.
- No verified source for copy-biased or lexically constrained decoding used for GEC with a 124M model.

## Q5. Evaluation

### Takeaway
CER plus an always-available copy baseline is a sound, strict yardstick for this synthetic task, but the project should add edit-level precision/recall and report failure and over-edit rates separately. Standard GEC metrics apply to real learner errors, not this noise.

### Cited Findings
- BEA-2019 uses ERRANT-based F0.5, which weights precision twice as much as recall; CoNLL-2014 uses M2. — [BEA-2019 shared task overview, Bryant et al.](https://www.cl.cam.ac.uk/~cjb255/papers/2019-bea19st/bea2019st.pdf); [Rothe et al. note on scorers](https://ar5iv.labs.arxiv.org/html/2106.03830)
- Minimal-edit GEC benchmarks weight precision more than recall because an incorrect change counts as worse than a missed one. — [arXiv 2509.20811](https://arxiv.org/html/2509.20811v1)
- CLEME2.0 proposes metrics that separate hit, wrong, under- and over-correction. — [arXiv 2407.00934](https://arxiv.org/html/2407.00934v2)
- JFLEG test (748 sentences) is evaluated with GLEU in the Jan 2026 paper. — [arXiv 2601.03874](https://arxiv.org/html/2601.03874v1)

### Inferences
- Because 20% of the copy baseline's items are already exact matches and CER is already 0.033, report model quality as "improvement over copy" (for example CER delta, edit precision, edit recall, F0.5 on edits) per task. Over-edit rate on identity data should be a gating metric (target near zero). Inference.
- A 200-example eval is small; a rate such as 5.5% exact match has a wide confidence interval (roughly +/- 3 points at 95%). Use at least 1,000 examples. Inference.
- Failure rate and digit preservation are useful, sensible custom metrics; keep them.

### Gaps
- No search for how ERRANT behaves on character-level synthetic noise (ERRANT is token-level and may mis-align typos).

## Q6. What published results exist for GPT-2-small-sized models on GEC, and what is realistic?

### Takeaway
Direct numbers for fine-tuned GPT-2-small on GEC were not extractable. The only recent controlled study (Jan 2026) found small decoders weak and fine-tuning of little help, while encoder tagging and T5-class seq2seq with synthetic pretraining reach F0.5 60-75 on BEA-2019/CoNLL.

### Cited Findings
- Fine-tuned GPT-2, GPT-2 Medium and GPT-Neo-125M on BEA-2019 and tested on JFLEG performed far below LLM baselines; fine-tuning helped little. Exact GPT-2-small scores are in figures only. — [arXiv 2601.03874, Jan 2026](https://arxiv.org/html/2601.03874v1)
- Un-fine-tuned GPT-2 used as a scorer was competitive on GEC test sets in Alikaniotis and Raheja (2019), but this is a ranking/unsupervised use, not generation. — [arXiv 1906.01733](https://ar5iv.labs.arxiv.org/html/1906.01733)
- Small GPT-2 variants perform poorly on GEC in few-shot settings. — [arXiv 2205.11503](https://arxiv.org/pdf/2205.11503)
- A 2024 study with gpt2-xl found low F0.5 for fine-tuned GPT-2 across proficiency levels. — [arXiv 2402.15930](https://arxiv.org/pdf/2402.15930)
- Encoder tagger (GECToR) F0.5 72.4-76.05 and T5-style seq2seq with synthetic pretraining 60-75 on BEA-2019 (see Q2).

### Inferences
- Realistic target for this project: do not aim to beat copy with a free-rewrite 124M decoder on all tasks. A realistic win is a hybrid: rules/SymSpell for spacing and punctuation, a small model (tagger or seq2seq) for typos, and a copy fallback, evaluated against copy baseline CER 0.033. Inference.
- If staying with the decoder, the realistic goal is CER below copy on noisy-only inputs with a near-zero over-edit rate on clean text, by training on shorter sentence-level examples, fixing EOS, early stopping, and verification.

### Gaps
- GPT-2-small GLEU/F0.5 from the Jan 2026 paper's figures were not extracted (an image-based result). A follow-up read of the PDF figures is needed.
- No published results found for GPT-2-small trained specifically on synthetic typo/spacing denoising with CER reporting.

## Summary ranking (inference, cost for free Kaggle T4)

| Rank | Fix | Expected effect | Cost |
|---|---|---|---|
| 1 | Early stop at 1,000-1,500 steps, lower LR (1e-5 to 2e-5), verify masking and grad norms | Medium | Under 1 GPU hour |
| 2 | EOS-weighted loss, length-bounded decoding, stricter edit-distance verifier with per-sentence fallback | Medium to high on failure rate | Low |
| 3 | Sentence-level chunks, one task prefix, shorter copy spans | Medium | Low to medium |
| 4 | Switch to edit-tag/diff output, or T5-small/ByT5-small/BART-base as a fair comparison | High | Medium (a few GPU hours) |
| 5 | Hybrid with SymSpell/rules + copy fallback | High for CER vs copy | Low |
| 6 | Realistic noise and GEC corpora (BEA-2019, JFLEG, C4_200M-style) | Needed for real-world use | Medium |
| 7 | LoRA / freezing, curriculum, label smoothing, packing, unlikelihood | Low or uncertain | Low to medium |
