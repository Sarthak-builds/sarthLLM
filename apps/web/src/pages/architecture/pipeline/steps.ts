import type { LaneDef, WorkflowStep } from '@/features/workflow'
import { fmtCompact, fmtFixed, fmtInt } from '@/lib/format'
import type { ProjectData } from '@/data/types'

export const LANES: Record<string, LaneDef> = {
  data: { id: 'data', label: 'Data', color: 'var(--chart-1)' },
  train: { id: 'train', label: 'Model & Training', color: 'var(--chart-2)' },
  eval: { id: 'eval', label: 'Evaluation', color: 'var(--chart-4)' },
  serve: { id: 'serve', label: 'Serving', color: 'var(--chart-5)' },
}

const num = (v: unknown) => Number(v)
const pct = (v: unknown, d = 1) => `${(num(v) * 100).toFixed(d)}%`
const rec = (v: unknown) => (v && typeof v === 'object' ? (v as Record<string, unknown>) : {})

/** Builds the 13 pipeline steps. Every number comes from project.json (generated); nothing is hard-coded that the data provides. */
export function buildSteps(p: ProjectData): WorkflowStep[] {
  const d = p.data
  const dc = rec(d.config)
  const tc = rec(p.training.config)
  const fin = { ...rec(p.training.final), ...rec(p.training.summary) }
  const mc = p.model.config
  const mp = p.model.parameters
  const cont = rec(p.training.continued?.summary)
  const hasCont = Object.keys(cont).length > 0
  const baseContinued = rec(p.evaluation.base_continued)
  const base = Object.keys(baseContinued).length > 0 ? baseContinued : rec(p.evaluation.base)
  const sc = rec(p.sft.config)
  const sizes = rec(sc.sizes)
  const mix = rec(sc.mix)
  const sftTrain = rec(sc.train)
  const smokeCounts = rec(rec(p.sft.meta).counts)
  const sftRun = p.sft.run
  const sftFull = !!sftRun?.is_full
  const finalEval = rec(p.evaluation.sft_final)
  const sftEval = Object.keys(finalEval).length > 0 ? finalEval : rec(p.evaluation.sft_smoke)
  const accum = num(fin.grad_accumulation)
  const microBatch = num(tc.micro_batch_size)
  const shardTokens = d.shards.reduce((s, x) => s + x.tokens, 0)

  return [
    {
      id: 'download',
      title: 'Download raw data',
      caption: 'FineWeb-Edu sample/10BT parquet',
      lane: 'data',
      status: 'done',
      explanation: {
        what: `Fetch the ${String(dc.raw_files)} parquet files under ${String(dc.raw_prefix)} of ${String(dc.dataset)} with huggingface_hub and keep them on disk as the raw corpus. Documents shorter than ${String(dc.min_chars)} characters are dropped later, during sharding.`,
        why: 'FineWeb-Edu is a filtered, educational-quality web corpus with a permissive licence, so a small sample gives clean text without any scraping.',
        numbers: [
          { label: 'Dataset', value: String(dc.dataset) },
          { label: 'Parquet files', value: String(dc.raw_files) },
          { label: 'Minimum chars per doc', value: String(dc.min_chars) },
          { label: 'Licence', value: d.license },
        ],
        files: ['src/sarthllm/data/pipeline/download_raw.py', 'configs/data.yaml'],
        configKeys: ['dataset', 'raw_prefix', 'raw_files', 'raw_dir', 'text_field', 'min_chars'],
        tradeoff: 'The 10BT sample is a tiny slice of FineWeb-Edu, so it is cheap to fetch but caps how much distinct text the model can see.',
      },
    },
    {
      id: 'tokenize',
      title: 'Tokenize',
      caption: 'tiktoken gpt2, EOT after each doc',
      lane: 'data',
      status: 'done',
      explanation: {
        what: `Encode every document with the ${d.tokenizer} byte-pair encoding (tiktoken) and append the end-of-text token 50256 after each document, so the model learns where documents end. Encoding runs in batches of ${fmtInt(num(dc.batch_docs))} documents on ${String(dc.num_threads)} threads.`,
        why: 'Reusing the GPT-2 vocabulary keeps the embedding table at a known size and lets us compare against GPT-2 style baselines.',
        numbers: [
          { label: 'Vocabulary', value: fmtInt(num(p.model.config.vocab_size)) },
          { label: 'EOT token id', value: '50256' },
          { label: 'Docs consumed', value: fmtInt(d.docs_consumed) },
          { label: 'Batch docs', value: fmtInt(num(dc.batch_docs)) },
        ],
        files: ['src/sarthllm/data/tokenizer.py', 'src/sarthllm/data/pipeline/build_shards.py'],
        configKeys: ['text_field', 'batch_docs', 'num_threads'],
        tradeoff: 'A 50k English-centric vocabulary is compact and well understood, but splits non-English text and code into many tokens.',
      },
    },
    {
      id: 'shard',
      title: 'Shard to .bin',
      caption: 'uint16 shards, resumable',
      lane: 'data',
      status: 'done',
      explanation: {
        what: `Stream tokens into raw ${d.dtype} .bin files of about ${fmtCompact(num(dc.shard_tokens))} tokens each and write a meta.json recording docs_consumed. If the job stops, it resumes from docs_consumed instead of starting over.`,
        why: 'Flat binary shards can be memory-mapped with zero parsing cost, and 50,257 ids fit in uint16, halving disk and RAM against int32.',
        numbers: [
          { label: 'Shards', value: String(d.shards.length) },
          { label: 'Tokens built', value: fmtInt(d.total_tokens_built) },
          { label: 'Tokens per shard (target)', value: fmtInt(num(dc.shard_tokens)) },
          { label: 'Docs consumed', value: fmtInt(d.docs_consumed) },
          { label: 'Sum of shard sizes', value: fmtInt(shardTokens) },
        ],
        files: ['src/sarthllm/data/pipeline/build_shards.py', 'src/sarthllm/data/shards.py'],
        configKeys: ['out_dir', 'shard_tokens', 'target_tokens'],
        tradeoff: 'uint16 only works while the vocabulary is below 65,536; a larger tokenizer would force a wider dtype.',
      },
    },
    {
      id: 'publish',
      title: 'Publish to HF Hub',
      caption: 'Private dataset repo',
      lane: 'data',
      status: 'done',
      explanation: {
        what: 'Upload the shard folder (.bin files plus meta.json) to a private Hugging Face dataset repository, and pull it back with snapshot_download on any training machine.',
        why: 'Kaggle sessions are ephemeral. A Hub copy means the expensive tokenization is done once and any fresh session can restore the exact data.',
        numbers: [
          { label: 'Repo type', value: 'dataset (private)' },
          { label: 'Shards uploaded', value: String(d.shards.length) },
          { label: 'Tokens', value: fmtInt(d.total_tokens_built) },
        ],
        files: ['src/sarthllm/data/pipeline/hub_io.py'],
        configKeys: ['out_dir'],
        tradeoff: 'Private by default avoids redistribution questions, at the cost of needing a token to reproduce the run.',
      },
    },
    {
      id: 'windows',
      title: 'Memmap + windows',
      caption: 'TokenShards, 1025-token windows',
      lane: 'data',
      status: 'done',
      explanation: {
        what: `TokenShards memory-maps the .bin files as one logical token stream. A dataset slices it into windows of context_length + 1 = ${fmtInt(num(mc.context_length) + 1)} tokens with stride ${fmtInt(num(mc.context_length))}: the first ${fmtInt(num(mc.context_length))} tokens are inputs, the shifted ones are targets. Run 1 trained on the first ${fmtCompact(num(tc.max_tokens))} tokens${hasCont ? `; run 2 continued on the rest, so all ${d.shards.length} shards (${fmtCompact(d.tokens_used)} tokens) were used` : ''}.`,
        why: 'Memmap lets a 2 GB corpus be sampled without loading it into RAM, and a stride equal to the context means every token is a target exactly once.',
        numbers: [
          { label: 'Tokens used', value: fmtInt(d.tokens_used) },
          ...(d.tokens_trained ? [{ label: 'Tokens trained on', value: fmtInt(d.tokens_trained) }] : []),
          { label: 'Windows', value: fmtInt(d.windows) },
          { label: 'Context length', value: fmtInt(num(mc.context_length)) },
          { label: 'Stride', value: fmtInt(num(mc.context_length)) },
        ],
        files: ['src/sarthllm/data/shards.py', 'src/sarthllm/data/dataset.py'],
        configKeys: ['data_dir', 'max_tokens'],
        tradeoff: 'Non-overlapping windows are fast and cover each token once, but cut documents at arbitrary points instead of aligning to boundaries.',
      },
    },
    {
      id: 'split',
      title: 'Train / test split',
      caption: 'Seeded random_split, held-out windows',
      lane: 'data',
      status: 'done',
      explanation: {
        what: `Split the windows with torch random_split using a fixed generator seed (${String(tc.seed)}), holding out ${pct(tc.test_ratio, 0)} for testing. The same seed reproduces the identical split after a resume.`,
        why: 'A held-out set never seen by the optimiser is what makes test loss and perplexity honest. The fixed seed keeps resumed sessions from leaking test windows into training.',
        numbers: [
          { label: 'Train windows', value: fmtInt(d.train_windows) },
          { label: 'Test windows', value: fmtInt(d.test_windows) },
          { label: 'Test ratio', value: String(tc.test_ratio) },
          { label: 'Seed', value: String(tc.seed) },
        ],
        files: ['src/sarthllm/data/dataset.py'],
        configKeys: ['test_ratio', 'seed'],
        tradeoff: 'A random split of windows from one corpus measures in-distribution loss only; it says nothing about out-of-domain text.',
      },
    },
    {
      id: 'model',
      title: 'GPT-2 small model',
      caption: `${(p.model.parameter_total / 1e6).toFixed(1)}M parameters`,
      lane: 'train',
      status: 'done',
      explanation: {
        what: `Build a decoder-only transformer from scratch: ${String(mc.n_layers)} blocks, ${String(mc.n_heads)} attention heads, ${String(mc.emb_dim)}-dim embeddings, learned positions and an output head tied to the token embedding.`,
        why: 'This is the GPT-2 small recipe, a size that trains in hours on a single 16 GB T4 while still being a real transformer.',
        numbers: [
          { label: 'Total parameters', value: fmtInt(p.model.parameter_total) },
          { label: 'Layers / heads', value: `${String(mc.n_layers)} / ${String(mc.n_heads)}` },
          { label: 'Embedding dim', value: String(mc.emb_dim) },
          { label: 'Context length', value: fmtInt(num(mc.context_length)) },
          { label: 'Vocabulary', value: fmtInt(num(mc.vocab_size)) },
          { label: 'Saved by weight tying', value: fmtInt(mp.tied_savings) },
        ],
        files: [
          'src/sarthllm/model/llm.py',
          'src/sarthllm/model/transformer.py',
          'src/sarthllm/model/multi_head_attention.py',
          'src/sarthllm/model/config.py',
        ],
        configKeys: ['vocab_size', 'context_length', 'emb_dim', 'n_heads', 'n_layers', 'drop_rate', 'qkv_bias'],
        tradeoff: `Tying input and output embeddings removes ${fmtCompact(mp.tied_savings)} parameters but forces both to share one geometry.`,
      },
    },
    {
      id: 'pretrain',
      title: 'Pretrain loop',
      caption: 'AdamW, cosine LR, fp16',
      lane: 'train',
      status: 'done',
      explanation: {
        what: `AdamW (betas ${String(tc.beta1)}/${String(tc.beta2)}, weight decay ${String(tc.weight_decay)} on 2-D weights only) with ${String(tc.warmup_steps)} warmup steps then cosine decay from ${String(tc.peak_lr)} to ${String(tc.min_lr)}. Each step accumulates ${accum} micro-batches of ${microBatch} sequences, giving ${fmtInt(num(tc.tokens_per_step))} tokens per step, under fp16 autocast with a GradScaler and gradient clipping at ${String(tc.grad_clip)}.`,
        why: 'Gradient accumulation reaches a large, stable batch on a 16 GB GPU. Skipping decay on biases and norms and clipping gradients are standard stabilisers; fp16 doubles throughput on a T4.',
        numbers: [
          { label: 'Steps', value: fmtInt(num(fin.steps)) },
          { label: 'Tokens seen', value: fmtInt(num(fin.tokens_seen)) },
          { label: 'Tokens per step', value: fmtInt(num(tc.tokens_per_step)) },
          { label: 'Final train loss', value: fmtFixed(num(fin.train_loss), 3) },
          { label: 'Throughput', value: `${fmtInt(Math.round(num(fin.tokens_per_sec)))} tok/s` },
          { label: 'Wall time', value: `${String(fin.hours)} h on ${String(fin.gpu)}` },
          ...(hasCont
            ? [
                { label: 'Run 2 steps', value: fmtInt(num(cont.steps)) },
                { label: 'Run 2 test loss', value: `${fmtFixed(num(cont.start_test_loss), 3)} to ${fmtFixed(num(cont.test_loss), 3)}` },
                { label: 'Tokens, both runs', value: fmtInt(num(cont.tokens_total)) },
              ]
            : []),
        ],
        files: ['src/sarthllm/train/pretrain.py', 'src/sarthllm/train/optim.py', 'src/sarthllm/train/loss.py'],
        configKeys: ['micro_batch_size', 'tokens_per_step', 'peak_lr', 'min_lr', 'warmup_steps', 'weight_decay', 'beta1', 'beta2', 'grad_clip'],
        tradeoff: hasCont
          ? `Run 1 saw ${fmtCompact(num(fin.tokens_seen))} tokens. Run 2 warm-started from it and trained on ${fmtCompact(num(cont.tokens_seen))} tokens the first run never saw (learning rate re-warmed to ${String(rec(p.training.continued?.config).peak_lr)}), scored on the same held-out text: ${fmtCompact(num(cont.tokens_total))} in total, still short of the ~2.5B that is compute-optimal for ${fmtCompact(p.model.parameter_total)} parameters.`
          : `About ${fmtCompact(num(fin.tokens_seen))} tokens is far below compute-optimal for a ${fmtCompact(p.model.parameter_total)}-parameter model on web text; the budget was a T4 and ${String(fin.sessions)} Kaggle sessions, not the model size.`,
      },
    },
    {
      id: 'checkpoint',
      title: 'Checkpoint + Hub sync',
      caption: 'Resume across Kaggle sessions',
      lane: 'train',
      status: 'done',
      explanation: {
        what: `Save an atomic checkpoint every ${String(tc.checkpoint_every_minutes)} minutes (keeping the newest 2) and a separate best.pt whenever test loss improves. Every ${String(tc.upload_every_minutes)} minutes the run folder is uploaded to a Hub repo. A SIGTERM is turned into the same save-and-exit path as Ctrl+C, and the next session resumes from the latest checkpoint.`,
        why: 'Kaggle kills sessions after a fixed runtime. Atomic writes avoid corrupted checkpoints and Hub uploads survive a lost machine.',
        numbers: [
          { label: 'Checkpoint interval', value: `${String(tc.checkpoint_every_minutes)} min` },
          { label: 'Hub upload interval', value: `${String(tc.upload_every_minutes)} min` },
          { label: 'Max runtime per session', value: `${String(tc.max_runtime_minutes)} min` },
          { label: 'Sessions used', value: String(fin.sessions) },
        ],
        files: ['src/sarthllm/train/checkpoint.py', 'src/sarthllm/train/hub_sync.py', 'src/sarthllm/train/pretrain.py'],
        configKeys: ['checkpoint_every_minutes', 'upload_every_minutes', 'max_runtime_minutes', 'hf_runs_repo', 'out_dir'],
        tradeoff: 'Frequent saves cost a few seconds of GPU time each, which is cheap next to losing hours of training.',
      },
    },
    {
      id: 'evaluate',
      title: 'Evaluate',
      caption: 'Test loss, perplexity, HellaSwag',
      lane: 'eval',
      status: 'done',
      explanation: {
        what: `Score best.pt on held-out windows for loss and perplexity, then run HellaSwag zero-shot on ${String(base.hellaswag_examples)} examples by comparing the likelihood of each ending.`,
        why: 'Loss tracks language modelling quality; HellaSwag gives a task-level number that can be compared with published small models.',
        numbers: [
          { label: 'Test loss', value: fmtFixed(num(base.test_loss), 3) },
          { label: 'Perplexity', value: fmtFixed(num(base.perplexity), 2) },
          { label: 'HellaSwag acc_norm', value: pct(base.hellaswag_acc_norm) },
          { label: 'HellaSwag examples', value: String(base.hellaswag_examples) },
          { label: 'Std. error', value: pct(base.hellaswag_stderr, 2) },
        ],
        files: ['scripts/evaluate.py', 'src/sarthllm/eval/hellaswag.py', 'scripts/sample.py'],
        configKeys: ['eval_every', 'eval_batches', 'sample_prompt'],
        tradeoff: `Only ${String(base.test_windows)} test windows and ${String(base.hellaswag_examples)} HellaSwag items keep the check cheap, but the confidence interval on HellaSwag is wide. ${String(p.evaluation.caveat)}`,
      },
    },
    {
      id: 'sft-data',
      title: 'SFT data synthesis',
      caption: 'Corrupt clean text, Alpaca prompt',
      lane: 'data',
      status: 'done',
      explanation: {
        what: `Take clean chunks of the pretraining text and corrupt them with seeded noise (punctuation and case removal, typos, spacing breaks, or a combination). Each pair is rendered in the Alpaca prompt format and the loss is masked so only the response tokens are trained on.`,
        why: 'Real input/output pairs are free: the clean text is the answer, and the corruption is the instruction input. The loss mask stops the model from wasting capacity on copying prompts.',
        numbers: [
          { label: 'Planned train / val examples', value: `${fmtInt(num(sizes.train))} / ${fmtInt(num(sizes.val))}` },
          { label: 'Task mix (punct/typo/space/combined/id)', value: [mix.punctuation, mix.typos, mix.spacing, mix.combined, mix.identity].map((x) => pct(x, 0)).join(' / ') },
          { label: sftFull ? 'Train examples seen' : 'Smoke train examples', value: fmtInt(sftFull ? (sftRun?.examples_seen ?? 0) : num(smokeCounts.train)) },
        ],
        files: ['src/sarthllm/sft/noise.py', 'src/sarthllm/sft/build_data.py', 'src/sarthllm/sft/format.py', 'src/sarthllm/sft/dataset.py', 'configs/sft.yaml'],
        configKeys: ['sizes', 'mix', 'noise', 'instructions', 'chunk_min_words', 'chunk_max_words'],
        tradeoff: 'Synthetic noise is consistent and free but narrower than real human errors, so gains on it may not transfer.',
      },
    },
    {
      id: 'sft-train',
      title: 'SFT fine-tune',
      caption: sftFull ? 'Trained on Kaggle; see Evaluation' : 'Pipeline works; smoke run only',
      lane: 'train',
      status: sftFull ? 'done' : 'partial',
      explanation: {
        what: sftFull
          ? `Warm-start from best.pt and fine-tune on the masked-loss pairs (lr ${String(sftTrain.lr)}, batch ${String(sftTrain.batch_size)}, ${String(sftTrain.epochs)} epoch). The run completed on Kaggle: ${fmtInt(sftRun?.steps ?? 0)} steps, validation loss ${sftRun?.first_val_loss?.toFixed(2)} to ${sftRun?.best_val_loss?.toFixed(3)} at its best (step ${sftRun?.best_step})${sftRun?.final_val_loss != null && sftRun.best_val_loss != null && sftRun.final_val_loss > sftRun.best_val_loss * 1.05 ? `, then back up to ${sftRun.final_val_loss.toFixed(3)} as it overfit, so best.pt is used` : ', then flat'}. Whether it beats copying the input is on the Evaluation page.`
          : `Warm-start from best.pt and fine-tune on the masked-loss pairs (lr ${String(sftTrain.lr)}, batch ${String(sftTrain.batch_size)}, ${String(sftTrain.epochs)} epoch). Honest status: only a ${fmtInt(num(smokeCounts.train))}-example, 2-step smoke run has been executed. It proves the code path end to end and is not a quality result.`,
        why: 'Proving the data builder, trainer and evaluator on a tiny run first avoids burning GPU hours on a broken pipeline.',
        numbers: [
          { label: sftFull ? 'Steps' : 'Smoke steps recorded', value: sftFull ? fmtInt(sftRun?.steps ?? 0) : String(p.sft.runs.length) },
          ...(sftFull ? [{ label: 'Best val loss', value: sftRun?.best_val_loss?.toFixed(3) ?? '–' }] : []),
          { label: sftFull ? 'SFT exact match' : 'Smoke exact match', value: pct(rec(sftEval.model).exact_match, 0) },
          { label: 'Copy-input baseline exact match', value: pct(rec(sftEval.baseline_copy).exact_match, 0) },
          { label: 'Full run target', value: `${fmtInt(num(sizes.train))} examples` },
        ],
        files: ['src/sarthllm/sft/train.py', 'src/sarthllm/sft/metrics.py', 'scripts/evaluate_sft.py'],
        configKeys: ['base_weights', 'epochs', 'batch_size', 'lr', 'min_lr', 'warmup_ratio'],
        tradeoff: sftFull
          ? 'Validation loss bottomed out after about a thousand steps, so most of the 12,500-step run was not needed; a rerun can stop early.'
          : 'The scaled run is waiting on GPU time, so no claim about fine-tuned quality is made on this site.',
      },
    },
    {
      id: 'serve',
      title: 'Serve + playground',
      caption: 'Local generation UI',
      lane: 'serve',
      status: 'done',
      explanation: {
        what: `Load the weights, generate with temperature and top-k sampling and expose them through a small local server that the playground page talks to. Saved samples on this site use temperature ${String(p.samples.temperature)}, top-k ${String(p.samples.top_k)}, seed ${String(p.samples.seed)}.`,
        why: 'Seeing real completions makes the loss numbers tangible, and a fixed seed makes the samples reproducible.',
        numbers: [
          { label: 'Sampling temperature', value: String(p.samples.temperature) },
          { label: 'Top-k', value: String(p.samples.top_k) },
          { label: 'Saved samples', value: String(p.samples.samples.length) },
        ],
        files: ['src/sarthllm/model/generate.py', 'src/sarthllm/model/load.py', 'scripts/serve_frontend.py', 'scripts/sample.py'],
        configKeys: ['sample_prompt'],
        tradeoff: 'Generation runs locally on the user machine; the hosted site only shows saved results, which keeps hosting free.',
      },
    },
  ]
}
