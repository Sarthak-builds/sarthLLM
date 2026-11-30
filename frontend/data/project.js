window.PROJECT_DATA = {
  "project": {
    "name": "SarthLLM",
    "tagline": "A 124M-parameter GPT-2-style language model built from scratch.",
    "summary": "SarthLLM is a decoder-only transformer written from first principles in PyTorch: FineWeb-Edu data, tiktoken tokenizer, uint16 shards, a GPT-2 small architecture, fp16 training on a single free Kaggle T4, resumable checkpoints, standard evaluation, and an instruction-tuning path for a text-cleanup editor.",
    "links": {
      "github": "https://github.com/Sarthak-builds/sarthLLM",
      "hf_runs": "https://huggingface.co/Sarthakhq/sarthllm-runs",
      "hf_data": "https://huggingface.co/datasets/Sarthakhq/sarthllm-fineweb-edu-1b"
    },
    "status": [
      {
        "stage": "Data pipeline",
        "state": "done",
        "detail": "4.01 GB parquet to 1.003B uint16 tokens in 10 shards"
      },
      {
        "stage": "Base model",
        "state": "done",
        "detail": "124,439,808 parameters, 12 layers, tied embeddings"
      },
      {
        "stage": "Pretraining",
        "state": "done",
        "detail": "1,888 steps, 494.9M tokens, 2 Kaggle sessions"
      },
      {
        "stage": "Evaluation",
        "state": "done",
        "detail": "Held-out loss, perplexity, HellaSwag, qualitative samples"
      },
      {
        "stage": "SFT pipeline",
        "state": "done",
        "detail": "Data builder, masked-loss trainer, metrics, evaluator; smoke-tested"
      },
      {
        "stage": "Web frontend",
        "state": "done",
        "detail": "This dashboard plus an optional local generation playground"
      },
      {
        "stage": "Scaled SFT run",
        "state": "next",
        "detail": "Full 100k-example run needs GPU time"
      },
      {
        "stage": "Release",
        "state": "next",
        "detail": "Public model card, CLI, Docker, run-001 tag"
      }
    ]
  },
  "model": {
    "config": {
      "vocab_size": 50257,
      "context_length": 1024,
      "emb_dim": 768,
      "n_heads": 12,
      "n_layers": 12,
      "drop_rate": 0.0,
      "qkv_bias": true
    },
    "parameters": {
      "token_embedding": 38597376,
      "position_embedding": 786432,
      "attention_per_block": 2362368,
      "feed_forward_per_block": 4722432,
      "block": 7087872,
      "all_blocks": 85054464,
      "final_norm": 1536,
      "total": 124439808,
      "tied_savings": 38597376
    },
    "architecture": [
      "Token embedding + learned absolute position embedding (768-d each)",
      "12 pre-norm transformer blocks",
      "Causal multi-head self-attention: 12 heads x 64 dimensions, fused SDPA",
      "Feed-forward: 768 -> 3,072 -> GELU(tanh) -> 768",
      "Final LayerNorm and a vocabulary head tied to the token embedding",
      "1,024-token context, 50,257-token GPT-2 vocabulary, dropout 0.0"
    ],
    "parameter_total": 124439808,
    "parameter_table": [
      {
        "part": "Token embedding (tied output head)",
        "value": 38597376
      },
      {
        "part": "Position embedding",
        "value": 786432
      },
      {
        "part": "One transformer block",
        "value": 7087872
      },
      {
        "part": "Twelve transformer blocks",
        "value": 85054464
      },
      {
        "part": "Final LayerNorm",
        "value": 1536
      }
    ]
  },
  "data": {
    "config": {
      "dataset": "HuggingFaceFW/fineweb-edu",
      "raw_prefix": "sample/10BT/",
      "raw_files": 2,
      "raw_dir": "artifacts/raw/fineweb_edu",
      "text_field": "text",
      "out_dir": "artifacts/data/fineweb_edu",
      "shard_tokens": 100000000,
      "target_tokens": 1000000000,
      "min_chars": 200,
      "batch_docs": 1000,
      "num_threads": 4
    },
    "source": "HuggingFaceFW/fineweb-edu, sample-10BT",
    "license": "ODC-By 1.0",
    "docs_consumed": 972003,
    "total_tokens_built": 1003832771,
    "shards": [
      {
        "file": "shard_000.bin",
        "tokens": 100206401
      },
      {
        "file": "shard_001.bin",
        "tokens": 100100401
      },
      {
        "file": "shard_002.bin",
        "tokens": 100298534
      },
      {
        "file": "shard_003.bin",
        "tokens": 100857180
      },
      {
        "file": "shard_004.bin",
        "tokens": 100930428
      },
      {
        "file": "shard_005.bin",
        "tokens": 100056608
      },
      {
        "file": "shard_006.bin",
        "tokens": 100033908
      },
      {
        "file": "shard_007.bin",
        "tokens": 100218154
      },
      {
        "file": "shard_008.bin",
        "tokens": 101039668
      },
      {
        "file": "shard_009.bin",
        "tokens": 100091489
      }
    ],
    "tokens_used": 500000000,
    "windows": 488281,
    "train_windows": 483399,
    "test_windows": 4882,
    "dtype": "uint16",
    "tokenizer": "gpt2",
    "flow": [
      "Download the first 2 parquet files (4.01 GB) from FineWeb-Edu",
      "Drop documents under 200 characters",
      "Tokenize with tiktoken GPT-2, append <|endoftext|> after every document",
      "Store uint16 token ids in 10 x ~100M-token shards plus meta.json",
      "Memory-map the stream and cut non-overlapping 1,024-token windows",
      "Split windows 99/1 with seed 2104: 483,399 train / 4,882 test"
    ]
  },
  "training": {
    "config": {
      "data_dir": "artifacts/data/fineweb_edu",
      "max_tokens": 500000000,
      "test_ratio": 0.01,
      "micro_batch_size": 4,
      "tokens_per_step": 262144,
      "peak_lr": 0.0006,
      "min_lr": 6e-05,
      "warmup_steps": 100,
      "weight_decay": 0.1,
      "beta1": 0.9,
      "beta2": 0.95,
      "grad_clip": 1.0,
      "eval_every": 250,
      "eval_batches": 20,
      "checkpoint_every_minutes": 15,
      "sample_prompt": "Every effort moves you",
      "seed": 2104,
      "out_dir": "artifacts/runs/pretrain",
      "log_every": 10,
      "max_steps": null,
      "hf_runs_repo": "Sarthakhq/sarthllm-runs",
      "upload_every_minutes": 60,
      "max_runtime_minutes": 500
    },
    "metrics": [
      {
        "step": 10,
        "tokens_seen": 2621440,
        "lr": 5.9999999999999995e-05,
        "train_loss": 9.561869621276855,
        "grad_norm": 2.128523826599121,
        "tokens_per_sec": 9218.473284297545,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 20,
        "tokens_seen": 5242880,
        "lr": 0.00011999999999999999,
        "train_loss": 8.908693313598633,
        "grad_norm": 1.7851145267486572,
        "tokens_per_sec": 9266.264525026794,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 30,
        "tokens_seen": 7864320,
        "lr": 0.00017999999999999998,
        "train_loss": 8.045215606689453,
        "grad_norm": 1.1174613237380981,
        "tokens_per_sec": 9275.156869573895,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 40,
        "tokens_seen": 10485760,
        "lr": 0.00023999999999999998,
        "train_loss": 7.591562747955322,
        "grad_norm": 0.6080673336982727,
        "tokens_per_sec": 9223.954294100302,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 50,
        "tokens_seen": 13107200,
        "lr": 0.0003,
        "train_loss": 7.459595203399658,
        "grad_norm": 0.6390621066093445,
        "tokens_per_sec": 9224.504416684758,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 60,
        "tokens_seen": 15728640,
        "lr": 0.00035999999999999997,
        "train_loss": 7.2388224601745605,
        "grad_norm": 0.7052928805351257,
        "tokens_per_sec": 9238.402610459483,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 70,
        "tokens_seen": 18350080,
        "lr": 0.00041999999999999996,
        "train_loss": 7.0188140869140625,
        "grad_norm": 0.662102997303009,
        "tokens_per_sec": 9216.67248917972,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 80,
        "tokens_seen": 20971520,
        "lr": 0.00047999999999999996,
        "train_loss": 6.856454849243164,
        "grad_norm": 0.45924922823905945,
        "tokens_per_sec": 9190.131644156783,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 90,
        "tokens_seen": 23592960,
        "lr": 0.0005399999999999999,
        "train_loss": 6.743694305419922,
        "grad_norm": 0.47831761837005615,
        "tokens_per_sec": 9226.183488214543,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 100,
        "tokens_seen": 26214400,
        "lr": 0.0006,
        "train_loss": 6.663299083709717,
        "grad_norm": 0.6348860263824463,
        "tokens_per_sec": 9203.769217110488,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 110,
        "tokens_seen": 28835840,
        "lr": 0.0005999662421752907,
        "train_loss": 6.6176323890686035,
        "grad_norm": 0.575056791305542,
        "tokens_per_sec": 9212.456240535465,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 120,
        "tokens_seen": 31457280,
        "lr": 0.0005998495592977046,
        "train_loss": 6.504035472869873,
        "grad_norm": 0.3681681454181671,
        "tokens_per_sec": 9207.529469531188,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 130,
        "tokens_seen": 34078720,
        "lr": 0.0005996495706168031,
        "train_loss": 6.402663230895996,
        "grad_norm": 0.5020262598991394,
        "tokens_per_sec": 9110.753973861832,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 140,
        "tokens_seen": 36700160,
        "lr": 0.0005993663378714966,
        "train_loss": 6.332771301269531,
        "grad_norm": 0.32117030024528503,
        "tokens_per_sec": 9220.807153161479,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 150,
        "tokens_seen": 39321600,
        "lr": 0.0005989999484991385,
        "train_loss": 6.3366899490356445,
        "grad_norm": 0.5561151504516602,
        "tokens_per_sec": 9199.76311893025,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 160,
        "tokens_seen": 41943040,
        "lr": 0.0005985505156085335,
        "train_loss": 6.234659194946289,
        "grad_norm": 0.4711323082447052,
        "tokens_per_sec": 9201.519894113848,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 170,
        "tokens_seen": 44564480,
        "lr": 0.0005980181779450181,
        "train_loss": 6.195770740509033,
        "grad_norm": 0.36082789301872253,
        "tokens_per_sec": 9205.278372115725,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 180,
        "tokens_seen": 47185920,
        "lr": 0.0005974030998476293,
        "train_loss": 6.180527687072754,
        "grad_norm": 0.5366050601005554,
        "tokens_per_sec": 9210.212728869355,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 190,
        "tokens_seen": 49807360,
        "lr": 0.0005967054711983709,
        "train_loss": 6.128444194793701,
        "grad_norm": 0.3106391429901123,
        "tokens_per_sec": 9208.991298351426,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 200,
        "tokens_seen": 52428800,
        "lr": 0.0005959255073635943,
        "train_loss": 6.120638370513916,
        "grad_norm": 0.5474869012832642,
        "tokens_per_sec": 9223.184358420058,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 210,
        "tokens_seen": 55050240,
        "lr": 0.0005950634491275126,
        "train_loss": 6.061140060424805,
        "grad_norm": 0.40539947152137756,
        "tokens_per_sec": 9213.873679998902,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 220,
        "tokens_seen": 57671680,
        "lr": 0.0005941195626178678,
        "train_loss": 6.000799179077148,
        "grad_norm": 0.46582043170928955,
        "tokens_per_sec": 9218.994287823274,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 230,
        "tokens_seen": 60293120,
        "lr": 0.0005930941392237735,
        "train_loss": 6.028924942016602,
        "grad_norm": 0.4643374979496002,
        "tokens_per_sec": 9202.819440125548,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 240,
        "tokens_seen": 62914560,
        "lr": 0.0005919874955057601,
        "train_loss": 5.9689483642578125,
        "grad_norm": 0.5140190124511719,
        "tokens_per_sec": 9216.117115968107,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 250,
        "tokens_seen": 65536000,
        "lr": 0.0005907999730980484,
        "train_loss": 5.877780437469482,
        "grad_norm": 0.41792431473731995,
        "tokens_per_sec": 9182.715626069394,
        "gpu_mem_gb": 8.343266816,
        "test_loss": 5.811882400512696
      },
      {
        "step": 260,
        "tokens_seen": 68157440,
        "lr": 0.0005895319386030829,
        "train_loss": 5.823409557342529,
        "grad_norm": 0.4370836615562439,
        "tokens_per_sec": 9197.179995883102,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 270,
        "tokens_seen": 70778880,
        "lr": 0.0005881837834783576,
        "train_loss": 5.786126613616943,
        "grad_norm": 0.5846827626228333,
        "tokens_per_sec": 9234.23853616397,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 280,
        "tokens_seen": 73400320,
        "lr": 0.0005867559239155683,
        "train_loss": 5.724674224853516,
        "grad_norm": 0.3329411447048187,
        "tokens_per_sec": 9218.061927239041,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 290,
        "tokens_seen": 76021760,
        "lr": 0.0005852488007121289,
        "train_loss": 5.747102737426758,
        "grad_norm": 0.696194589138031,
        "tokens_per_sec": 9192.259190680754,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 300,
        "tokens_seen": 78643200,
        "lr": 0.0005836628791350922,
        "train_loss": 5.681983947753906,
        "grad_norm": 0.41061148047447205,
        "tokens_per_sec": 9177.428418725054,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 310,
        "tokens_seen": 81264640,
        "lr": 0.0005819986487775163,
        "train_loss": 5.6184563636779785,
        "grad_norm": 0.5263053774833679,
        "tokens_per_sec": 9203.489855036132,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 320,
        "tokens_seen": 83886080,
        "lr": 0.0005802566234073214,
        "train_loss": 5.6442551612854,
        "grad_norm": 0.45998796820640564,
        "tokens_per_sec": 9214.775993206245,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 330,
        "tokens_seen": 86507520,
        "lr": 0.0005784373408086834,
        "train_loss": 5.5591912269592285,
        "grad_norm": 0.40257126092910767,
        "tokens_per_sec": 9236.070549755852,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 340,
        "tokens_seen": 89128960,
        "lr": 0.0005765413626160135,
        "train_loss": 5.576747417449951,
        "grad_norm": 0.5194319486618042,
        "tokens_per_sec": 9216.639762464116,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 350,
        "tokens_seen": 91750400,
        "lr": 0.0005745692741405748,
        "train_loss": 5.521519184112549,
        "grad_norm": 0.4502984583377838,
        "tokens_per_sec": 9208.428341272009,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 360,
        "tokens_seen": 94371840,
        "lr": 0.0005725216841897897,
        "train_loss": 5.494112491607666,
        "grad_norm": 0.5861284732818604,
        "tokens_per_sec": 9191.829550711314,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 370,
        "tokens_seen": 96993280,
        "lr": 0.0005703992248792939,
        "train_loss": 5.433209419250488,
        "grad_norm": 0.4290313124656677,
        "tokens_per_sec": 9203.442999178225,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 380,
        "tokens_seen": 99614720,
        "lr": 0.0005682025514377946,
        "train_loss": 5.416007041931152,
        "grad_norm": 0.4762926995754242,
        "tokens_per_sec": 9226.572686680016,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 390,
        "tokens_seen": 102236160,
        "lr": 0.0005659323420047935,
        "train_loss": 5.385766983032227,
        "grad_norm": 0.6386998891830444,
        "tokens_per_sec": 9213.645446176311,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 400,
        "tokens_seen": 104857600,
        "lr": 0.0005635892974212369,
        "train_loss": 5.367709636688232,
        "grad_norm": 0.5385756492614746,
        "tokens_per_sec": 9194.212216221393,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 410,
        "tokens_seen": 107479040,
        "lr": 0.0005611741410131578,
        "train_loss": 5.304234504699707,
        "grad_norm": 0.5686935186386108,
        "tokens_per_sec": 9190.851492715934,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 420,
        "tokens_seen": 110100480,
        "lr": 0.0005586876183683765,
        "train_loss": 5.289036273956299,
        "grad_norm": 0.5658220052719116,
        "tokens_per_sec": 9225.18233442598,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 430,
        "tokens_seen": 112721920,
        "lr": 0.0005561304971063284,
        "train_loss": 5.231020450592041,
        "grad_norm": 0.657075822353363,
        "tokens_per_sec": 9228.644200819925,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 440,
        "tokens_seen": 115343360,
        "lr": 0.000553503566641091,
        "train_loss": 5.2106614112854,
        "grad_norm": 0.42164069414138794,
        "tokens_per_sec": 9245.175669800217,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 450,
        "tokens_seen": 117964800,
        "lr": 0.0005508076379376822,
        "train_loss": 5.176643371582031,
        "grad_norm": 0.5117746591567993,
        "tokens_per_sec": 9220.25900767002,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 460,
        "tokens_seen": 120586240,
        "lr": 0.0005480435432617055,
        "train_loss": 5.203033447265625,
        "grad_norm": 0.8653534650802612,
        "tokens_per_sec": 9203.596527877622,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 470,
        "tokens_seen": 123207680,
        "lr": 0.0005452121359224195,
        "train_loss": 5.134321689605713,
        "grad_norm": 0.39570188522338867,
        "tokens_per_sec": 9194.328094000255,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 480,
        "tokens_seen": 125829120,
        "lr": 0.0005423142900093116,
        "train_loss": 5.16103458404541,
        "grad_norm": 0.7868550419807434,
        "tokens_per_sec": 9222.814679871906,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 490,
        "tokens_seen": 128450560,
        "lr": 0.0005393509001222554,
        "train_loss": 5.068912982940674,
        "grad_norm": 0.48503395915031433,
        "tokens_per_sec": 9238.706112330747,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 500,
        "tokens_seen": 131072000,
        "lr": 0.0005363228810953375,
        "train_loss": 5.0670857429504395,
        "grad_norm": 0.5519139170646667,
        "tokens_per_sec": 9238.019708918915,
        "gpu_mem_gb": 8.343266816,
        "test_loss": 4.971816849708557
      },
      {
        "step": 510,
        "tokens_seen": 133693440,
        "lr": 0.000533231167714437,
        "train_loss": 5.019131183624268,
        "grad_norm": 0.43479782342910767,
        "tokens_per_sec": 9181.65307052065,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 520,
        "tokens_seen": 136314880,
        "lr": 0.0005300767144286455,
        "train_loss": 5.000848770141602,
        "grad_norm": 0.5161927938461304,
        "tokens_per_sec": 9188.071958046925,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 530,
        "tokens_seen": 138936320,
        "lr": 0.000526860495055618,
        "train_loss": 4.944884777069092,
        "grad_norm": 0.5846071243286133,
        "tokens_per_sec": 9202.829273213443,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 540,
        "tokens_seen": 141557760,
        "lr": 0.0005235835024809431,
        "train_loss": 4.951503753662109,
        "grad_norm": 0.42988526821136475,
        "tokens_per_sec": 9220.016690294477,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 550,
        "tokens_seen": 144179200,
        "lr": 0.0005202467483516276,
        "train_loss": 4.919269561767578,
        "grad_norm": 0.5691151022911072,
        "tokens_per_sec": 9233.667936047557,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 560,
        "tokens_seen": 146800640,
        "lr": 0.000516851262763788,
        "train_loss": 4.874846935272217,
        "grad_norm": 0.4997236132621765,
        "tokens_per_sec": 9213.820244650764,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 570,
        "tokens_seen": 149422080,
        "lr": 0.000513398093944649,
        "train_loss": 4.842716693878174,
        "grad_norm": 0.6757779717445374,
        "tokens_per_sec": 9230.638525651513,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 580,
        "tokens_seen": 152043520,
        "lr": 0.0005098883079289419,
        "train_loss": 4.920690059661865,
        "grad_norm": 0.6609979867935181,
        "tokens_per_sec": 9199.446619498167,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 590,
        "tokens_seen": 154664960,
        "lr": 0.0005063229882298075,
        "train_loss": 4.835962295532227,
        "grad_norm": 0.5582302808761597,
        "tokens_per_sec": 9174.132088393913,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 600,
        "tokens_seen": 157286400,
        "lr": 0.000502703235504302,
        "train_loss": 4.7737226486206055,
        "grad_norm": 0.4761512279510498,
        "tokens_per_sec": 9188.4770871604,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 610,
        "tokens_seen": 159907840,
        "lr": 0.0004990301672136118,
        "train_loss": 4.779205799102783,
        "grad_norm": 0.5692492723464966,
        "tokens_per_sec": 9218.322269052178,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 620,
        "tokens_seen": 162529280,
        "lr": 0.0004953049172780787,
        "train_loss": 4.805581092834473,
        "grad_norm": 0.684059739112854,
        "tokens_per_sec": 9215.312958498056,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 630,
        "tokens_seen": 165150720,
        "lr": 0.000491528635727146,
        "train_loss": 4.780666351318359,
        "grad_norm": 0.49817416071891785,
        "tokens_per_sec": 9221.297445120008,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 640,
        "tokens_seen": 167772160,
        "lr": 0.00048770248834433016,
        "train_loss": 4.671703338623047,
        "grad_norm": 0.5225520133972168,
        "tokens_per_sec": 9213.300264196421,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 650,
        "tokens_seen": 170393600,
        "lr": 0.0004838276563073295,
        "train_loss": 4.679009437561035,
        "grad_norm": 0.5565729141235352,
        "tokens_per_sec": 9200.258504184398,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 660,
        "tokens_seen": 173015040,
        "lr": 0.00047990533582338015,
        "train_loss": 4.669795989990234,
        "grad_norm": 0.6341872215270996,
        "tokens_per_sec": 9229.799940032017,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 670,
        "tokens_seen": 175636480,
        "lr": 0.0004759367377599731,
        "train_loss": 4.708182334899902,
        "grad_norm": 0.9445036053657532,
        "tokens_per_sec": 9198.217548081107,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 680,
        "tokens_seen": 178257920,
        "lr": 0.00047192308727104446,
        "train_loss": 4.601984024047852,
        "grad_norm": 0.42169883847236633,
        "tokens_per_sec": 9218.045359569904,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 690,
        "tokens_seen": 180879360,
        "lr": 0.0004678656234187555,
        "train_loss": 4.6084747314453125,
        "grad_norm": 0.5000675320625305,
        "tokens_per_sec": 9206.98721713108,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 700,
        "tokens_seen": 183500800,
        "lr": 0.00046376559879097984,
        "train_loss": 4.5696611404418945,
        "grad_norm": 0.5348567962646484,
        "tokens_per_sec": 9219.85696642645,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 710,
        "tokens_seen": 186122240,
        "lr": 0.0004596242791146141,
        "train_loss": 4.547610759735107,
        "grad_norm": 0.4916900098323822,
        "tokens_per_sec": 9228.765155900015,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 720,
        "tokens_seen": 188743680,
        "lr": 0.00045544294286483245,
        "train_loss": 4.542688846588135,
        "grad_norm": 0.5196319818496704,
        "tokens_per_sec": 9217.544617617124,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 730,
        "tokens_seen": 191365120,
        "lr": 0.00045122288087040725,
        "train_loss": 4.552798271179199,
        "grad_norm": 0.5645704865455627,
        "tokens_per_sec": 9223.326381994826,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 740,
        "tokens_seen": 193986560,
        "lr": 0.00044696539591521295,
        "train_loss": 4.547981262207031,
        "grad_norm": 0.7223729491233826,
        "tokens_per_sec": 9217.246681976068,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 750,
        "tokens_seen": 196608000,
        "lr": 0.00044267180233604255,
        "train_loss": 4.487407207489014,
        "grad_norm": 0.4531519114971161,
        "tokens_per_sec": 9219.978384585376,
        "gpu_mem_gb": 8.343266816,
        "test_loss": 4.421845388412476
      },
      {
        "step": 760,
        "tokens_seen": 199229440,
        "lr": 0.0004383434256168552,
        "train_loss": 4.497613906860352,
        "grad_norm": 0.6841298937797546,
        "tokens_per_sec": 9215.666201515116,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 770,
        "tokens_seen": 201850880,
        "lr": 0.00043398160197958326,
        "train_loss": 4.4763898849487305,
        "grad_norm": 0.589453935623169,
        "tokens_per_sec": 9223.430537668057,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 780,
        "tokens_seen": 204472320,
        "lr": 0.00042958767797162534,
        "train_loss": 4.432747840881348,
        "grad_norm": 0.42424631118774414,
        "tokens_per_sec": 9213.41638626581,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 790,
        "tokens_seen": 207093760,
        "lr": 0.0004251630100501501,
        "train_loss": 4.415499210357666,
        "grad_norm": 0.4507375657558441,
        "tokens_per_sec": 9242.991995406059,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 800,
        "tokens_seen": 209715200,
        "lr": 0.00042070896416334194,
        "train_loss": 4.429708003997803,
        "grad_norm": 0.5151521563529968,
        "tokens_per_sec": 9223.514159156304,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 810,
        "tokens_seen": 212336640,
        "lr": 0.0004162269153287166,
        "train_loss": 4.41208028793335,
        "grad_norm": 0.5692632794380188,
        "tokens_per_sec": 9208.018681983782,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 820,
        "tokens_seen": 214958080,
        "lr": 0.0004117182472086361,
        "train_loss": 4.407542705535889,
        "grad_norm": 0.614780068397522,
        "tokens_per_sec": 9225.393996756486,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 830,
        "tokens_seen": 217579520,
        "lr": 0.0004071843516831563,
        "train_loss": 4.383540630340576,
        "grad_norm": 0.576440155506134,
        "tokens_per_sec": 9211.069740704124,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 840,
        "tokens_seen": 220200960,
        "lr": 0.0004026266284203362,
        "train_loss": 4.373524188995361,
        "grad_norm": 0.407731831073761,
        "tokens_per_sec": 9226.407460308421,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 850,
        "tokens_seen": 222822400,
        "lr": 0.0003980464844441438,
        "train_loss": 4.349218368530273,
        "grad_norm": 0.517975926399231,
        "tokens_per_sec": 9212.902048289052,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 860,
        "tokens_seen": 225443840,
        "lr": 0.000393445333700091,
        "train_loss": 4.327826976776123,
        "grad_norm": 0.5373328328132629,
        "tokens_per_sec": 9205.071644411557,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 870,
        "tokens_seen": 228065280,
        "lr": 0.00038882459661873154,
        "train_loss": 4.358952522277832,
        "grad_norm": 0.502141535282135,
        "tokens_per_sec": 9234.232157681416,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 880,
        "tokens_seen": 230686720,
        "lr": 0.0003841856996771566,
        "train_loss": 4.3279242515563965,
        "grad_norm": 0.4456949234008789,
        "tokens_per_sec": 9230.42062379984,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 890,
        "tokens_seen": 233308160,
        "lr": 0.00037953007495862486,
        "train_loss": 4.349218845367432,
        "grad_norm": 0.4943905174732208,
        "tokens_per_sec": 9234.913743984323,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 900,
        "tokens_seen": 235929600,
        "lr": 0.0003748591597104609,
        "train_loss": 4.302497863769531,
        "grad_norm": 0.3976600468158722,
        "tokens_per_sec": 9240.316175578584,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 910,
        "tokens_seen": 238551040,
        "lr": 0.00037017439590035945,
        "train_loss": 4.300936222076416,
        "grad_norm": 0.4346505403518677,
        "tokens_per_sec": 9223.866462312417,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 920,
        "tokens_seen": 241172480,
        "lr": 0.0003654772297712329,
        "train_loss": 4.255905628204346,
        "grad_norm": 0.39669060707092285,
        "tokens_per_sec": 9227.06227338168,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 930,
        "tokens_seen": 243793920,
        "lr": 0.00036076911139473874,
        "train_loss": 4.276332855224609,
        "grad_norm": 0.4864676892757416,
        "tokens_per_sec": 9216.143814000392,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 940,
        "tokens_seen": 246415360,
        "lr": 0.00035605149422362456,
        "train_loss": 4.260852813720703,
        "grad_norm": 0.4822034239768982,
        "tokens_per_sec": 9229.994798401398,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 950,
        "tokens_seen": 249036800,
        "lr": 0.0003513258346430304,
        "train_loss": 4.287101745605469,
        "grad_norm": 0.41909581422805786,
        "tokens_per_sec": 9213.410646264785,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 960,
        "tokens_seen": 251658240,
        "lr": 0.0003465935915208848,
        "train_loss": 4.229655742645264,
        "grad_norm": 0.4481293261051178,
        "tokens_per_sec": 9237.584799656075,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 970,
        "tokens_seen": 254279680,
        "lr": 0.0003418562257575344,
        "train_loss": 4.229860782623291,
        "grad_norm": 0.4552885591983795,
        "tokens_per_sec": 9211.157597589543,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 980,
        "tokens_seen": 256901120,
        "lr": 0.00033711519983474703,
        "train_loss": 4.255965709686279,
        "grad_norm": 0.555654764175415,
        "tokens_per_sec": 9233.038319662854,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 990,
        "tokens_seen": 259522560,
        "lr": 0.0003323719773642257,
        "train_loss": 4.1786417961120605,
        "grad_norm": 0.462532103061676,
        "tokens_per_sec": 9228.54089876287,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 1000,
        "tokens_seen": 262144000,
        "lr": 0.0003276280226357741,
        "train_loss": 4.243747711181641,
        "grad_norm": 0.5006734132766724,
        "tokens_per_sec": 9204.93377248912,
        "gpu_mem_gb": 8.343266816,
        "test_loss": 4.155561876296997
      },
      {
        "step": 1010,
        "tokens_seen": 264765440,
        "lr": 0.0003228848001652529,
        "train_loss": 4.204190254211426,
        "grad_norm": 0.43232810497283936,
        "tokens_per_sec": 9230.981184115812,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 1020,
        "tokens_seen": 267386880,
        "lr": 0.00031814377424246556,
        "train_loss": 4.232921600341797,
        "grad_norm": 0.4400600790977478,
        "tokens_per_sec": 9320.4666879573,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 1030,
        "tokens_seen": 270008320,
        "lr": 0.0003134064084791152,
        "train_loss": 4.186669826507568,
        "grad_norm": 0.4074428379535675,
        "tokens_per_sec": 9207.844072514905,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 1040,
        "tokens_seen": 272629760,
        "lr": 0.00030867416535696943,
        "train_loss": 4.188347816467285,
        "grad_norm": 0.45108121633529663,
        "tokens_per_sec": 9209.687239272207,
        "gpu_mem_gb": 8.343266816
      },
      {
        "step": 1050,
        "tokens_seen": 275251200,
        "lr": 0.0003039485057763754,
        "train_loss": 4.1860809326171875,
        "grad_norm": 0.45327839255332947,
        "tokens_per_sec": 9465.74578871719,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1060,
        "tokens_seen": 277872640,
        "lr": 0.00029923088860526125,
        "train_loss": 4.160983085632324,
        "grad_norm": 0.4512864649295807,
        "tokens_per_sec": 9437.071553555359,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1070,
        "tokens_seen": 280494080,
        "lr": 0.000294522770228767,
        "train_loss": 4.160336017608643,
        "grad_norm": 0.4241640567779541,
        "tokens_per_sec": 9435.660555876044,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1080,
        "tokens_seen": 283115520,
        "lr": 0.0002898256040996404,
        "train_loss": 4.165769100189209,
        "grad_norm": 0.46942129731178284,
        "tokens_per_sec": 9435.564230279264,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1090,
        "tokens_seen": 285736960,
        "lr": 0.000285140840289539,
        "train_loss": 4.1543474197387695,
        "grad_norm": 0.45766231417655945,
        "tokens_per_sec": 9458.362814200333,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1100,
        "tokens_seen": 288358400,
        "lr": 0.0002804699250413751,
        "train_loss": 4.146728992462158,
        "grad_norm": 0.4677792489528656,
        "tokens_per_sec": 9446.197076395876,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1110,
        "tokens_seen": 290979840,
        "lr": 0.0002758143003228434,
        "train_loss": 4.156279563903809,
        "grad_norm": 0.5296451449394226,
        "tokens_per_sec": 9457.937317601833,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1120,
        "tokens_seen": 293601280,
        "lr": 0.00027117540338126846,
        "train_loss": 4.129363536834717,
        "grad_norm": 0.42078152298927307,
        "tokens_per_sec": 9434.266245157052,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1130,
        "tokens_seen": 296222720,
        "lr": 0.0002665546662999088,
        "train_loss": 4.131554126739502,
        "grad_norm": 0.41437461972236633,
        "tokens_per_sec": 9447.127624780262,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1140,
        "tokens_seen": 298844160,
        "lr": 0.0002619535155558561,
        "train_loss": 4.097118377685547,
        "grad_norm": 0.45212113857269287,
        "tokens_per_sec": 9459.585763090336,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1150,
        "tokens_seen": 301465600,
        "lr": 0.0002573733715796637,
        "train_loss": 4.104660987854004,
        "grad_norm": 0.45581144094467163,
        "tokens_per_sec": 9452.411078053747,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1160,
        "tokens_seen": 304087040,
        "lr": 0.0002528156483168437,
        "train_loss": 4.082998275756836,
        "grad_norm": 0.44276243448257446,
        "tokens_per_sec": 9441.484738373869,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1170,
        "tokens_seen": 306708480,
        "lr": 0.0002482817527913638,
        "train_loss": 4.070329666137695,
        "grad_norm": 0.4023061692714691,
        "tokens_per_sec": 9445.735689211893,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1180,
        "tokens_seen": 309329920,
        "lr": 0.00024377308467128333,
        "train_loss": 4.071288585662842,
        "grad_norm": 0.4181807339191437,
        "tokens_per_sec": 9512.913713921644,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1190,
        "tokens_seen": 311951360,
        "lr": 0.00023929103583665798,
        "train_loss": 4.100168228149414,
        "grad_norm": 0.3974077105522156,
        "tokens_per_sec": 9458.65810928487,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1200,
        "tokens_seen": 314572800,
        "lr": 0.00023483698994984986,
        "train_loss": 4.113120079040527,
        "grad_norm": 0.4370412528514862,
        "tokens_per_sec": 9435.307326807979,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1210,
        "tokens_seen": 317194240,
        "lr": 0.00023041232202837455,
        "train_loss": 4.08484411239624,
        "grad_norm": 0.4019416272640228,
        "tokens_per_sec": 9451.134592490915,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1220,
        "tokens_seen": 319815680,
        "lr": 0.00022601839802041662,
        "train_loss": 4.050220489501953,
        "grad_norm": 0.40536031126976013,
        "tokens_per_sec": 9470.278692919097,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1230,
        "tokens_seen": 322437120,
        "lr": 0.00022165657438314479,
        "train_loss": 4.101251125335693,
        "grad_norm": 0.4492377042770386,
        "tokens_per_sec": 9439.80625553561,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1240,
        "tokens_seen": 325058560,
        "lr": 0.0002173281976639573,
        "train_loss": 4.046950340270996,
        "grad_norm": 0.36984050273895264,
        "tokens_per_sec": 9433.285063106267,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1250,
        "tokens_seen": 327680000,
        "lr": 0.00021303460408478696,
        "train_loss": 4.045447826385498,
        "grad_norm": 0.3956359624862671,
        "tokens_per_sec": 9452.931690213298,
        "gpu_mem_gb": 8.332930048,
        "test_loss": 4.006636929512024
      },
      {
        "step": 1260,
        "tokens_seen": 330301440,
        "lr": 0.00020877711912959274,
        "train_loss": 4.07595682144165,
        "grad_norm": 0.40079793334007263,
        "tokens_per_sec": 9444.29657466257,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1270,
        "tokens_seen": 332922880,
        "lr": 0.00020455705713516746,
        "train_loss": 4.066032409667969,
        "grad_norm": 0.4279555380344391,
        "tokens_per_sec": 9453.968143184262,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1280,
        "tokens_seen": 335544320,
        "lr": 0.00020037572088538595,
        "train_loss": 4.005457401275635,
        "grad_norm": 0.414540559053421,
        "tokens_per_sec": 9467.368676546701,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1290,
        "tokens_seen": 338165760,
        "lr": 0.00019623440120901996,
        "train_loss": 4.06779146194458,
        "grad_norm": 0.4179950952529907,
        "tokens_per_sec": 9449.238996860919,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1300,
        "tokens_seen": 340787200,
        "lr": 0.0001921343765812443,
        "train_loss": 4.032989501953125,
        "grad_norm": 0.36897343397140503,
        "tokens_per_sec": 9452.325703873606,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1310,
        "tokens_seen": 343408640,
        "lr": 0.0001880769127289554,
        "train_loss": 4.013720989227295,
        "grad_norm": 0.3576626777648926,
        "tokens_per_sec": 9376.15819172544,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1320,
        "tokens_seen": 346030080,
        "lr": 0.00018406326224002686,
        "train_loss": 4.0455241203308105,
        "grad_norm": 0.40208709239959717,
        "tokens_per_sec": 9450.472515045749,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1330,
        "tokens_seen": 348651520,
        "lr": 0.0001800946641766198,
        "train_loss": 3.9927210807800293,
        "grad_norm": 0.3913208842277527,
        "tokens_per_sec": 9461.573534771373,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1340,
        "tokens_seen": 351272960,
        "lr": 0.00017617234369267048,
        "train_loss": 4.012138366699219,
        "grad_norm": 0.38519415259361267,
        "tokens_per_sec": 9446.992065397935,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1350,
        "tokens_seen": 353894400,
        "lr": 0.00017229751165566976,
        "train_loss": 4.041934967041016,
        "grad_norm": 0.38456106185913086,
        "tokens_per_sec": 9459.566357868043,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1360,
        "tokens_seen": 356515840,
        "lr": 0.0001684713642728539,
        "train_loss": 4.010764122009277,
        "grad_norm": 0.35836443305015564,
        "tokens_per_sec": 9453.155823880781,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1370,
        "tokens_seen": 359137280,
        "lr": 0.00016469508272192124,
        "train_loss": 4.0318217277526855,
        "grad_norm": 0.3911812901496887,
        "tokens_per_sec": 9455.710961111172,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1380,
        "tokens_seen": 361758720,
        "lr": 0.00016096983278638815,
        "train_loss": 4.004472732543945,
        "grad_norm": 0.374253511428833,
        "tokens_per_sec": 9465.517476454856,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1390,
        "tokens_seen": 364380160,
        "lr": 0.00015729676449569786,
        "train_loss": 4.033885478973389,
        "grad_norm": 0.41857200860977173,
        "tokens_per_sec": 9442.024999335696,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1400,
        "tokens_seen": 367001600,
        "lr": 0.00015367701177019245,
        "train_loss": 4.00750732421875,
        "grad_norm": 0.38255417346954346,
        "tokens_per_sec": 9461.883111192514,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1410,
        "tokens_seen": 369623040,
        "lr": 0.000150111692071058,
        "train_loss": 3.9919097423553467,
        "grad_norm": 0.3920087218284607,
        "tokens_per_sec": 9444.806773094728,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1420,
        "tokens_seen": 372244480,
        "lr": 0.0001466019060553509,
        "train_loss": 4.0008392333984375,
        "grad_norm": 0.3887011706829071,
        "tokens_per_sec": 9459.463017049067,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1430,
        "tokens_seen": 374865920,
        "lr": 0.000143148737236212,
        "train_loss": 3.9802143573760986,
        "grad_norm": 0.3394123911857605,
        "tokens_per_sec": 9455.76163609241,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1440,
        "tokens_seen": 377487360,
        "lr": 0.00013975325164837247,
        "train_loss": 3.9785878658294678,
        "grad_norm": 0.41512858867645264,
        "tokens_per_sec": 9388.160278318403,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1450,
        "tokens_seen": 380108800,
        "lr": 0.0001364164975190568,
        "train_loss": 4.023297309875488,
        "grad_norm": 0.371747225522995,
        "tokens_per_sec": 9450.012793273909,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1460,
        "tokens_seen": 382730240,
        "lr": 0.00013313950494438188,
        "train_loss": 4.018326759338379,
        "grad_norm": 0.34974631667137146,
        "tokens_per_sec": 9446.51424004408,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1470,
        "tokens_seen": 385351680,
        "lr": 0.00012992328557135446,
        "train_loss": 3.996483564376831,
        "grad_norm": 0.4102320671081543,
        "tokens_per_sec": 9446.221123158797,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1480,
        "tokens_seen": 387973120,
        "lr": 0.000126768832285563,
        "train_loss": 3.951352596282959,
        "grad_norm": 0.3640831410884857,
        "tokens_per_sec": 9460.863350258971,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1490,
        "tokens_seen": 390594560,
        "lr": 0.00012367711890466247,
        "train_loss": 3.961181879043579,
        "grad_norm": 0.3735044002532959,
        "tokens_per_sec": 9452.888945562918,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1500,
        "tokens_seen": 393216000,
        "lr": 0.00012064909987774449,
        "train_loss": 3.9770312309265137,
        "grad_norm": 0.4090665578842163,
        "tokens_per_sec": 9457.420092728915,
        "gpu_mem_gb": 8.332930048,
        "test_loss": 3.9230395793914794
      },
      {
        "step": 1510,
        "tokens_seen": 395837440,
        "lr": 0.00011768570999068832,
        "train_loss": 4.0018391609191895,
        "grad_norm": 0.3520536720752716,
        "tokens_per_sec": 9449.496809438018,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1520,
        "tokens_seen": 398458880,
        "lr": 0.00011478786407758039,
        "train_loss": 3.965165615081787,
        "grad_norm": 0.42773035168647766,
        "tokens_per_sec": 9451.266054644297,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1530,
        "tokens_seen": 401080320,
        "lr": 0.00011195645673829443,
        "train_loss": 3.955237627029419,
        "grad_norm": 0.3693581223487854,
        "tokens_per_sec": 9453.485935481083,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1540,
        "tokens_seen": 403701760,
        "lr": 0.00010919236206231772,
        "train_loss": 3.9895033836364746,
        "grad_norm": 0.3440583348274231,
        "tokens_per_sec": 9436.679576184028,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1550,
        "tokens_seen": 406323200,
        "lr": 0.00010649643335890896,
        "train_loss": 3.9612109661102295,
        "grad_norm": 0.4134249687194824,
        "tokens_per_sec": 9451.196612360261,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1560,
        "tokens_seen": 408944640,
        "lr": 0.00010386950289367162,
        "train_loss": 3.948791980743408,
        "grad_norm": 0.3512670695781708,
        "tokens_per_sec": 9451.044277504123,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1570,
        "tokens_seen": 411566080,
        "lr": 0.00010131238163162353,
        "train_loss": 3.9308879375457764,
        "grad_norm": 0.3522687256336212,
        "tokens_per_sec": 9449.800102779629,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1580,
        "tokens_seen": 414187520,
        "lr": 9.882585898684214e-05,
        "train_loss": 3.949946165084839,
        "grad_norm": 0.3460135757923126,
        "tokens_per_sec": 9459.879683700283,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1590,
        "tokens_seen": 416808960,
        "lr": 9.641070257876305e-05,
        "train_loss": 3.9505741596221924,
        "grad_norm": 0.37190619111061096,
        "tokens_per_sec": 9448.357867397626,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1600,
        "tokens_seen": 419430400,
        "lr": 9.406765799520648e-05,
        "train_loss": 3.947978973388672,
        "grad_norm": 0.36786267161369324,
        "tokens_per_sec": 9440.457349893788,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1610,
        "tokens_seen": 422051840,
        "lr": 9.179744856220538e-05,
        "train_loss": 3.9469211101531982,
        "grad_norm": 0.3509611189365387,
        "tokens_per_sec": 9447.53881385496,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1620,
        "tokens_seen": 424673280,
        "lr": 8.960077512070613e-05,
        "train_loss": 3.9454081058502197,
        "grad_norm": 0.3472350835800171,
        "tokens_per_sec": 9447.036830745701,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1630,
        "tokens_seen": 427294720,
        "lr": 8.74783158102103e-05,
        "train_loss": 3.904664993286133,
        "grad_norm": 0.362395316362381,
        "tokens_per_sec": 9447.350004287737,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1640,
        "tokens_seen": 429916160,
        "lr": 8.543072585942522e-05,
        "train_loss": 3.936574697494507,
        "grad_norm": 0.3674508333206177,
        "tokens_per_sec": 9451.375047884027,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1650,
        "tokens_seen": 432537600,
        "lr": 8.345863738398645e-05,
        "train_loss": 3.9618594646453857,
        "grad_norm": 0.339952290058136,
        "tokens_per_sec": 9459.056135053586,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1660,
        "tokens_seen": 435159040,
        "lr": 8.156265919131654e-05,
        "train_loss": 3.9551188945770264,
        "grad_norm": 0.37432655692100525,
        "tokens_per_sec": 9457.99640238491,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1670,
        "tokens_seen": 437780480,
        "lr": 7.974337659267851e-05,
        "train_loss": 3.913573980331421,
        "grad_norm": 0.3527485430240631,
        "tokens_per_sec": 9443.035848598032,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1680,
        "tokens_seen": 440401920,
        "lr": 7.800135122248365e-05,
        "train_loss": 3.9905192852020264,
        "grad_norm": 0.3827366530895233,
        "tokens_per_sec": 9457.73689161944,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1690,
        "tokens_seen": 443023360,
        "lr": 7.633712086490776e-05,
        "train_loss": 3.9179272651672363,
        "grad_norm": 0.3582083284854889,
        "tokens_per_sec": 9448.949325500607,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1700,
        "tokens_seen": 445644800,
        "lr": 7.475119928787104e-05,
        "train_loss": 3.9236204624176025,
        "grad_norm": 0.33809253573417664,
        "tokens_per_sec": 9456.326758589268,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1710,
        "tokens_seen": 448266240,
        "lr": 7.324407608443163e-05,
        "train_loss": 3.89974308013916,
        "grad_norm": 0.352035790681839,
        "tokens_per_sec": 9454.113436040814,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1720,
        "tokens_seen": 450887680,
        "lr": 7.18162165216423e-05,
        "train_loss": 3.8870303630828857,
        "grad_norm": 0.3167040944099426,
        "tokens_per_sec": 9444.0778902512,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1730,
        "tokens_seen": 453509120,
        "lr": 7.046806139691707e-05,
        "train_loss": 3.9460666179656982,
        "grad_norm": 0.3312375545501709,
        "tokens_per_sec": 9451.165135501917,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1740,
        "tokens_seen": 456130560,
        "lr": 6.920002690195159e-05,
        "train_loss": 3.90144681930542,
        "grad_norm": 0.3508581221103668,
        "tokens_per_sec": 9457.238975766786,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1750,
        "tokens_seen": 458752000,
        "lr": 6.80125044942398e-05,
        "train_loss": 3.883685827255249,
        "grad_norm": 0.32670092582702637,
        "tokens_per_sec": 9450.377587512827,
        "gpu_mem_gb": 8.332930048,
        "test_loss": 3.870935332775116
      },
      {
        "step": 1760,
        "tokens_seen": 461373440,
        "lr": 6.69058607762264e-05,
        "train_loss": 3.960287094116211,
        "grad_norm": 0.3546636402606964,
        "tokens_per_sec": 9444.710230041037,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1770,
        "tokens_seen": 463994880,
        "lr": 6.588043738213221e-05,
        "train_loss": 3.935324192047119,
        "grad_norm": 0.36220690608024597,
        "tokens_per_sec": 9447.424525800012,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1780,
        "tokens_seen": 466616320,
        "lr": 6.493655087248739e-05,
        "train_loss": 3.890002965927124,
        "grad_norm": 0.33350083231925964,
        "tokens_per_sec": 9458.037307876399,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1790,
        "tokens_seen": 469237760,
        "lr": 6.40744926364057e-05,
        "train_loss": 3.952266216278076,
        "grad_norm": 0.3358714282512665,
        "tokens_per_sec": 9461.413765052823,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1800,
        "tokens_seen": 471859200,
        "lr": 6.329452880162904e-05,
        "train_loss": 3.9076719284057617,
        "grad_norm": 0.33917826414108276,
        "tokens_per_sec": 9464.510178349812,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1810,
        "tokens_seen": 474480640,
        "lr": 6.259690015237059e-05,
        "train_loss": 3.9095840454101562,
        "grad_norm": 0.3439745306968689,
        "tokens_per_sec": 9458.031929910943,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1820,
        "tokens_seen": 477102080,
        "lr": 6.198182205498184e-05,
        "train_loss": 3.918924570083618,
        "grad_norm": 0.3345470130443573,
        "tokens_per_sec": 9451.978275869027,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1830,
        "tokens_seen": 479723520,
        "lr": 6.144948439146645e-05,
        "train_loss": 3.8558053970336914,
        "grad_norm": 0.37067362666130066,
        "tokens_per_sec": 9454.727508333339,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1840,
        "tokens_seen": 482344960,
        "lr": 6.100005150086138e-05,
        "train_loss": 3.943484306335449,
        "grad_norm": 0.33461445569992065,
        "tokens_per_sec": 9455.223581093316,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1850,
        "tokens_seen": 484966400,
        "lr": 6.063366212850339e-05,
        "train_loss": 3.9200279712677,
        "grad_norm": 0.3501589894294739,
        "tokens_per_sec": 9457.273219858482,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1860,
        "tokens_seen": 487587840,
        "lr": 6.0350429383196814e-05,
        "train_loss": 3.8831727504730225,
        "grad_norm": 0.34928712248802185,
        "tokens_per_sec": 9458.073701103625,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1870,
        "tokens_seen": 490209280,
        "lr": 6.015044070229536e-05,
        "train_loss": 3.8861517906188965,
        "grad_norm": 0.34695732593536377,
        "tokens_per_sec": 9445.548695277068,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1880,
        "tokens_seen": 492830720,
        "lr": 6.0033757824709235e-05,
        "train_loss": 3.9052040576934814,
        "grad_norm": 0.360368937253952,
        "tokens_per_sec": 9458.53591288378,
        "gpu_mem_gb": 8.332930048
      },
      {
        "step": 1888,
        "tokens_seen": 494927872,
        "lr": 6.000041677184567e-05,
        "train_loss": 3.9007201194763184,
        "grad_norm": 0.3267645537853241,
        "tokens_per_sec": 9458.230639595133,
        "gpu_mem_gb": 8.332930048,
        "test_loss": 3.8522284269332885
      }
    ],
    "eval_points": [
      {
        "step": 250,
        "tokens_seen": 65536000,
        "lr": 0.0005907999730980484,
        "train_loss": 5.877780437469482,
        "grad_norm": 0.41792431473731995,
        "tokens_per_sec": 9182.715626069394,
        "gpu_mem_gb": 8.343266816,
        "test_loss": 5.811882400512696
      },
      {
        "step": 500,
        "tokens_seen": 131072000,
        "lr": 0.0005363228810953375,
        "train_loss": 5.0670857429504395,
        "grad_norm": 0.5519139170646667,
        "tokens_per_sec": 9238.019708918915,
        "gpu_mem_gb": 8.343266816,
        "test_loss": 4.971816849708557
      },
      {
        "step": 750,
        "tokens_seen": 196608000,
        "lr": 0.00044267180233604255,
        "train_loss": 4.487407207489014,
        "grad_norm": 0.4531519114971161,
        "tokens_per_sec": 9219.978384585376,
        "gpu_mem_gb": 8.343266816,
        "test_loss": 4.421845388412476
      },
      {
        "step": 1000,
        "tokens_seen": 262144000,
        "lr": 0.0003276280226357741,
        "train_loss": 4.243747711181641,
        "grad_norm": 0.5006734132766724,
        "tokens_per_sec": 9204.93377248912,
        "gpu_mem_gb": 8.343266816,
        "test_loss": 4.155561876296997
      },
      {
        "step": 1250,
        "tokens_seen": 327680000,
        "lr": 0.00021303460408478696,
        "train_loss": 4.045447826385498,
        "grad_norm": 0.3956359624862671,
        "tokens_per_sec": 9452.931690213298,
        "gpu_mem_gb": 8.332930048,
        "test_loss": 4.006636929512024
      },
      {
        "step": 1500,
        "tokens_seen": 393216000,
        "lr": 0.00012064909987774449,
        "train_loss": 3.9770312309265137,
        "grad_norm": 0.4090665578842163,
        "tokens_per_sec": 9457.420092728915,
        "gpu_mem_gb": 8.332930048,
        "test_loss": 3.9230395793914794
      },
      {
        "step": 1750,
        "tokens_seen": 458752000,
        "lr": 6.80125044942398e-05,
        "train_loss": 3.883685827255249,
        "grad_norm": 0.32670092582702637,
        "tokens_per_sec": 9450.377587512827,
        "gpu_mem_gb": 8.332930048,
        "test_loss": 3.870935332775116
      },
      {
        "step": 1888,
        "tokens_seen": 494927872,
        "lr": 6.000041677184567e-05,
        "train_loss": 3.9007201194763184,
        "grad_norm": 0.3267645537853241,
        "tokens_per_sec": 9458.230639595133,
        "gpu_mem_gb": 8.332930048,
        "test_loss": 3.8522284269332885
      }
    ],
    "final": {
      "step": 1888,
      "tokens_seen": 494927872,
      "lr": 6.000041677184567e-05,
      "train_loss": 3.9007201194763184,
      "grad_norm": 0.3267645537853241,
      "tokens_per_sec": 9458.230639595133,
      "gpu_mem_gb": 8.332930048,
      "test_loss": 3.8522284269332885
    },
    "summary": {
      "steps": 1888,
      "tokens_seen": 494927872,
      "train_loss": 3.9007201194763184,
      "test_loss": 3.8522284269332885,
      "perplexity": 47.09790060719377,
      "tokens_per_sec": 9451,
      "hours": 14.5,
      "sessions": 2,
      "gpu": "NVIDIA Tesla T4 (16 GB)",
      "precision": "fp16 autocast + GradScaler",
      "optimizer": "AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices",
      "schedule": "100-step warmup + cosine decay to 10%",
      "tokens_per_step": 262144,
      "sequences_per_step": 256,
      "grad_accumulation": 64,
      "total_steps": 1888,
      "max_tokens": 500000000
    }
  },
  "evaluation": {
    "base": {
      "test_loss": 3.890624613761902,
      "perplexity": 48.94144647965239,
      "test_windows": 200,
      "hellaswag_acc": 0.31,
      "hellaswag_acc_norm": 0.312,
      "hellaswag_stderr": 0.02071984555926998,
      "hellaswag_examples": 500,
      "device": "cpu",
      "weights": "artifacts\\runs\\pretrain\\best.pt"
    },
    "sft_smoke": {
      "model": {
        "n": 5,
        "exact_match": 0.0,
        "cer": 0.7826036756944128,
        "number_preservation": 0.2,
        "failure_rate": 1.0,
        "over_edit_rate": 1.0
      },
      "baseline_copy": {
        "n": 5,
        "exact_match": 0.2,
        "cer": 0.03377169182886154,
        "number_preservation": 1.0,
        "failure_rate": 0.0,
        "over_edit_rate": 0.0
      },
      "baseline_rule": {
        "n": 5,
        "exact_match": 0.2,
        "cer": 0.030298348155975152,
        "number_preservation": 1.0,
        "failure_rate": 0.0,
        "over_edit_rate": 0.0
      },
      "by_task": {
        "punctuation": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.7755581668625147,
          "number_preservation": 0.0,
          "failure_rate": 1.0
        },
        "typos": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.7915194346289752,
          "number_preservation": 0.0,
          "failure_rate": 1.0
        },
        "spacing": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.7239819004524887,
          "number_preservation": 1.0,
          "failure_rate": 1.0
        },
        "combined": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.7508833922261484,
          "number_preservation": 0.0,
          "failure_rate": 1.0
        },
        "identity": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.8710754843019372,
          "number_preservation": 0.0,
          "failure_rate": 1.0,
          "over_edit_rate": 1.0
        }
      },
      "n": 5,
      "weights": "artifacts/runs/sft/best.pt",
      "device": "cpu"
    },
    "standard": [
      "Held-out next-token cross-entropy on windows the model never trained on",
      "Perplexity = exp(loss), the effective number of equally likely next tokens",
      "HellaSwag validation: pick 1 of 4 endings; report acc and length-normalised acc_norm",
      "Standard error for HellaSwag: sqrt(p(1-p)/n)"
    ],
    "caveat": "Full split is 4,882 test windows and 10,042 HellaSwag examples; the values shown were measured on a CPU-sized subset. Metrics are computed with the same definitions as the full run, so they can be refreshed on a GPU without changing the code."
  },
  "samples": {
    "weights": "artifacts\\runs\\pretrain\\best.pt",
    "temperature": 0.8,
    "top_k": 50,
    "seed": 2104,
    "samples": [
      {
        "prompt": "The capital of France is",
        "greedy": "The capital of France is the capital of France.\nThe capital of France is the capital of France.\nThe capital of France is the capital of France.\nThe capital of France is the capital of France.\nThe capital of France is the capital of France.\n",
        "sampled": "The capital of France is the seat of the United States Senate.\nThe constitution is the supreme court of the world. It is the supreme court of the world. It is the central government of France, with the Republic of France, the Republic of France, and with the"
      },
      {
        "prompt": "Photosynthesis is the process by which",
        "greedy": "Photosynthesis is the process by which the body is able to produce a chemical reaction.\nThe process is called the \u201cflux\u201d. The process is called the \u201cflux\u201d. The process is called the \u201cflux\u201d. The process is",
        "sampled": "Photosynthesis is the process by which the chemical molecules move when there's no oxygen in your body. When you're an organic, chemical, air, and water molecules, all of your body is created by the food you eat. And you do have to be the first to do it"
      },
      {
        "prompt": "In 1969, the first humans",
        "greedy": "In 1969, the first humans to be born in the United States, was born in the United States in the United States in the United States in the United States in the United States in the United States in the United States in the United States in the United States in the United States",
        "sampled": "In 1969, the first humans on the Moon were killed in the 1960s. From 1977 to 1974, the first human deaths in Australia was attributed to an endangered species in the United States.\nIn 1984, the Australia Conservation Commission decided to be the first ever to be the first"
      },
      {
        "prompt": "To make a good cup of tea, you should",
        "greedy": "To make a good cup of tea, you should be able to make a good cup of tea.\n- You should be able to make a good cup of tea.\n- You should be able to make a good cup of tea.\n- You should be able to make a good cup of",
        "sampled": "To make a good cup of tea, you should avoid losing weight, while taking it with a glass of coffee, or not to eat any other vegetables. When you eat, you should avoid consuming vegetables or other fruits and vegetables.\n- Eat vegetables that contain high amounts of vitamin C (salt"
      },
      {
        "prompt": "The main difference between a virus and a bacterium is",
        "greedy": "The main difference between a virus and a bacterium is that it is not a disease.\nThe virus is a virus that is transmitted by the body. It is transmitted by the body. It is transmitted by the body. It is transmitted by the body.\nThe virus is transmitted by the body.",
        "sampled": "The main difference between a virus and a bacterium is that it is very difficult to eradicate, say, something like a disease, or being infected, is a very common problem.\nIt is common, among the people who are the most prevalent in the world. The common viral diseases are:\n-"
      }
    ]
  },
  "sft": {
    "config": {
      "source": {
        "data_dir": "artifacts/data/fineweb_edu",
        "max_tokens": 500000000,
        "test_ratio": 0.01,
        "split_seed": 2104,
        "chunk_min_words": 20,
        "chunk_max_words": 120,
        "max_input_tokens": 160
      },
      "sizes": {
        "train": 100000,
        "val": 500,
        "test_per_task": 2000,
        "test_identity": 500
      },
      "mix": {
        "punctuation": 0.2,
        "typos": 0.2,
        "spacing": 0.2,
        "combined": 0.35,
        "identity": 0.05
      },
      "noise": {
        "punctuation": {
          "variants": {
            "lower_only": 0.2,
            "punct_only": 0.3,
            "both": 0.5
          }
        },
        "typos": {
          "rate": [
            0.01,
            0.08
          ],
          "ops": {
            "swap": 0.25,
            "delete": 0.25,
            "insert": 0.15,
            "substitute": 0.25,
            "duplicate": 0.1
          }
        },
        "spacing": {
          "strength": [
            0.05,
            0.3
          ],
          "ops": {
            "merge": 0.35,
            "split": 0.25,
            "double_space": 0.15,
            "line_break": 0.15,
            "hyphen_break": 0.1
          }
        },
        "combined": {
          "num_ops": [
            2,
            3
          ]
        }
      },
      "instructions": {
        "punctuation": [
          "Add the missing punctuation and capitalization.",
          "Restore the punctuation and capital letters in the text.",
          "Fix the punctuation and capitalization.",
          "Rewrite the text with correct punctuation and capitalization.",
          "Put the punctuation and capital letters back."
        ],
        "typos": [
          "Fix the spelling mistakes in the text.",
          "Correct the typos.",
          "Rewrite the text without spelling errors.",
          "Fix all typing errors in the following text.",
          "Correct the misspelled words."
        ],
        "spacing": [
          "Fix the spacing and line breaks in the text.",
          "Repair the broken spacing in the text.",
          "Remove the stray line breaks and fix the spaces between words.",
          "Rejoin the split words and fix the spacing.",
          "Clean up the spacing."
        ],
        "combined": [
          "Clean up this text.",
          "Fix the errors in the text.",
          "Correct the spelling, punctuation and spacing.",
          "Rewrite the text so it is clean and correct.",
          "Edit the text to fix all mistakes."
        ]
      },
      "seed": 2104,
      "output_dir": "artifacts/sft",
      "train": {
        "base_weights": "artifacts/runs/pretrain/best.pt",
        "base_repo": "Sarthakhq/sarthllm-runs",
        "out_dir": "artifacts/runs/sft",
        "epochs": 1,
        "batch_size": 8,
        "lr": 5e-05,
        "min_lr": 5e-06,
        "warmup_ratio": 0.05,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "eval_every": 50,
        "log_every": 10,
        "seed": 2104,
        "max_steps": null
      }
    },
    "meta": {
      "source": {
        "data_dir": "artifacts/data/fineweb_edu",
        "max_tokens": 500000000,
        "test_ratio": 0.01,
        "split_seed": 2104,
        "chunk_min_words": 20,
        "chunk_max_words": 120,
        "max_input_tokens": 160
      },
      "sizes": {
        "train": 120,
        "val": 20,
        "test_per_task": 8,
        "test_identity": 8
      },
      "mix": {
        "punctuation": 0.2,
        "typos": 0.2,
        "spacing": 0.2,
        "combined": 0.35,
        "identity": 0.05
      },
      "counts": {
        "train": 120,
        "val": 20,
        "test": 40
      },
      "train_chunks": 120,
      "test_chunks": 40,
      "seed": 2104
    },
    "runs": [
      {
        "step": 1,
        "train_loss": 2.713869333267212,
        "val_loss": 2.2526280760765074,
        "lr": 5e-05,
        "grad_norm": 15.611565589904785
      },
      {
        "step": 2,
        "train_loss": 2.275740623474121,
        "val_loss": 2.230314552783966,
        "lr": 5e-05,
        "grad_norm": 8.90392780303955
      }
    ],
    "smoke": {
      "model": {
        "n": 5,
        "exact_match": 0.0,
        "cer": 0.7826036756944128,
        "number_preservation": 0.2,
        "failure_rate": 1.0,
        "over_edit_rate": 1.0
      },
      "baseline_copy": {
        "n": 5,
        "exact_match": 0.2,
        "cer": 0.03377169182886154,
        "number_preservation": 1.0,
        "failure_rate": 0.0,
        "over_edit_rate": 0.0
      },
      "baseline_rule": {
        "n": 5,
        "exact_match": 0.2,
        "cer": 0.030298348155975152,
        "number_preservation": 1.0,
        "failure_rate": 0.0,
        "over_edit_rate": 0.0
      },
      "by_task": {
        "punctuation": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.7755581668625147,
          "number_preservation": 0.0,
          "failure_rate": 1.0
        },
        "typos": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.7915194346289752,
          "number_preservation": 0.0,
          "failure_rate": 1.0
        },
        "spacing": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.7239819004524887,
          "number_preservation": 1.0,
          "failure_rate": 1.0
        },
        "combined": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.7508833922261484,
          "number_preservation": 0.0,
          "failure_rate": 1.0
        },
        "identity": {
          "n": 1,
          "exact_match": 0.0,
          "cer": 0.8710754843019372,
          "number_preservation": 0.0,
          "failure_rate": 1.0,
          "over_edit_rate": 1.0
        }
      },
      "n": 5,
      "weights": "artifacts/runs/sft/best.pt",
      "device": "cpu"
    },
    "tasks": [
      {
        "task": "punctuation",
        "input": "lowercased and/or punctuation removed",
        "target": "original text"
      },
      {
        "task": "typos",
        "input": "character swaps, deletes, inserts, keyboard neighbours",
        "target": "original text"
      },
      {
        "task": "spacing",
        "input": "merged/split words, double spaces, hard breaks",
        "target": "original text"
      },
      {
        "task": "combined",
        "input": "2-3 corruptions stacked",
        "target": "original text"
      },
      {
        "task": "identity",
        "input": "already-clean text",
        "target": "unchanged text"
      }
    ],
    "status": "The full SFT code path exists: seeded corruption, JSONL split builder, response-only loss mask, warm-start trainer, exact match / CER / over-edit / number-preservation metrics, rule baselines, and an evaluator. A 120-example / 2-step smoke run proved the pipeline end to end; it is not a quality result and is labelled as such."
  },
  "generated_from": {
    "metrics_records": 189,
    "has_eval": true,
    "has_samples": true
  }
};
