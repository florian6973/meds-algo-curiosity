# Changes

## 0.1.12 (2026-12-26)

- Fix 0.1.11's task horizon: it changed the algorithm's configuration (`horizon_days`, `max_attempts`), so
  `infer_trajectories` given the task files refused the pretrained model ("Fitted algorithm/configuration mismatch").
  The task horizon now applies to generation only (`Curiosity.generation_settings`); the configuration stays the
  one recorded with the pretrained model, and the trajectories' `payload.json` records the horizon and attempts used.
  Regression test: generation through the repository with a fixed-horizon task and a pretrained model.

## 0.1.11 (2026-12-26)

- Futures are generated to the task's horizon (`horizon_from_task`, default true). When `infer_trajectories` is
  given the task files (`external_task_criteria_file`, `external_predicates_file`), the horizon becomes
  max(`horizon_days`, the task's horizon): the furthest fixed offset after the prediction time reached by any
  all-temporal branch of the task's normal form (`aces_relaxations`), e.g. 1,825 days for a label window 30 + 1,795
  days ahead. `max_attempts` scales by the same ratio, so the token budget per day of future is unchanged. Before,
  every future stopped at 365 days, so on 730- to 2,190-day tasks the label could not be resolved after year one.
  Tasks that are not future-only, or whose windows end at an event, keep `horizon_days`.
- SGLang generation checks the horizon between chunks (`generation_chunk_tokens`, default 512): each attempt's
  `max_new_tokens` are asked for in calls of at most that many tokens, and a future that passes its horizon stops
  within one chunk instead of generating to the end of the attempt. The model sees the same context as with one call
  per attempt; `generation_chunk_tokens: null` reproduces the futures of 0.1.10.

## 0.1.10 (2026-12-22)

- `preprocess_data` stores the train and tuning splits' training sequences (`sequences/<split>/tokens.npy`, int32,
  and `offsets.npy`), and `pretrain` (and `with_data`'s `train_windows`) read them instead of rebuilding them from
  the events in every run. Building them is CPU work proportional to the dataset (about 0.9 us per token): on
  MIMIC-IV (1.3B training and tuning tokens) it added about 40 minutes to every pretraining run, with the GPU idle,
  which dominated the short budget runs of a scaling study. The stored sequences are exactly the ones built from
  the events (tested), so training is unchanged; `payload.json` records each split's sequence and token counts.
  Artifacts prepared by 0.1.9 and earlier (no `sequences/`) still work: their sequences are built as before.
  Prompts for inference are still built from the events, at each prediction time.

## 0.1.9 (2026-12-16)

- Scaling studies: `CuriosityConfig.train_windows`, filled by `with_data` from a prepared artifact's train split: how
  many `context_length`-token windows one pass of pretraining covers, so a budget run's epochs are its tokens /
  (`train_windows` x `context_length`). Informational, never used in training. It is released with the vocabulary
  size as a dataset value by smstl scaling sweeps.

## 0.1.8 (2026-12-15)

- Scaling studies: `CuriosityConfig` implements meds-algorithm's `ScalableNNConfig`. `n_params()` is the Qwen2
  model's exact non-embedding parameter count (every parameter but the tied token embedding; tested against the
  instantiated model), `train_flops_per_token(context)` counts 3 x forward FLOPs (matrix multiplications, the tied
  output projection included, and attention), and `config_for_params(n, aspect=64)` picks heads of `head_dim` and
  `layers = round(width / aspect)`. The FLOPs need the vocabulary size, the new `vocabulary_size`, which
  `with_data(prepared_data_dir)` reads from `vocabulary.json` and pretraining fills in. Setting `train_flops_budget`
  makes `pretrain` a budget run: stage 1 only, a cosine schedule over exactly the optimizer steps the budget buys
  (passes over the data run back to back), no early stopping, the final weights kept, and `budget_evaluations`
  tuning evaluations written to `scaling/run.json` for scale-ladder. `max_epochs`, stage 2 and checkpoints do not
  apply to budget runs. Ordinary pretraining and stage-1 checkpoint keys are unchanged.
- Requires `meds-algorithm==0.4.0a10`, the first release with the scaling interface; the MEDS-DEV descriptor
  moves to 0.4.0a8's `profile`/`steps` format (`infer_trajectories` generates for `held_out`, the split MEDS-DEV
  predicts by default, since only the predict step receives `{split}`).

## 0.1.7 (2026-12-15)

- `preprocess_data` fits the vocabulary without loading the training split: on MIMIC-IV (881M events) 0.1.6 collected
  every train event in memory and was killed at 250 GB within two minutes. Per-code counts, the kept result and
  attribute values, the per-subject start times and the race rows are now aggregated by polars' streaming engine,
  and the exact value-bucket quantiles are computed a batch of codes at a time (about 100M values per batch; a larger
  code alone), so peak memory follows the shards read concurrently and the largest batch, not the split. The
  vocabulary is byte-identical to 0.1.6's (tested against the 0.1.6 fit on a synthetic multi-shard split).
- `pretrain` keeps each split's sequences as one flat int32 token array with offsets instead of one int64 array per
  subject, and packs each epoch's windows directly in the shuffled order: about 8 instead of 24 bytes per training
  token. Same sequences, order, windows, batches and stage-1 checkpoint key as 0.1.6.
- `infer_trajectories` accepts optional `external_task_criteria_file` / `external_predicates_file` and, when given,
  first runs `predict_zero_shot_materialized`'s task check (`check_task_generable`: every predicate the task needs after
  the prediction time must match some event the fitted vocabulary can generate), so a task that would fail it stops
  in seconds with the same error and a non-zero exit, before the model is loaded or SGLang started (on the cluster such
  tasks spent 6-21 GPU minutes generating first). Both steps call the same function, so they give the same verdict.
  The futures do not depend on the task; without the arguments the step runs as before. The MEDS-DEV descriptor
  (`algorithms/zero_shot_materialized/model.yaml`) passes `{task_criteria_path}` and `{predicates_path}` to it.

- `pretrain` resumes after being killed (a MIMIC-IV run has a 48 h SLURM limit). 0.1.6 saved stage 1 only once
  finished, and only with `checkpoint_dir` set, so a job killed at epoch 7 of 20 started again at epoch 1. Stage 1
  now saves its whole state after every epoch (model, optimizer, learning-rate schedule, numpy and torch random
  states, history, best epoch's weights and loss, early-stopping counter, step, next epoch; atomically: a partial
  file renamed over the previous one) and a rerun continues after the last saved epoch ("stage 1: resuming from
  checkpoint ... after epoch k/N") with the same history and weights as an uninterrupted run (bitwise on CPU). A
  finished stage 1 is skipped as before. Stage 2 (about 1.5 passes at twice the context, hours on MIMIC-IV) saves
  its state after every pass and deletes it when done. Checkpoints are reused only under the same stage-1 key
  (training and tuning tokens, seed, vocabulary, stage-1 settings), and stage 2's only with the same stage-2 settings.
  Without `checkpoint_dir` they go to `<input_data_dir>/.curiosity-checkpoints/`: the runner publishes the output
  from a staging directory it deletes on failure and replaces the output on `do_overwrite`, whereas a rerun reads
  the same prepared-data directory; they are removed once the model is saved. An explicit `checkpoint_dir` wins
  and is kept. The CLI turns SIGTERM (SLURM's signal at the time limit) into an exit that runs cleanup, so the
  runner releases its `.<output>.lock`; otherwise the retry stopped at "Artifact is locked".

## 0.1.6 (2026-12-13)

- SGLang backend: re-prompts keep `generation_context - max_new_tokens - 1` tokens, since SGLang rejects a request
  whose prompt + `max_new_tokens` reaches the context length (first GPU run: a 12,384-token prompt + 4,000 at a
  16,384 context). The "hf" loop keeps one token more.
- Optional SGLang generation backend: `generation_backend: sglang` runs `infer_trajectories`' procedure (attempts,
  left-truncated re-prompts, stop tokens, horizon) on SGLang's offline engine; `hf` (this package's loop) stays the
  default. `sglang_deterministic` (default on) seeds each attempt of each future so results do not depend on batching;
  `sglang_mem_fraction_static` and `sglang_attention_backend` are passed to SGLang. The horizon is applied after each
  attempt. SGLang is not a dependency: see README "SGLang backend". The trajectories payload records the backend.

## 0.1.5 (2026-11-30)

- Faster generation. On NWICU 0.1.4 took 29 minutes per prediction time (100 futures of ~1,800 tokens). Now:
  - bf16 weights on CUDA (training computes in bf16), so attention uses the fused SDPA kernels and never
    materializes the attention matrix (0.1.4 peaked at 28 GB on a 3,870-token prompt);
  - futures of several prediction times share a batch (prompts sorted by length, left-padded with an attention
    mask and per-row positions), so the few futures that run to the token budget are paid once per batch instead
    of once per prediction time; only futures still running are re-prompted in later attempts;
  - each attempt gets one preallocated (static) attention cache sized to its context plus `max_new_tokens`,
    instead of a cache re-copied at every token, filled in 512-token chunks so activations stay small at any
    prompt length (a draft re-prompted 100 futures x ~7,900 tokens at once and ran out of memory); positions are
    passed explicitly, so the cache length is never read back from the GPU;
  - stopping (death, end of record, horizon) is decided on the GPU; the host checks whether any future is still
    running every 32 tokens instead of reading every future after every token;
  - `generation_batch_size` (now the most futures per batch, across prediction times) defaults to as many as fit
    in about 70% of the available GPU memory, counting memory PyTorch has reserved but not allocated (a draft
    counted only driver-free memory, so prediction times after the first got small groups);
  - tokens are written into a preallocated buffer instead of re-concatenating the sequence.
- Futures depend neither on batching nor on the other prediction times in a batch: each token's random number is
  a hash of (key seed, future index, step). Draws therefore differ from 0.1.4 for the same seed.
- `infer_trajectories` logs progress per batch of prediction times.
- `transformers<5.40`: that release removes the `past_key_values` argument the generation loop uses.

## 0.1.4 (2026-11-30)

- `infer_trajectories` no longer runs out of GPU memory on long prompts. It ran all 100 futures as one batch,
  reprocessed the prompt (up to 12,384 tokens) for each of them in float32 and kept the logits of every prompt
  position: about 48 GB of logits and 60 GB of attention cache for Curiosity-S. The prompt is now processed once per
  prediction time and its cache copied to each group of `generation_batch_size` (default 20) futures, only the
  last position's logits are computed, and generation runs in bf16 on CUDA as training does.
- Progress is streamed to the step log (`logs/<step>.log`, the SLURM output) while steps run: pretraining phases
  with their planned sizes, about one line a minute (step out of total, train loss, learning rate, throughput),
  epoch and tuning losses and the kept epoch; generation and task-evaluation progress with time left. Only
  aggregates and configuration are logged, never subject IDs, times, codes, values or predictions. `LOG_LEVEL`
  sets the level.
- Stage 2 no longer runs out of GPU memory where stage 1 fits: it uses `batch_size × context_length /
  extended_context_length` sequences per micro-batch (same tokens per micro-batch, same optimizer steps).
- Stage 2's length is measured in passes over the training data, so it scales with the dataset:
  `extension_warmup_epochs` (0.007) + `extension_epochs` (1.5). The paper's "1,000 steps followed by 1.5 epochs" over
  its 289B-token training split processed 435.6B tokens, so the 1,000 steps were about 0.7% of a pass; ported as a
  fixed 1,000 steps of 512 sequences they were about 100 passes over NWICU. **Breaking:** `extension_steps` is
  removed (configs that set it must use `extension_warmup_epochs`).
- Optional `checkpoint_dir`: stage 1 is saved there and reused by a later run with the same data, seed and stage-1
  settings (a different `batch_size` included), so a failure in stage 2 does not repeat stage 1.

## 0.1.3 (2026-11-24)

- Requires `meds-algorithm==0.4.0a7`: `curiosity-meds run execution=slurm …` now works from a PyPI install (the runner
  records the installed version and every SLURM job checks it), not only from a Git checkout.

## 0.1.2 (2026-11-24)

- 100 sampled futures per prediction time by default (`n_samples`; was 60, the paper's 365-day mortality setting).

## 0.1.1 (2026-11-24)

- Dataset-agnostic tokenization (a documented adaptation of the papers): every MEDS code is one whole-code token, with
  no event categories, category files or ICD/ATC hierarchy split. A code with at least `min_bucket_observations`
  numeric values gets the 30 shared value-bucket tokens; codes with text values get result tokens; the optional
  `route`, `dose`, `frequency` columns give attribute tokens on any row. One frequency threshold
  (`min_code_count`, `min_code_share`) for every code: rarer codes become `[UNK]`. The latest value of each numeric
  code in each 6-hour window is kept (`downsample_hours`). `MEDS_BIRTH` and `MEDS_DEATH` remain special.
- Optional `hierarchy_file`: YAML rules (a code regex, then a `separator` or character `widths`) split matching codes
  after the matched prefix into a head token and depth-tagged sub-tokens, so rare codes share their ancestors' tokens.
  Example shipped: `curiosity_meds/hierarchies/MIMIC-IV.yaml` (ICD diagnoses 3/2/2).
- Predictions include `predicted_boolean_value` (probability ≥ 0.5) next to the probability: MEDS-DEV's evaluation
  (meds-evaluation) requires it, so 0.1.0 predictions could not be evaluated there.
- Any MEDS dataset runs without per-dataset configuration, and any task whose codes occur in training can be
  answered (e.g. MEDS-DEV's hypotension task on mean arterial pressure).

## 0.1.0 (2026-11-24)

- Curiosity-0826 (arXiv 2611.15710) as a `zero_shot_materialized` MEDS algorithm, replacing the earlier
  Curiosity-0226 port: BOS-first sequences, age/year at start of timeline with pediatric buckets, birth,
  gestational age and birth weight, death with causes and EOS, right-censoring padding, lab collection markers,
  30-bucket labs, non-numeric labs, binned vitals, ATC-split medications with attributes and a patient-reported
  flag, and two-stage context extension to 16,384 tokens with unscaled RoPE.
- Prompts are built from what is recorded at or before each prediction time; prompt-level temporal-invariance
  tests complement the shared future-blind conformance rerun.
- Model size presets (`size`: small, medium, large, xlarge): Curiosity-0226 S/M/L and a 40-layer ~4.2B model for
  Curiosity-0826-4B.
- MIMIC-IV category file matches MIMIC-IV-MEDS 0.4.0 (MEDS-DEV's current build) and 0.1.0; race also comes from
  `RACE//` events.
- `aces-relaxations` from PyPI (0.1.0); `meds-algorithm` with the temporal-leakage conformance (0.4.0a6).
