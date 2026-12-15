# Implementation report: Curiosity

## Source

- Paper: Nagarathnam et al., "Curiosity-0826-4B: Generative Medical Event Sequence Modeling Across Pediatric and
  Adult Populations", arXiv:2611.15710 **v1** (2026-11-11), read in full. Its Sec. 2 lists every tokenization change
  from Curiosity-0226-1B and states that "representations not discussed are unchanged from Curiosity-0226-1B".
- Unchanged parts follow Curiosity-0226: Waxler et al., "Generative Medical Event Models Improve with Scale",
  arXiv:2508.12104 **v3** (2025-11-07), Sec. 5 and Appendices A-J. This repository implemented 0226 first
  (commits up to `9299e39`); it now implements 0826 only.
- No code, weights or data were released for either paper (Epic Cosmos is not public): this is a **paper-only**
  port. Every behavior is taken from the papers or is a recorded adaptation.
- Cited source used for an unspecified detail: ETHOS time tokens (Renc et al. 2024, `ipolharvard/ethos-paper`
  `ethos/tokenize/special_tokens.py`, commit a1f03ec), which the 0226 paper says it adapted.
- Reused packages: `aces-relaxations==0.1.0` (PyPI; ACES extraction of the task on history + futures), `es-aces`
  0.7.4, HF `transformers` (`Qwen2ForCausalLM`, the 0226 architecture), `torch`.
- Template: MEDS_algorithm_template @ `731e759` (temporal-leakage conformance, #52); core `meds-algorithm==0.4.0a7` (temporal-leakage conformance; SLURM runs from an installed release),
  contract v4.

## Scientific assumptions and decisions

- Mode: **confirmation required** (default; exploratory mode was not enabled).
- Unresolved blocking questions: none.
- Provisional choices still requiring review before a faithful-reproduction claim: the dataset-agnostic tokenization (a deliberate adaptation, below), the
  downsampling window anchoring and the stage-2 learning rate (routine). This is a MIMIC-IV adaptation of an Epic-Cosmos model and cannot
  reproduce the paper's numbers.

| Missing/conflicting detail | Sources consulted | Options and scientific consequences | Choice/rationale and status | User decision or source resolution | Affected code/tests/results |
|---|---|---|---|---|---|
| Which version to implement | 0226 and 0826 papers | Keep both behind a switch / 0826 only | 0826 only | **Confirmed** by Florent (2026-11-20): "just use the last curiosity version, don't try to make it generic"; pediatric/birth representations must stay supported for other datasets (birth tokens later superseded by the dataset-agnostic decision below; pediatric age buckets kept) | whole package |
| Event categories and code hierarchy (dataset-agnostic tokenization) | 0226 Sec. 5.2 and 0826 Sec. 2: a fixed vocabulary of event types (ICD diagnoses split 3/2/2, top numeric labs with 30 buckets, non-numeric labs, Table 2 vitals with clinical bins, ATC medications split 3/2/rest with route/dose/frequency tokens, procedures, births, causes of death); codes outside these types are excluded. Previous port: `curiosity_*` ACES predicates per dataset mapped codes to these types (only MIMIC-IV mapped), then an `other` catch-all | (1) paper categories with a category file per dataset; (2) categories plus `other`; (3) **no categories**: every code a whole token. (3) runs on any MEDS dataset with no per-dataset work and answers any task whose codes occur in training; it loses the code hierarchy (rare diagnoses and drugs no longer share ICD/ATC sub-tokens), clinical vital bins and unit merging (kg and lb stay distinct codes) | (3), as an explicit adaptation: every code one whole-code token (no ICD/ATC split); a code with ≥ `min_bucket_observations` (500) numeric training values gets the 30 shared percentile-bucket tokens (0826 Sec. 2.3.4) — numeric codes need no category; value-less rows of codes with text values get result tokens, rare results `RESULT//[OTHER]`, no result `RESULT//[MISSING]` (0826 Sec. 2.3.2 applied to every code); the optional `route`, `dose`, `frequency` columns give attribute tokens on any row (0826 Sec. 2.6; the ETL decides whether route is a column or part of the code); one frequency threshold for codes, result and attribute values: ≥ max(`min_code_count` = 10, `min_code_share` = 1e-6 × training events); rarer codes become `[UNK]` (as in the paper), rarer results `[OTHER]`, rarer attribute values no token; the latest value of each numeric code in each 6-hour window (0826 Sec. 2.4, applied to every numeric code). Only MEDS standard codes are special: `MEDS_BIRTH` dates the age token, `MEDS_DEATH` is placed at the end of its date and followed by EOS. Category files, `curiosity_*` predicates, Table 2 vital bins, gestational-age and birth-weight tokens, causes of death after death and the patient-reported flag are removed | **Confirmed** by Florent (2026-11-24): "for the numerics we don't need a category, we just do the discretization into bins when meds code has numerics ... we will skip hierarchy decomposition so that it is dataset agnostic. i know this is slightly different from the paper"; text results "yes give result tokens for text values"; route/dose/frequency columns "yes"; threshold "yes but let's do unk to be closer to the paper"; downsampling "keep"; category path "remove". Supersedes "paper categories only" (2026-11-09) and the `other` category (2026-11-24, PR #5 before this change) | `_tokenizer.py`, `config.py` (`min_code_count`, `min_code_share`, `min_bucket_observations`, `downsample_hours`); `test_every_code_is_one_whole_token_with_its_value_tokens`, `test_rare_codes_become_unk_and_rare_values_other`, `test_numeric_codes_are_downsampled_causally` |
| Code hierarchy without categories | 0226 Sec. 5.2.3 (ICD 3/2/2), 0826 Sec. 2.6 (ATC 3/2/rest); the agnostic tokenizer keeps codes whole | No hierarchy (rare codes `[UNK]`) / a per-dataset rule file | Optional `hierarchy_file` (YAML): rules with an ACES-style `code: {regex: ...}`; the matched prefix stays in the head; the rest of the code is split on the rule's `separator` or into character `widths` (remainder as a last part); head `CODE//<prefix><first part>` plus depth-tagged `SUB//<depth>//<part>` tokens, each kept by the frequency threshold; a rare head is `[UNK]`, a rare part truncates the code to its known ancestor; generation rejoins the parts exactly; first matching rule wins; codes no rule matches stay whole (units are never split). Rules are frozen into `vocabulary.json`. Shipped example: `hierarchies/MIMIC-IV.yaml` (ICD-9/10 diagnoses 3/2/2, both MIMIC-IV-MEDS layouts), not used unless selected | **Confirmed** by Florent (2026-11-24): "specify a yaml file with a predicate for codes to split as hierarchy using '/'"; separator "per rule, after the matched prefix"; widths "yes"; head and depth-tagged sub-tokens rejoined on generation "yes"; "just an example file shipped in the package, could be for mimic" | `load_hierarchy`, `split_code`, `_Vocabulary._code_tokens/decode`; `test_split_code_after_the_matched_prefix`, `test_hierarchy_files_are_validated`, `test_hierarchy_tokens_share_ancestors_truncate_rare_parts_and_decode_exactly` |
| Lab collection marker (0826 Sec. 2.3.1) | MIMIC-IV-MEDS ≥ 0.1.0 (`LAB//SPECIMEN_COLLECTED` at charttime, `LAB//RESULT` at storetime), eICU-MEDS (SPECIMEN_DRAWN/RESULT); NWICU, INSPIRE, AUMCdb, SICdb, HiRID, OMOP: one row, no result time | Synthesize a marker at result − 1 s (paper fallback) / use the ETL's own rows | The ETL's own value-less rows are ordinary code tokens; nothing is synthesized (a synthesized marker on single-row ETLs would duplicate every lab at the same time) | Resolved from the ETL survey; reported to Florent 2026-11-20 | `events` |
| Right-censoring cutoff | 0826 Sec. 2.2.2 (pad to the data cutoff with six-month tokens) | Global latest time / per subject | min(latest training time, last event + `follow_up_days` = 365): MIMIC-IV dates are shifted per patient, and MIMIC-IV records out-of-hospital deaths for one year after discharge | Routine (configurable); per-subject rule asked about by Florent 2026-11-20 | `events` (`censor`), `sequences` |
| Downsampling window | 0826 Sec. 2.4 ("latest value in each rolling 6-hour window", for vitals) | Windows anchored on data / on the clock | Clock-aligned 6-hour windows per numeric code; a value is hidden only once the later value of its window is visible, so prompts never depend on the future | Routine (`downsample_hours`) | `_supersede`, `sequences` |
| Stage 2 learning rate | 0826 Sec. 3.2 (steps and epochs given, schedule not) | — | Constant at the final stage-1 rate (`learning_rate × final_lr_ratio`) | Routine | `_model._extend` |
| Stage 2 length | 0826 Sec. 3.2: "continues pretraining at the new window for 1,000 steps followed by 1.5 epochs over the dataset, processing an additional 435.6B tokens"; Appendix B Table 3: 289B training tokens; batch size not stated | Fixed 1,000 steps of `sequences_per_step` (0.1.3; on NWICU, 20,738 training subjects, about 80-110 passes at 16k context, over 15 h on a 44 GB GPU) / a cap in passes / **both parts in passes** | Stage 2 = ceil((`extension_warmup_epochs` + `extension_epochs`) × optimizer steps per pass). `extension_warmup_epochs` = 0.007: 435.6B − 1.5 × 289B ≈ 2B tokens, so the paper's 1,000 steps were about 0.7% of a pass (about 2M tokens per step; the paper's rounding puts it between 0.005 and 0.010). `extension_epochs` = 1.5 as in the paper. The schedule is the paper's in units of the data, so it is unchanged in proportion on any corpus; `extension_steps` and the 0.1.4 draft's `max_extension_epochs` cap are removed | **Confirmed** by Florent (2026-11-29): "express the warm-up as a fraction of a pass rather than a step count" | `config.py`, `_model._extend`; `test_stage_2_length_is_measured_in_passes_over_the_data` |
| Stage 2 micro-batch | Not in the papers (memory only) | Same micro-batch / same tokens per micro-batch | Stage 2 runs `batch_size × context_length / extended_context_length` sequences per micro-batch (at least one) and the same for its tuning evaluation; gradient accumulation keeps `sequences_per_step`, so optimizer steps are unchanged. A 44 GB GPU ran out of memory entering stage 2 at 8 × 16,384 | Routine (no effect on the optimization) | `_micro_batch`; `test_optimizer_batching_and_context_extension_reach_training` |
| Stage-1 checkpoint | Not in the papers | None / optional reusable checkpoint | `checkpoint_dir`: stage 1's model, optimizer, RNG and history are saved there and reused when the training and tuning tokens, seed, vocabulary and every stage-1 setting match (`batch_size`, device, stage 2 and generation settings excluded). 0.1.7: saved after every epoch (with the LR schedule, torch RNG, best epoch's weights and early-stopping state) so a killed run resumes after its last epoch with the uninterrupted result; stage 2 saved after every pass; default location `<input_data_dir>/.curiosity-checkpoints/` (removed after success) when `checkpoint_dir` is None | Routine; approved by Florent 2026-11-29; per-epoch resume requested 2026-12-14 (48 h SLURM limit on MIMIC-IV) | `_stage1_key`, `_stage2_key`, `pretrain`, `_extend`, `_default_checkpoint_dir`; `test_stage_1_checkpoint_is_reused_only_for_the_same_stage_1`, `tests/test_resume.py` |
| Generation memory and speed | Not in the papers (0826 Sec. 4.1 gives the sample counts only) | All futures in one batch / groups with a shared prompt cache / batches across prediction times | Batches of up to `generation_batch_size` futures across prediction times (default: as many as fit in ~70% of available GPU memory; prompts sorted by length and left-padded with a mask and per-row positions); per attempt one preallocated (static) KV cache sized to context + `max_new_tokens`, filled by 512-token chunked prefill with last-position logits only and explicit positions; only running futures are re-prompted; bf16 weights on CUDA (fused SDPA attention); stopping decided on the GPU with a host check every 32 tokens; draws hashed from (key seed, future, step) so grouping does not change results. 0.1.4 (groups of 20, float32 weights, per-future host checks every token) took 1,760 s per NWICU prediction time. 0.1.3 ran 100 futures of a 12,384-token prompt in one float32 batch with every position's logits (about 48 GB of logits plus 60 GB of cache for Curiosity-S) and ran out of memory on NWICU. Draws depend on the group size (recorded in the trajectories payload) | Routine (memory only) | `_model.generate`; `test_generation_processes_the_prompt_once_and_keeps_only_last_logits` |
| Generation engine (SGLang) | Not in the papers (no code released); meds-eic-ar's wrapper exposes its upstream's `backend=hf/sglang` (`meds-model-meds-eic-ar-zs` `upstream.py`, README "SGLang backend") | This package's loop only / an optional SGLang backend for speed (continuous batching, prefix-shared paged KV cache, CUDA graphs). SGLang samples with its own RNG, so futures are equally distributed but not the same draws as `hf`; it has no time-based stop, so the horizon must be applied after generation (same result, up to `max_new_tokens` wasted tokens per future) or by a custom logit processor | Optional `generation_backend: sglang` (default `hf`, unchanged): the same attempts, left-truncated re-prompts and stop tokens on SGLang's offline engine on token ids (`skip_tokenizer_init`), temperature as configured, no top-k/top-p/min-p; each attempt runs to its budget or a stop token and the future is cut after the token that passes the horizon (stop token first, as in `hf`); with `sglang_deterministic` (default) SGLang's deterministic inference and a per-(key seed, future, attempt) `sampling_seed`, so results do not depend on batching; `sglang_mem_fraction_static`, `sglang_attention_backend` passed through. SGLang is not a dependency (its torch 2.9.1 / transformers 4.57.1 pins would be locked for everyone), as in meds-eic-ar. A checkpoint saved by transformers 5.22 loads under 4.57.1 with identical logits (no EOS id; RoPE θ 10,000 either way) | Routine (speed only; Monte Carlo distribution unchanged). Requested by Florent 2026-12-10 ("yes" to an `hf`/`sglang` switch with the horizon cut after full-budget generation) | `_sglang.py`, `config.py`, `infer_trajectories`; `tests/test_sglang_backend.py` (stand-in engines; `test_real_sglang_matches_hf` needs SGLang and a GPU) |
| Progress logging | Not in the papers; template guide "Progress logging" | — | Phases with planned sizes, about one line a minute per stage (step out of total, train loss, learning rate, throughput), epoch and tuning losses, kept epoch, generation and task-evaluation counts with time left. Aggregates and configuration only: no subject IDs, times, codes, values or predictions (the index-subjects error now gives a count) | Requested by Florent 2026-11-29: "add streamed logging (but without revealing potentially sensitive data)" | `_Progress`, step methods, `__main__._configure_logging`; `test_pretraining_streams_aggregate_progress`, `test_step_logs_report_progress_without_patient_data` |
| Model size | 0226 Table 3 (S 6×768, M 12×768, L 16×2048; 12/12/32 heads; MLP 4×); 0826 Sec. 3.1 (40 layers, ~4.3B, width not reported) | — | `size` presets: small/medium/large = 0226 S/M/L (62M, 119M, 1.09B measured at the 7,105-token vocabulary); xlarge = 40 layers × 2,560 (40 heads), the width that gives ~4.2B at 40 layers; default `small` (MIMIC-IV is orders of magnitude below the papers' budgets). `num_layers`/`reference_heads`/`capacity` override a preset | Resolved from source (S/M/L); xlarge width routine | `config.SIZES`, `test_size_presets_follow_the_papers` |
| Generation budget | 0826 Sec. 4.1 (20-80 simulations per task, 60 for 365-day mortality; 1,500-4,000 tokens; 2-4 retries) | n = 60 (the 365-day mortality setting) / 100 (Monte Carlo error ±0.05 instead of ±0.065 at p = 0.5, 1.7× the inference cost) | n = 100, 4,000 tokens, 5 attempts (four retries, the 365-day mortality setting) for a task-independent `infer_trajectories` | n = 100 **confirmed** by Florent (2026-11-24): "we would like to use 100", "please change the package itself"; token budget and retries routine (configurable) | `config.py` |
| Key with no resolved future | Contract §5 (finite probabilities) | — | Fallback 0.5, keys in `unresolved_keys.arrow` | **Confirmed** 2026-11-09: "Finite fallback + flag file" | `predict_zero_shot_materialized` |
| Futures that cannot answer the task | 0226 Eq. 2; 0826 Sec. 4.1 (incomplete simulations discarded) | — | Probability = positives / resolved futures | **Confirmed** 2026-11-09 | `_aggregate` |
| Time-token edges, embedding tying, KV heads, optimizer defaults | as recorded for 0226 | — | Unchanged (0826: unchanged representations) | Resolved from source / routine | `_tokenizer.py`, `_model.py` |

## Profile choices

### zero_shot_materialized

- Lifecycle justification: the paper's whole method is materialized zero-shot prediction: pretrain a generative
  model on unlabeled timelines, sample futures from a prompt ending at the prediction time, and evaluate each task
  on the futures. That is `preprocess_data → pretrain → infer_trajectories → predict_zero_shot_materialized`.
- Implemented profile methods, algorithm-owned configuration and payload formats: `Curiosity` implements all four
  methods; `CuriosityConfig` extends core `NNConfig`. Payloads: `curiosity-events/v2`, `curiosity-qwen2/v2`,
  `curiosity-trajectories/v2`, `curiosity-predictions/v2`.
- Frozen/fitted parameters and permitted label access: vocabulary, value buckets, text-result and attribute
  values, races, year range and the censoring cutoff are fitted on `train` only. Weights are trained on
  `train`; `tuning` is used only for early stopping. No command reads label values.
- Local and MEDS-DEV evidence for this profile: see Verification.

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| BOS prepended to every sequence (0826 2.2.1) | ported | `sequences` | Packing concatenates BOS-led sequences (no separator) |
| Age at start of timeline: days, weeks, 4-week, 6-month, then 1-year buckets; year-at-start in 5-year buckets (0826 2.1) | ported | `age_token`, `year_token` | Start = first visible event, or the prediction time when none; MIMIC-IV years are shifted per patient (noise, not information) |
| Sex, race tokens (0226 5.2.1) | adapted | `static`, `_races` | Static codes (time null, e.g. sex) form the header; a race column (MIMIC-IV-MEDS 0.1.0) gives a race header token shown once recorded; race recorded as codes (0.4.0 `RACE//`) is an ordinary event |
| Birth event, gestational age, birth weight (0826 2.1) | adapted | whole codes and value buckets | No special tokens (agnostic decision); `MEDS_BIRTH` dates the age token |
| Death at the last instant of its date, EOS (0826 2.2.2) | ported | death block in `events` | `MEDS_DEATH`; later events dropped; preliminary causes of death are ordinary codes |
| Right-censored records padded with six-month tokens (0826 2.2.2) | adapted | `censor`, `sequences` | Per-subject cutoff (decision above); padding never enters a prompt |
| Encounters (0226 5.2.2) | adapted | whole codes | MIMIC codes carry type and unit; no chief complaint |
| Diagnoses ICD 3/2/2 (0226 5.2.3) | adapted | optional `hierarchy_file`; example `hierarchies/MIMIC-IV.yaml` | Off by default (whole codes); a hierarchy file restores the split for the codes its rules match |
| Lab collection marker at collection, result at result time (0826 2.3.1) | adapted | whole codes | ETL rows used as-is (decision above) |
| Numeric labs: 30 shared percentile buckets, ≥500 values per code (0826 2.3.4) | adapted | `LAB_LEVELS`, `quantiles` | Applied to every numeric code; the token keeps the code's unit |
| Non-numeric labs: result tokens, Other, missing (0826 2.3.2) | adapted | `RESULT//*` | Applied to every code with text values; global result values |
| Vitals: one binned token (Table 2), plausibility bounds, 6-hour downsampling (0826 2.4) | adapted | value buckets, `_supersede` | Percentile buckets instead of Table 2 bins; downsampling applied to every numeric code; no unit conversion |
| Procedures, labs, medications ≥ count thresholds (0826 2.3-2.6) | adapted | `min_code_count`, `min_code_share` | One threshold for every code; rarer codes `[UNK]` |
| Medications: ATC 3/2/rest, route/form, dose/strength, frequency tokens, reported flag (0826 2.6) | adapted | `ATTRIBUTES` | ATC split only through a hierarchy rule (`widths: [3, 2]`); attribute tokens from the optional columns on any row; no reported flag |
| ETHOS time tokens; geometric-mean time decoding (0226 5.2.7, 5.5) | ported | `TIME_BUCKETS`, `_token_seconds` | Unchanged in 0826 |
| Qwen2 decoder, random init, tied embeddings (0226 5.3.1) | ported | `build_model` | 0826 does not name its architecture |
| Two-stage context 8,192 → 16,384, unscaled RoPE (0826 3, 3.2) | ported | `_extend`, `generation_context` | Stage-2 learning rate routine |
| IsoFLOP scaling / 4.3B size (0826 3.1) | omitted | — | Scaling study; MIMIC-IV is far below the budget |
| Monte Carlo futures, temperature 1, left-truncated prompts (0226 5.5) | ported | `generate` | Budget per 0826 Sec. 4.1 |
| Incomplete simulations discarded (0826 4.1.1) | adapted | `_aggregate` | Positives / resolved futures |
| Task outcome definitions | adapted | ACES via `aces-relaxations.extract` | MEDS tasks are given as ACES criteria |
| Lab-value regression, length of stay, calibration analyses (0826 4.2) | omitted | — | The contract evaluates binary task probabilities |

## Zero-shot materialization

- What `infer_trajectories` generates (samples per row, generation horizon, stopping rule): for every requested
  `(subject_id, prediction_time)`, `_Vocabulary.sequences` builds the prompt from the prepared events recorded at or
  before the prediction time: BOS, static codes, race once recorded, age and year at the start of the visible
  timeline, the visible events (numeric values not yet superseded by then) with time tokens, then the elapsed-gap time tokens. It samples
  `n_samples` = 100 futures at temperature 1, no top-k/top-p, with a per-key RNG seeded from
  `(seed, subject_id, prediction_time)`. Each future runs up to 5 attempts × 4,000 tokens and stops at EOS
  (`death`; EOS follows only a death), BOS (`end_of_record`), generated time beyond prediction_time + 365 d
  (`horizon`), or the token budget (`token_budget`).
- How `predict_zero_shot_materialized` evaluates the task on history plus futures, and aggregates: each (key,
  sample) becomes a pseudo-subject made of the real MEDS events with time ≤ prediction_time plus that sample's
  generated events; the original ACES task runs on them (`aces_relaxations.extract`). A future is resolved if
  positive, or negative with its label window ending by its `end_time` (or in death). Probability = positives /
  resolved; a key with no resolved future gets 0.5 and is listed in `unresolved_keys.arrow`.
- Ledger per evaluated task (sampling approximation; horizon or unresolvable-future effects): `relaxations.yaml`
  (`exact: false`): Monte Carlo, generation limit, task population, fallback.
- Tasks that cannot be evaluated on generated data, and why: tasks whose post-prediction predicates match no
  generable code or value are rejected before any work (`_check_generable`): codes absent from, or rarer than the
  threshold in, the training split. Predicates on `other_cols` are rejected.

## Inputs and predicates

- MEDS assumptions: split-sharded MEDS (`data/<split>/*.parquet`) with `subject_id`, `time`, `code`, `numeric_value`;
  optional `text_value` (result tokens), `race` (MIMIC-IV-MEDS 0.1.0 admission rows), and `route`, `dose`,
  `frequency` (attribute tokens). `train` is required; `tuning` is optional. `MEDS_BIRTH` dates the age token and
  `MEDS_DEATH` closes the record. No dataset-specific file or mapping is needed.
- Required predicate names: preprocessing needs none; prediction needs the task's criteria and the dataset
  predicates MEDS-DEV binds.
- Predicate interpretation and derived features: predicates are interpreted only by ACES on real history + generated
  events. Generated numeric values are sampled within their bucket.

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| `preprocess_data` | `curiosity-events/v2`: `vocabulary.json`, `events/<split>/<shard>.parquet` (`subject_id, time, order, tokens, superseded`), `subjects/<split>/<shard>.parquet` (`static, race, race_time, birth, censor`), `payload.json` | — | vocabulary digest, fitted split, SHA-256 of every MEDS shard, per-split subject/event counts |
| `pretrain` | `curiosity-qwen2/v2`: `model/`, `payload.json` | data payload format | vocabulary digest; per-epoch losses, optimizer steps, stage-2 summary, parameters, device |
| `infer_trajectories` | `curiosity-trajectories/v2`: `events.parquet` (with `text_value`), `samples.parquet`, `payload.json` | data and model formats; equal vocabulary digests | n, sampling policy, horizon, budget, prompt rule, stop reasons |
| `predict_zero_shot_materialized` | `curiosity-predictions/v2`: `predictions.parquet` (keys, `predicted_boolean_value` = probability ≥ 0.5, `predicted_boolean_probability`), `unresolved_keys.arrow`, `relaxations.yaml` | trajectories format and vocabulary; every key has `n_samples` samples; task generability | core records task provenance |

## Scientific deviations

1. Vocabulary (dataset-agnostic, decision above): every MEDS code is a whole-code token with value, result and
   attribute tokens; no event categories, no ICD/ATC hierarchy split, no Table 2 vital bins, no birth, cause-of-death
   or patient-reported special tokens. Data: Epic Cosmos is replaced by MEDS datasets (MIMIC-IV in the tests).
2. One frequency threshold for every code (rarer codes `[UNK]`) instead of per-type Cosmos counts; downsampling of
   every numeric code; the right-censoring cutoff is per subject.
3. Scale: Curiosity-S size, early stopping on tuning loss; stage 2 as specified but at a routine learning rate.
4. Task-independent generation with one horizon and budget; ACES decides when a task resolves.
5. Probability extends discarding of incomplete simulations to futures outside the task population, with a finite
   fallback.

## Verification

### Temporal leakage

- Shared checks (core 0.4.0a6): `test_end_to_end` reruns the lifecycle on a copy where every evaluated subject's
  events after its latest prediction time are rewritten and requires probabilities identical up to rounding (relative 1e-12); the null-world test
  is skipped for zero-shot profiles.
- Finding on the previous (0226) implementation: race came from the first race recorded anywhere in the record and
  age from the first kept event, even when after the prediction time. These were **errors of the MEDS adaptation,
  not of the paper**: 0226 treats sex, race and age as a static demographic header, which is safe when demographics
  are patient-level attributes (Epic) and prompts start from an existing timeline, but MIMIC-IV-MEDS records race on
  admission rows (timed), and a MEDS prediction time can precede every kept event. The port read both from the
  whole record instead of from history at the prediction time. With fixture survivors whose race is recorded
  only at a later readmission, **6 of 40 held-out prompts changed** under `perturb_future`, yet the shared
  prediction-level check **passed**: a probability estimated from 8 futures takes few values, so changed prompts can
  leave it unchanged. The fixture keeps these late-race subjects.
- Algorithm-specific checks added (`tests/test_curiosity.py`): prompts are identical under `perturb_future` on the
  fixture (`test_prompts_are_invariant_to_rewritten_futures`); random future events after random cutoffs never change
  a prompt across every representation (`test_random_futures_never_change_random_prompts`); prompt contents at cutoffs
  before, inside and after a numeric code's 6-hour window, with race recorded later
  (`test_prompt_uses_only_history_at_the_prediction_time`), and the downsampling itself
  (`test_numeric_codes_are_downsampled_causally`).
- Paper rules that would leak if applied to the full record and then truncated (the papers do not say how prompts
  are cut): 0826 vital downsampling (a value is dropped when a later value of its window exists), right-censoring
  padding (its length depends on when the record ends) and EOS. Here they are evaluated at the cutoff instead
  (`superseded`, padding and EOS only in training sequences), which the tests above cover.
- Review of the remaining paths: the vocabulary, buckets and cutoff are fitted on `train` only; pretraining reads
  `train`/`tuning` only; padding and EOS never enter prompts; generation is causal (Qwen2) and seeded per key;
  prediction joins only real events with time ≤ prediction_time. Data-level caveat outside the algorithm: MIMIC-IV-MEDS
  times `dod` deaths and OMR rows at 00:00 of their date.

### Primary behavior

- Signal and expected behavior: in the synthetic ICU fixture, a medication ordered one hour after ICU admission
  (`MEDICATION//START//SIGNAL_DRUG` vs `CONTROL_DRUG`) decides in-ICU death vs discharge 60-90 h after admission.
  The model is pretrained without labels; its futures must carry death after the signal drug.
- How the signal enters the algorithm's selected codes/features: both drug codes are whole-code tokens and are
  asserted to be vocabulary codes before the behavioral assertion; MEDS_DEATH must appear among generated events.
- Example generator used or adaptation made: `tests/e2e.build_fixture` (MIMIC-IV-MEDS-style codes, ACES labels,
  core split canaries) replaces core `build_signal_dataset`, as a zero-shot task needs a temporal structure.
- Positive-control result (fixture 1000/100/40 subjects, `TEST_CONFIG`, n = 8): mean predicted probability **0.99**
  for signal-drug held-out subjects vs **0.01** for control-drug subjects; the test requires a difference above 0.5.
- Shuffled-label negative-control result (outcome a coin flip): **0.65** vs **0.57**; the test requires |difference|
  below 0.3.

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local (WSL Ubuntu, CPU, 2026-11-24, core 0.4.0a6, dataset-agnostic tokenizer) | `uv run pytest -rs` | 47 passed, 3 skipped (null world: zero-shot; opt-in `meds_dev` and `real_data`) | Conformance (lifecycle, label-blind rerun, future-blind rerun with probabilities identical up to rounding, split canaries, task binding, ledger), primary behavior, algorithm-specific tests incl. whole-code tokens with value/result/attribute tokens, `[UNK]` threshold, causal downsampling, prompt-level temporal invariance and size presets |
| Release | `python scripts/check_release.py`; `bash scripts/check_distribution.sh` | both pass | metadata, license, no direct-URL dependencies, installed wheel (plain and orchestration) |
| MEDS-DEV | `uv run pytest -m meds_dev -rs` | not rerun for 0826 | 0226 gate passed on 2026-11-09 |
| MEDS-DEV integration (draft `curiosity/small`, MIMIC-IV demo, hypotension task; 0.1.1 wheel with the earlier `other` category) | MEDS-DEV `pytest -m integration --test_model=curiosity/small` | 7 passed, 1 error | Dataset build, task, preprocessing, pretraining, trajectories and predictions ran; evaluation failed because predictions lacked `predicted_boolean_value` (also true of 0.1.0): fixed, written as probability ≥ 0.5 |
| MEDS-DEV integration (draft `curiosity/small`, dataset-agnostic 0.1.1 wheel, demo config) | MEDS-DEV `pytest -m integration --test_model=curiosity/small --test_task=abnormal_lab/vital/hypotension/first_24h --test_dataset=<MIMIC-IV|eICU>` | MIMIC-IV: 9 passed (8 min); eICU: 9 passed (24 min) | Dataset build, task, all four steps and meds-evaluation, on CPU; eICU runs with no dataset-specific configuration, and the hypotension task (mean arterial pressure) is generated and evaluated |
| SGLang backend (CPU container, 2026-12-10, no GPU, SGLang not installed) | `uv run pytest tests/test_sglang_backend.py -rs` | 9 passed, 1 skipped (`test_real_sglang_matches_hf`: needs SGLang and a CUDA GPU) | Against stand-ins for SGLang's offline engine (its 0.5.9 interface: `output_ids`, `finish_reason` `stop`/`length`, stop token trimmed or not): attempts, window, horizon cut, stop-token precedence, budget, engine errors, seeds, batching independence, stop-reason and length distributions equal to `hf` (4.5 SE; a 1.5× horizon or a re-prompt without the future fails it), and the whole profile with `generation_backend=sglang`. **The real SGLang engine has not been run**: `test_real_sglang_matches_hf` must be run on a GPU host before relying on it |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | not run: awaiting human approval | — |
| Full target dataset | not run | — | Blocked: no evaluation task bundle supplied |

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | Requested from Florent; not yet approved | 2026-11-20 |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | Not reached | — |

## Resource measurements

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| Fixture lifecycle (TEST_CONFIG, CPU) | recorded per step in each artifact manifest | per manifest | per manifest | null (CPU) |

## Environment and provenance

- Algorithm commit and dirty state: recorded per artifact manifest.
- Dataset/task identifiers: synthetic fixture only; MIMIC-IV demo pending approval.
- Dataset, task, and predicate revisions: MEDS-DEV pinned by core for MEDS-DEV and demo tests.
- Task-bundle kind (clinical ACES tasks / sampled code-by-horizon tasks) and the commit of the tool that built it:
  none supplied.
- Shared task-bundle identifier/path: none supplied.
- Digest of the bundle's task definitions: none supplied.
- Cluster checkout commit and job IDs: none.
- Structured-result branch/PR: none.
- Dependency/platform/hardware summary: Python 3.12 (WSL Ubuntu), torch, transformers 5.22, polars 1.44,
  aces-relaxations 0.1.0, es-aces 0.7.4. Native Windows cannot run ACES extraction: aces-relaxations reopens an open
  `NamedTemporaryFile` (WinError 32).

## Known limitations

- Not a reproduction of the paper's results: different data, vocabulary and scale.
- The shared future-blind rerun compares probabilities only; with few samples it can miss prompt-level leaks, hence
  the prompt-level tests above.
- Only the label window, not criteria windows, is checked against the generation end when resolving a negative.
- Generation runs one key at a time (its n samples batched); prediction duplicates each key's history n times.
- Without a hierarchy file, rare diagnoses and drugs below the threshold are `[UNK]` and cannot be generated; with one,
  a rare code is generated as its known ancestor (e.g. E11 for a rare E11.78).
- `generation_backend=sglang` has been tested only against stand-in engines here; the real-engine test is skipped without SGLang and a GPU. Futures are generated to each attempt's token budget before the horizon cut. Core requires the run's configuration at every step, so the backend cannot be switched for a model pretrained with another configuration.
- Fixture tests run on CPU with one torch thread for bitwise-reproducible reruns; GPU runs are not bitwise reproducible.
