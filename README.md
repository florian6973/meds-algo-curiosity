# Curiosity

## Python API and named command

The implementation is `src/curiosity_meds/curiosity_meds.py`, with configuration in `config.py`.
Both concrete classes are public package exports:

```python
from curiosity_meds import Curiosity, CuriosityConfig

algorithm = Curiosity(CuriosityConfig())
```

Run typed requests through `meds_algorithm.StepRunner.run(...)` so validation, measurements and
publication apply. Calling an implementation method directly bypasses that execution contract.
After installation, the algorithm's own `curiosity-meds` command runs the CLI:

```bash
curiosity-meds commands --profile zero_shot_materialized
```

Curiosity-0826 generative medical event model: Qwen2 decoder pretrained on tokenized MEDS timelines, zero-shot task prediction by Monte Carlo generation of future timelines.

This repository declares the **`zero_shot_materialized`** profiles under version 4 of the minimal MEDS algorithm
contract. The contract standardizes MEDS input, command meanings and arguments, artifact envelopes,
final predictions, measurements, MEDS-DEV packaging, and operational interfaces. The algorithm owns every
computational choice and every intermediate payload.

## Algorithm profile commands

- `zero_shot_materialized`: `preprocess_data → pretrain → infer_trajectories → predict_zero_shot_materialized`

```bash
curiosity-meds profiles
curiosity-meds commands --profile zero_shot_materialized
curiosity-meds <step> --profile <profile> key=value ...
```

Each profile has `algorithms/<profile>/model.yaml`. Multiple profiles share one Python package and one
registry; select one explicitly for each run. `STUB_PROFILES` tracks implementation status separately.
Read [Software contract](SPEC.md) for exact class responsibilities and step inputs.

Intermediate artifacts may be tensors, files, databases, external-system references, or any other
implementation-owned representation. Generic tests inspect only their `manifest.yaml` envelopes. They
must not assume batches, Lightning, PyTorch, Parquet intermediate data, or iteration order.

## Profile runner (prototype)

Install `uv sync --extra orchestration --extra test`, then fill the input paths and new output directory
in `configs/runs/run.yaml`. Algorithm settings belong under `algorithm`; core validates them using
this repository's concrete Config class.

```bash
uv run curiosity-meds run --dry-run
uv run curiosity-meds run execution=local
# Use a NEW output_dir and configure your cluster's resources before submission:
uv run curiosity-meds run execution=slurm output_dir=/runs/new-cluster-run
```

A dry run prints all resolved arguments, paths, configuration and resources without writing files or
submitting jobs. Local execution uses fresh subprocesses; Submitit submits separate dependent SLURM
jobs. See the [shared runner guide](https://meds-algorithm.readthedocs.io/en/latest/running/#profile-runner-prototype)
for stage subsets, artifact reuse, resource configuration and prototype limitations. The existing
per-step CLI and shell launcher remain available for comparison. This prototype does not implement
Hydra multirun, multi-node training or checkpoint/resume.

## Publishing this algorithm

Follow [the release guide](RELEASING.md) for package metadata, one-time PyPI Trusted Publisher setup,
installed-wheel checks, and version-tag publication. All profiles ship in the `meds-algorithm-curiosity`
distribution. Tests run in CI; publishing is an explicit workflow dispatch after implementation.

## Inputs and predicates

- `external_meds_dir` is the standard MEDS dataset boundary.
- `external_index_dir` supplies only `(subject_id, prediction_time)` to inference and scoring.
- `external_labels_dir` supplies permitted training targets or explicit in-context examples.
- `external_evaluation_labels_dir`, when supplied, is used only to attach truth after scores are fixed.
- `external_predicates_file` supplies dataset-specific predicates when useful. For MIMIC-IV, reuse the
  predicates from MEDS-DEV. This repository decides whether and how to interpret them.

A command that consumes predicates records their absolute path and SHA-256 digest in its manifest.
Predicates do not imply a standard feature representation.

## Implementing the algorithm

Read [AGENTS.md](AGENTS.md), [SPEC.md](SPEC.md), and
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) completely before changing implementation
files. The implementation source recorded when this repository was generated is:

```text
https://arxiv.org/abs/2611.15710v1, building on https://arxiv.org/abs/2508.12104v3 (papers only; no code released)
```

The algorithm-owned surface is `src/curiosity_meds/curiosity_meds.py` (the typed algorithm), `src/curiosity_meds/config.py`
(its immutable configuration), `algorithms/<profile>/model.yaml`, and
`tests/e2e.py`. Implement the selected profile methods, define exact intermediate compatibility checks in
`validate_inputs`,
finalize MEDS-DEV command strings, and complete the report. Remove a profile from `STUB_PROFILES` only after it runs end to end. Complete every declared profile.

For each generated test and its purpose, read [the test guide](docs/TESTING.md).

## Configuration and execution ownership

Declare typed fields/defaults in `CuriosityConfig`, with `validate()` for constraints. Pass
`config_file=/path/config.yaml` to a step for a JSON/YAML values mapping; unknown fields fail. Core saves
the complete resolved config and original typed request as `config.json` and `request.json` in each
published artifact. These JSON envelopes can be reloaded with the corresponding explicit classes.

Algorithm methods receive typed requests, write payloads into `request.output.directory` (staging), and
return `PayloadMetadata`. `create_repository().run(...)` constructs a fresh algorithm and delegates to
core's runner. It owns measurements, prediction validation, optional post-score truth attachment,
metadata and publication. Never publish from inside algorithm methods or write the reserved metadata files.
Reopen fitted artifacts on each step. Test config/request round trips and execution in a fresh process.

## Scaling studies

`CuriosityConfig` implements meds-algorithm's optional scaling interface, so
[scale-ladder](https://github.com/mmcdermott/scale-ladder) can plan Curiosity runs and draw isoFLOP curves. The
workflow (environment, prepared data, study file, rounds of planning and training) is model-agnostic: follow
[Scaling studies](https://meds-algorithm.readthedocs.io/en/latest/scaling/) with `curiosity-meds`,
`--profile zero_shot_materialized` and `curiosity_meds.config:CuriosityConfig`. Curiosity supplies:

- `configs/scaling/base.yaml`: the base configuration (32 sequences of 8,192 tokens per optimizer step, so a
  1e15-FLOP run of the smallest model gets about 240 steps);
- scale-ladder's `studies/curiosity.yaml`: a study with run budgets 1e15, 1e16 and 1e17.

What Curiosity counts and does:

- `n_params()`: non-embedding parameters (every parameter but the tied token embedding). FLOPs per token include the
  tied output projection, most of the compute at small widths, so they need the vocabulary size:
  `with_data(<preprocess_data artifact>)` reads it from `vocabulary.json`, and pretraining fills it in.
- `config_for_params(n, aspect=64, min_layers=2, max_layers=48)`: heads of `head_dim`, `layers = round(width / aspect)`.
- A budget run (`train_flops_budget`) trains stage 1 only, under a cosine schedule over exactly the steps the budget
  buys, without early stopping, and writes `<pretrained>/scaling/run.json`. Only `cosine` exists, so each run is one
  isoFLOP point; an anytime schedule (`inv_sqrt` with weight averaging) would let one run serve every budget it
  passes. Budget runs do not checkpoint: keep each within one job's time limit.

### Scaling studies on the cluster (smstool)

[smstool](https://github.com/florian6973/smstool) runs the ladder on the cluster from this repository
(`smstool.toml`, `scripts/cluster/`); planning stays local and reads only the runs' fetched exports. Install
smstool and scale-ladder locally (`uv pip install -e /path/to/scale-ladder`), check `smstool doctor`, then:

```bash
# 1. Prepare the data once (shared artifact). meds_dir defaults to NWICU on the cluster.
smstool submit curiosity_data --name curiosity-data -m "ladder data" -p meds_dir=/path/to/MEDS
smstool status; smstool fetch <run>        # brings data/vocabulary.json, which the planner's FLOP counts need

# 2. Each round: plan, submit the suggested runs, wait, fetch, plan again.
python scripts/ladder.py plan              # results/ladder/report.html and suggestions.csv
python scripts/ladder.py submit            # prints one `smstool submit ladder_run ...` per suggested run
python scripts/ladder.py submit --yes      # submits them (each waits for curiosity_data if still running)
smstool status; smstool fetch <run> ...    # each run's export/scaling/run.json
```

- `ladder_run` takes `-p hidden= layers= lr= budget=` (and `schedule=`, `seed=`, `base=`): it writes the run's
  configuration from `configs/scaling/base.yaml` exactly as scale-ladder's `write_config` would
  (`scripts/cluster/ladder_config.py`, exported as `config.yaml`) and pretrains on the `curiosity_data` artifact.
- `configs/scaling/study.yaml` is the study; `plan` fills in the newest fetched `curiosity_data` export as
  `prepared_data` and the fetched `sl-*` runs as `runs`, and writes the resolved study to `results/ladder/`.
- `submit` sets each job's time limit from its budget at `--flops-per-second` (default 1e13, twice the estimate plus
  30 minutes). Budget runs do not checkpoint, so a run that times out must be resubmitted with more time
  (`smstool resubmit <run> -s time=...`).

## SGLang backend

`infer_trajectories` generates with this package's own PyTorch loop (`generation_backend: hf`, the default). It can
instead run the same procedure (up to `max_attempts` attempts of `max_new_tokens`, left-truncated re-prompts, death and
end-of-record stop tokens, horizon) on [SGLang](https://github.com/sgl-project/sglang)'s offline engine
(`generation_backend: sglang`, CUDA only): continuous batching, a paged attention cache shared by the futures of a
prompt (its prefix cache), and CUDA graphs. SGLang is not a dependency of this package, as for
[meds-eic-ar](https://github.com/florian6973/meds-model-meds-eic-ar-zs): its pins (`torch==2.9.1`,
`transformers==4.57.1`) are inside this package's ranges but would be forced on every environment by the lock.
Install it into the generation environment and keep `uv` from re-syncing it away:

```bash
uv pip install "sglang==0.5.9"
uv run --no-sync curiosity-meds infer_trajectories --profile zero_shot_materialized config_file=sglang.yaml ...
```

On CUDA 13 hosts (e.g. DGX Spark/GB10) SGLang may also need the matching kernel wheel, as for meds-eic-ar:
`uv pip install --index-url https://docs.sglang.ai/whl/cu130/ "sgl-kernel==0.3.21+cu130"`.

Core checks that every step of a run uses the configuration the model was fitted with, so set the backend in the
configuration of the whole run (`algorithm:` in `configs/runs/run.yaml`, or the `config_file` of every step):

```yaml
generation_backend: sglang
sglang_deterministic: true         # default: seeded futures, independent of batching (slower kernels)
sglang_mem_fraction_static: 0.3    # optional: GPU memory share for weights + KV cache
sglang_attention_backend: triton   # optional: attention kernel
```

What differs from `hf`:

- Draws. Futures come from SGLang's sampler, so they follow the same distribution but are not the same futures
  as with `hf` for a given seed. With `sglang_deterministic` (SGLang's deterministic inference), each attempt of each
  future has its own `sampling_seed` (a hash of the key seed, future index and attempt) and results do not depend on
  batching or `generation_batch_size`; without it, they depend on scheduling.
- Horizon. SGLang has no time-based stop, so each attempt runs to its token budget (or a stop token) and the future
  is cut after the token whose time passes the horizon. Results are the same as stopping there; the tokens after
  the cut are wasted work, at most `max_new_tokens` per future.
- `generation_batch_size` is the number of futures per engine call (default 8,192); SGLang batches inside a call.
- Memory: SGLang reserves `sglang_mem_fraction_static` of the GPU up front. On machines whose CPU and GPU share memory
  (DGX Spark: 128 GB), set it to 0.2-0.4 or the host runs out of memory.
- Attention kernel: deterministic inference uses `fa3` (Hopper and older) or `flashinfer` (Blackwell) unless set;
  with `flashinfer` SGLang turns its prefix cache off, so on Blackwell set `sglang_attention_backend: triton` to
  keep the prompt computed once per prediction time.

On SLURM, install SGLang in the jobs' environment and set `ALGORITHM_CONFIG_FILE` to that configuration (it is
passed to every stage). The trajectories payload (`payload.json`) records the backend, SGLang's version and these settings.

## Verification

```bash
uv run pytest -rs
uv run pytest -m meds_dev -rs
uv run pytest -m real_data -rs
```

- The default suite runs the local end-to-end adapter and contract tests.
- `meds_dev` registers `algorithms/<profile>/model.yaml`, installs this repository from `requirements.txt` in an isolated
  environment, and executes MEDS-DEV's real command slots.
- `real_data` runs the full selected algorithm profile on the MEDS-DEV MIMIC-IV demo, the pinned
  `mortality/in_icu/first_24h` task, and MEDS-DEV's
  MIMIC predicates. Set `MEDS_DEMO_DIR` to reuse an existing demo and `MEDS_DEV_DIR` to reuse a checkout.

Automatic provisioning pins MEDS-DEV PR #330's tested commit, which has the `{predicates_path}`
passthrough (PR #325) and the
`{task_criteria_path}` passthrough this zero-shot algorithm needs. Set `MEDS_DEV_REF` to use another
revision containing those capabilities. A checkout supplied through `MEDS_DEV_DIR` is checked and fails
clearly if it cannot populate them.

Both integration tiers explicitly `algorithm_stub`-skip until implementation is complete. A completed port
must have zero `algorithm_stub` skips and must account for every other skip using `-rs` output.

These commands are gates, not an unordered checklist. Follow the canonical staged workflow in
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md): local, MEDS-DEV, pre-demo report and human
review, MIMIC-IV demo, demo report and human review, authorized full-data run, then final report and GitHub
synchronization. Full-data cluster jobs run only from a clean, pushed commit and use the reviewed shared
task bundle for the selected dataset (for example, MIMIC-IV or NWICU in MEDS format), built upstream from
clinical ACES tasks or randomly sampled code-by-horizon tasks. The provided `real_data` test remains the MIMIC-IV demo regardless of that choice.

Final predictions must conform to MEDS evaluation, contain unique `(subject_id, prediction_time)` keys,
and exactly cover the requested evaluation index. Tests compare the actual key sets; self-reported manifest
counts are not accepted as evidence. Row order is never an association mechanism.

## Measurements

Every command manifest records monotonic wall time and sampled live process-tree memory. On Linux, peak
PSS from `/proc/*/smaps_rollup` is the primary comparison metric; aggregate RSS is retained as a
diagnostic. The measurement method and sampling interval are explicit. GPU measurements and SLURM
`MaxRSS`, when available, are separate metrics. Missing measurements are `null`; observed zero is `0`.
Time and memory are evidence, not portable test thresholds.

## Cluster execution and GitHub communication

```bash
$EDITOR slurm/config.sh
PROFILE=zero_shot_materialized ./slurm/submit.sh --dry-run
PROFILE=zero_shot_materialized ./slurm/submit.sh
scripts/github-sync.sh <run-id>
```

SLURM follows the selected algorithm profile and chains stages by successful dependencies. Structured evidence belongs
under `runs/<run-id>/`; raw logs, datasets, checkpoints, and credentials do not. GitHub synchronization
pushes a `runs/curiosity_meds/<run-id>` branch and optionally opens a draft PR. A failed push leaves the
result committed and recoverable locally.
