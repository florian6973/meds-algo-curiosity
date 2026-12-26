"""Curiosity-0826 (arXiv 2611.15710, building on 2508.12104): a Qwen2 decoder pretrained on tokenized MEDS timelines
whose Monte Carlo futures are scored with the original ACES task (zero_shot_materialized)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from meds_algorithm import AlgorithmRepository, PayloadMetadata, RelaxationLedger, ZeroShotMaterializedAlgorithm
from meds_algorithm.algorithms import request_type
from meds_algorithm.requests import (
    InferTrajectoriesRequest,
    PredictZeroShotMaterializedRequest,
    PreprocessDataRequest,
    PretrainRequest,
)
from meds_algorithm.tasks.spec import TaskSpec

from . import _model
from ._tokenizer import BOS, EOS, PAD, _token_seconds, _Vocabulary, load_hierarchy
from .config import CuriosityConfig

log = logging.getLogger(__name__)

DATA_FORMAT, MODEL_FORMAT, TRAJECTORY_FORMAT = "curiosity-events/v2", "curiosity-qwen2/v2", "curiosity-trajectories/v2"
PREDICTION_KEYS = ["subject_id", "prediction_time"]
_KEYS_PER_CHUNK = 256
_EPOCH = datetime(1970, 1, 1)


def _digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _payload(directory: Path) -> dict:
    return json.loads((Path(directory) / "payload.json").read_text())


def _shards(meds_dir: Path, split: str) -> list[Path]:
    return sorted((Path(meds_dir) / "data" / split).rglob("*.parquet"))


def _check_format(artifact, expected: str) -> None:
    found = artifact.read_manifest()["artifact"]["payload_format"]
    if found != expected:
        raise ValueError(f"{artifact.directory} has payload {found}, expected {expected}")


def _load_task(task):
    from aces.config import TaskExtractorConfig

    return TaskExtractorConfig.load(task.criteria_file, task.predicates_file)


def _future_predicates(task) -> set[str]:
    """Plain predicates the generated future must be able to express: every predicate referenced after the
    prediction time (normal form) for a future-only task, otherwise those of the label window."""
    from aces_relaxations import is_future_only, normalize

    if is_future_only(task):
        normalized = normalize(task)
        windows, plain, derived = normalized.windows.values(), normalized.plain_predicates, normalized.derived_predicates
    else:
        windows, plain, derived = [task.windows[task.label_window]], task.plain_predicates, task.derived_predicates
    stack = [name for window in windows for name in window.referenced_predicates | ({window.label} if window.label else set())]
    found = set()
    while stack:
        name = stack.pop()
        if name in derived:
            stack.extend(derived[name].input_predicates)
        elif name in plain and not plain[name].static:
            found.add(name)
    return found


def _check_generable(task, vocabulary: _Vocabulary) -> None:
    """Reject a task whose future-side predicates no generated event can satisfy (codes absent or rare in training)."""
    rows = []
    for code in sorted(vocabulary.codes()):
        edges = vocabulary.quantiles.get(code)
        values = [None] if edges is None else [*edges, *((a + b) / 2 for a, b in zip(edges, edges[1:]))]
        rows.extend((code, value) for value in values)
    generable = pl.DataFrame(rows, schema={"code": pl.String, "numeric_value": pl.Float64}, orient="row")
    plain = task.plain_predicates
    missing = []
    for name in sorted(_future_predicates(task)):
        if plain[name].other_cols:
            raise ValueError(f"Predicate {name!r} uses other_cols, which generated events do not carry")
        if not generable.select(plain[name].MEDS_eval_expr().any()).item():
            missing.append(name)
    if missing:
        raise ValueError(
            f"The task needs predicates {missing} after the prediction time, but the fitted vocabulary cannot "
            "generate any matching event (its codes are absent or rare in the training split)"
        )


def check_task_generable(data_dir: Path, task: TaskSpec) -> None:
    """The task check of ``predict_zero_shot_materialized``, on the prepared data's fitted vocabulary: raise the
    ``_check_generable`` error when a predicate the task needs after the prediction time matches no generable event.

    ``predict_zero_shot_materialized`` runs it in ``validate_inputs``; ``infer_trajectories`` runs the same check
    before any generation when given the task files (``_early_task_check``), so both steps give the same verdict."""
    _check_generable(_load_task(task), _Vocabulary.load(Path(data_dir) / "vocabulary.json"))


# Optional infer_trajectories arguments, not part of its request (trajectories are task-independent): when given,
# the task is checked before the model is loaded, so a task the vocabulary cannot express fails in seconds instead
# of after generation.
EARLY_TASK_ARGUMENTS = ("external_task_criteria_file", "external_predicates_file")


def task_horizon_days(task) -> float | None:
    """How far after the prediction time the task looks, in days: the furthest fixed offset reached by any branch of
    the task's normal form whose windows are all fixed offsets (aces_relaxations). None when the task is not
    future-only, when no branch is all fixed offsets, or when the normal form cannot be built."""
    from aces_relaxations import is_future_only, normalize

    try:
        if not is_future_only(task):
            return None
        furthest = None
        for branch in normalize(task).branches:
            if not all(edge.is_temporal for edge in branch.edges):
                continue
            position = reached = 0.0
            for edge in branch.edges:
                position += edge.days
                reached = max(reached, position)
            furthest = reached if furthest is None else max(furthest, reached)
        return furthest
    except Exception as error:  # noqa: BLE001 - an unsupported construct: keep the configured horizon
        log.warning("task horizon: not derived (%s: %s); keeping horizon_days", type(error).__name__, error)
        return None


def task_generation_settings(config: CuriosityConfig, task) -> dict:
    """The generation settings ``horizon_from_task`` changes for this task (see the field notes): ``horizon_days``
    and ``max_attempts``, or nothing. They are applied to generation only (``Curiosity.generation_settings``): the
    algorithm's configuration stays the one recorded with the pretrained model, which ``validate_inputs`` checks."""
    days = task_horizon_days(task) if config.horizon_from_task else None
    if days is None or days <= config.horizon_days:
        return {}
    attempts = math.ceil(config.max_attempts * days / config.horizon_days)
    log.info("task horizon: %.0f days (configured %.0f): generating to it with up to %d attempts (configured %d)",
             days, config.horizon_days, attempts, config.max_attempts)
    return {"horizon_days": days, "max_attempts": attempts}


def _early_task_check(step: str, arguments: dict) -> dict:
    """Without the optional task files: run ``check_task_generable`` first when ``infer_trajectories`` gets them."""
    if step != "infer_trajectories" or not any(key in arguments for key in EARLY_TASK_ARGUMENTS):
        return arguments
    arguments = dict(arguments)
    criteria, predicates = (arguments.pop(key, None) for key in EARLY_TASK_ARGUMENTS)
    if not criteria:
        raise ValueError("external_predicates_file needs external_task_criteria_file")
    if not arguments.get("input_data_dir"):
        raise ValueError("requires input_data_dir=<path>")
    check_task_generable(Path(arguments["input_data_dir"]), TaskSpec(criteria_file=criteria, predicates_file=predicates or None))
    log.info("task check: the fitted vocabulary can generate every predicate the task needs after the prediction time")
    return arguments


class CuriosityRepository(AlgorithmRepository):
    """``AlgorithmRepository`` whose ``infer_trajectories`` also accepts the task files: an early task check, and the
    generation horizon taken from the task (``horizon_from_task``)."""

    def run(self, step: str, arguments: dict, *, profile=None):
        task = None
        if step == "infer_trajectories" and arguments.get("external_task_criteria_file"):
            task = TaskSpec(criteria_file=arguments["external_task_criteria_file"],
                            predicates_file=arguments.get("external_predicates_file") or None)
        arguments = _early_task_check(step, arguments)
        if task is None:
            return super().run(step, arguments, profile=profile)
        # AlgorithmRepository.run, with the config's horizon set from the task
        profile = self.select_profile(profile)
        arguments = dict(arguments)
        implementation = self.implementations[profile]
        config_file = arguments.pop("config_file", None)
        config = implementation.config_type.from_file(config_file) if config_file else implementation.config_type()
        evaluation = arguments.pop("external_evaluation_labels_dir", None)
        algorithm = implementation(config)
        algorithm.generation_settings = task_generation_settings(config, _load_task(task))
        return self.runner.run(
            algorithm, step,
            request_type(profile, step).from_arguments(arguments), profile=profile, evaluation_labels_dir=evaluation,
        )


def _aggregate(outcomes: pl.DataFrame, fallback: float) -> pl.DataFrame:
    """Per key: positives / resolved futures (paper Eq. 2, extended to futures outside the task population).

    A future is resolved when ACES realizes the task on it (``boolean_value`` not null) and it is positive, or
    negative with its label window ending no later than the generation (or the future ended in death).
    """
    resolved = pl.col("boolean_value") | (
        (pl.col("boolean_value") == False)  # noqa: E712 - null (unrealized) stays unresolved
        & ((pl.col("stop_reason") == "death") | (pl.col("label_window_end") <= pl.col("end_time")))
    )
    return (
        outcomes.with_columns(resolved.fill_null(False).alias("resolved"))
        .group_by(PREDICTION_KEYS)
        .agg(pl.len().alias("samples"), pl.col("resolved").sum().alias("resolved"),
             (pl.col("resolved") & pl.col("boolean_value").fill_null(False)).sum().alias("positive"))
        .with_columns(
            pl.when(pl.col("resolved") > 0).then(pl.col("positive") / pl.col("resolved"))
            .otherwise(pl.lit(fallback)).alias("predicted_boolean_probability")
        )
        .sort(PREDICTION_KEYS)
    )


SEQUENCES_DIR = "sequences"


def _build_sequences(vocabulary: _Vocabulary, data: Path, split: str) -> _model.Sequences:
    """Every training sequence of a prepared split, built from its events, in shard then subject order, as one flat
    int32 token array."""
    tokens, lengths = [], []
    for shard in sorted((data / "events" / split).rglob("*.parquet")):
        subjects = pl.read_parquet(data / "subjects" / split / shard.relative_to(data / "events" / split))
        column = vocabulary.sequences(pl.read_parquet(shard), subjects)["tokens"]
        flat = column.explode(empty_as_null=False)  # a null sequence or token stays a null
        if flat.null_count():
            raise ValueError(f"A sequence of {shard} has a missing token")
        lengths.append(column.list.len().to_numpy().astype(np.int64))
        tokens.append(flat.to_numpy().astype(np.int32, copy=False))
    return _model.Sequences.from_parts(tokens, lengths)


def _save_sequences(sequences: _model.Sequences, directory: Path) -> None:
    """Write a split's training sequences as ``tokens.npy`` (int32) and ``offsets.npy`` (int64)."""
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "tokens.npy", np.ascontiguousarray(sequences.tokens, dtype=np.int32))
    np.save(directory / "offsets.npy", np.ascontiguousarray(sequences.offsets, dtype=np.int64))


def _training_sequences(vocabulary: _Vocabulary, data: Path, split: str) -> _model.Sequences:
    """Every training sequence of a prepared split: the ones ``preprocess_data`` stored under ``sequences/<split>/``
    (0.1.10 on), or, for an artifact without them, built from its events (the same sequences, slower: on MIMIC-IV
    building the train split takes about 40 minutes)."""
    stored = Path(data) / SEQUENCES_DIR / split
    if (stored / "tokens.npy").exists() and (stored / "offsets.npy").exists():
        tokens, offsets = np.load(stored / "tokens.npy"), np.load(stored / "offsets.npy")
        if offsets.ndim != 1 or len(offsets) < 1 or offsets[0] != 0 or offsets[-1] != len(tokens):
            raise ValueError(f"{stored} holds inconsistent sequences")
        return _model.Sequences(tokens, offsets)
    return _build_sequences(vocabulary, Path(data), split)


def training_windows(data: Path, length: int) -> int:
    """How many ``length``-token windows the prepared train split packs into: what one pass of pretraining covers."""
    vocabulary = _Vocabulary.load(Path(data) / "vocabulary.json")
    return _model._windows(_training_sequences(vocabulary, Path(data), "train"), length)


CHECKPOINT_DIR_NAME = ".curiosity-checkpoints"


def _default_checkpoint_dir(data: Path) -> Path | None:
    """Where ``pretrain`` keeps its checkpoints when ``checkpoint_dir`` is None: ``<input_data_dir>/.curiosity-checkpoints``.

    Not under ``output_pretrained_algorithm_dir``: the runner writes the step into a fresh staging directory next to
    it (``.<name>.staging-<random>``), deletes that directory when the step fails, and on ``do_overwrite`` replaces
    the output directory wholesale, so nothing there survives a killed or rerun step. The prepared-data directory
    is the step's input: a rerun reads the same one, and the runner never deletes or replaces it. Its payload files
    (``vocabulary.json``, ``payload.json``, ``events/``, ``subjects/``) are untouched, and its manifest records only
    their provenance, so a hidden subdirectory changes neither. None (no checkpoints, with a warning) when the
    directory is not writable, e.g. a read-only mount."""
    directory = Path(data) / CHECKPOINT_DIR_NAME
    try:
        directory.mkdir(exist_ok=True)
    except OSError as error:
        log.warning("pretrain: no checkpoints (cannot create %s: %s); set checkpoint_dir to resume a killed run",
                    directory, error)
        return None
    if not os.access(directory, os.W_OK):
        log.warning("pretrain: no checkpoints (%s is not writable); set checkpoint_dir to resume a killed run", directory)
        return None
    return directory


class Curiosity(ZeroShotMaterializedAlgorithm):
    # Generation-only settings that override the configuration in infer_trajectories (the task's horizon, set by
    # CuriosityRepository.run); recorded in the trajectories' payload.
    generation_settings: dict = {}  # noqa: RUF012 - replaced per instance, never mutated

    name = "curiosity_meds"
    config_type = CuriosityConfig

    def validate_inputs(self, request) -> None:
        super().validate_inputs(request)
        if isinstance(request, PretrainRequest | InferTrajectoriesRequest | PredictZeroShotMaterializedRequest):
            _check_format(request.data, DATA_FORMAT)
        if isinstance(request, InferTrajectoriesRequest):
            _check_format(request.pretrained, MODEL_FORMAT)
            if _payload(request.pretrained.directory)["vocabulary"] != _payload(request.data.directory)["vocabulary"]:
                raise ValueError("The pretrained model was fitted on another vocabulary")
        if isinstance(request, PredictZeroShotMaterializedRequest):
            _check_format(request.trajectories, TRAJECTORY_FORMAT)
            trajectories = _payload(request.trajectories.directory)
            if trajectories["vocabulary"] != _payload(request.data.directory)["vocabulary"]:
                raise ValueError("The trajectories were generated with another vocabulary")
            samples = pl.read_parquet(request.trajectories.directory / "samples.parquet", columns=PREDICTION_KEYS)
            requested = request.index.read().select(PREDICTION_KEYS)
            counts = samples.group_by(PREDICTION_KEYS).len()
            covered = requested.join(counts, on=PREDICTION_KEYS, how="left")
            if covered["len"].null_count() or (covered["len"] != trajectories["n_samples"]).any():
                raise ValueError("The trajectories do not cover every requested key with all samples")
            check_task_generable(request.data.directory, request.task)

    # ---- preprocess_data -----------------------------------------------------------------------------------
    def preprocess_data(self, request: PreprocessDataRequest) -> PayloadMetadata:
        """Fit the vocabulary and value buckets on the train split only, then write every split's events with them.

        The train and tuning splits' training sequences (every event of each subject) are also stored, under
        ``sequences/<split>/``, so each pretraining run reads them instead of rebuilding them. Prompts are not stored:
        inference builds them from the events (``_Vocabulary.sequences``), so a prompt is assembled from what is
        recorded at or before its prediction time only."""
        config, output = self.config, request.output.directory
        splits = sorted(path.name for path in (Path(request.meds_dir) / "data").iterdir() if path.is_dir())
        if "train" not in splits or not _shards(request.meds_dir, "train"):
            raise FileNotFoundError(f"{request.meds_dir} has no train split")
        train = pl.scan_parquet(_shards(request.meds_dir, "train"))
        has_race = config.race_column is not None and config.race_column in train.collect_schema()
        hierarchy = load_hierarchy(config.hierarchy_file) if config.hierarchy_file is not None else ()
        vocabulary = _Vocabulary.fit(train, config, self._race(self._race_rows(train)) if has_race else None, hierarchy)
        vocabulary.save(output / "vocabulary.json")
        counts = {}
        for split in splits:
            for shard in _shards(request.meds_dir, split):
                frame = pl.read_parquet(shard)
                events, subjects = vocabulary.events(frame, self._race(frame.lazy()).collect() if has_race else None, config)
                relative = shard.relative_to(Path(request.meds_dir) / "data" / split)
                for kind, table in (("events", events), ("subjects", subjects)):
                    target = output / kind / split / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    table.write_parquet(target)
                n_subjects, n_events = counts.get(split, (0, 0))
                counts[split] = (n_subjects + subjects.height, n_events + events.height)
        stored = {}
        for split in ("train", "tuning"):
            if split in splits:
                sequences = _build_sequences(vocabulary, output, split)
                _save_sequences(sequences, output / SEQUENCES_DIR / split)
                stored[split] = {"sequences": len(sequences), "tokens": sequences.total}
        (output / "payload.json").write_text(json.dumps({
            "vocabulary": _digest(output / "vocabulary.json"),
            "vocabulary_size": len(vocabulary.tokens),
            "fitted_on": "train",
            "hierarchy_file": None if config.hierarchy_file is None else {
                "path": str(config.hierarchy_file), "digest": _digest(config.hierarchy_file)},
            "meds_shards": {str(p.relative_to(request.meds_dir)): _digest(p) for s in splits for p in _shards(request.meds_dir, s)},
            "splits": {split: {"subjects": n, "events": e} for split, (n, e) in counts.items()},
            "training_sequences": stored,
        }, indent=1))
        return PayloadMetadata("curiosity-events", 2)

    def _race_rows(self, frame: pl.LazyFrame) -> pl.LazyFrame:
        """The rows recording a race (``subject_id, time`` and the race column), streamed out of a whole split so
        :meth:`_race` then works on these few rows only."""
        column = self.config.race_column
        rows = frame.filter(pl.col(column).is_not_null()).select("subject_id", "time", column)
        return rows.collect(engine="streaming").lazy()

    def _race(self, frame: pl.LazyFrame) -> pl.LazyFrame:
        """First recorded race per subject and its time (null for a static row); prompts use it only once visible."""
        column = self.config.race_column
        return (
            frame.filter(pl.col(column).is_not_null()).sort("subject_id", "time", nulls_last=False)
            .group_by("subject_id").agg(pl.col(column).first().cast(pl.String).alias("race"), pl.col("time").first())
        )

    # ---- pretrain ------------------------------------------------------------------------------------------
    def pretrain(self, request: PretrainRequest) -> PayloadMetadata:
        """Next-token pretraining on packed training sequences; tuning sequences only for early stopping."""
        data = request.data.directory
        vocabulary = _Vocabulary.load(data / "vocabulary.json")
        train, tuning = (_training_sequences(vocabulary, data, split) for split in ("train", "tuning"))
        if self.config.budget_mode:  # scaling study: a fixed FLOP budget, curve in scaling/run.json
            model, summary, curve = _model.pretrain_budget(
                train, tuning, self.config, len(vocabulary.tokens), vocabulary.ids[PAD], request.execution.seed,
            )
            model.save_pretrained(request.output.directory / "model")
            curve.write(request.output.directory)
            (request.output.directory / "payload.json").write_text(json.dumps({
                "vocabulary": _payload(data)["vocabulary"], "training": summary,
            }, indent=1))
            return PayloadMetadata("curiosity-qwen2", 2)
        checkpoints = self.config.checkpoint_dir or _default_checkpoint_dir(data)
        model, summary = _model.pretrain(
            train, tuning, self.config, len(vocabulary.tokens), vocabulary.ids[PAD], request.execution.seed,
            checkpoints,
        )
        model.save_pretrained(request.output.directory / "model")
        if self.config.checkpoint_dir is None and summary["stage1_checkpoint"] is not None:
            # The default location is scratch space for a retry: free it once the model is saved.
            Path(summary["stage1_checkpoint"]["path"]).unlink(missing_ok=True)
            summary["stage1_checkpoint"]["removed"] = True
            try:
                checkpoints.rmdir()
            except OSError:  # another run's checkpoints are still there
                pass
        (request.output.directory / "payload.json").write_text(json.dumps({
            "vocabulary": _payload(data)["vocabulary"], "training": summary,
        }, indent=1))
        return PayloadMetadata("curiosity-qwen2", 2)

    # ---- infer_trajectories --------------------------------------------------------------------------------
    def infer_trajectories(self, request: InferTrajectoriesRequest) -> PayloadMetadata:
        """``n_samples`` futures per key from its real history up to and including ``prediction_time``."""
        config, data = replace(self.config, **self.generation_settings), request.data.directory
        vocabulary = _Vocabulary.load(data / "vocabulary.json")
        ids = vocabulary.ids
        token_seconds = np.array([_token_seconds(t) if t.startswith("TIME//") else 0.0 for t in vocabulary.tokens])
        stop_ids = {ids[EOS]: "death", ids[BOS]: "end_of_record"}  # EOS follows only a death (0826 Sec. 2.2.2)
        keys = request.index.read().select(PREDICTION_KEYS).sort(PREDICTION_KEYS)
        wanted = keys["subject_id"].unique().implode()

        def read(kind: str) -> pl.DataFrame:
            files = sorted(p for split in request.index.splits for p in (data / kind / split).rglob("*.parquet"))
            if not files:
                raise ValueError(f"No prepared {kind} for splits {list(request.index.splits)}")
            return pl.read_parquet(files).filter(pl.col("subject_id").is_in(wanted))

        subjects = read("subjects")
        missing = set(keys["subject_id"]) - set(subjects["subject_id"])
        if missing:  # a count, never subject IDs: messages reach logs
            raise ValueError(f"{len(missing)} index subjects are not in the prepared splits {list(request.index.splits)}")
        prompts = vocabulary.sequences(read("events"), subjects, keys)
        events, samples = [], []
        log.info("generating %d futures for each of %d prediction times (%d subjects), up to %d tokens and %d attempts "
                 "each, horizon %.0f days", config.n_samples, prompts.height, prompts["subject_id"].n_unique(),
                 config.max_new_tokens, config.max_attempts, config.horizon_days)
        rows = prompts.rows()
        seeds = [_model.key_seed(request.execution.seed, subject_id, (prediction_time - _EPOCH) // timedelta(microseconds=1))
                 for subject_id, prediction_time, _ in rows]
        started = time.monotonic()
        last = [started]

        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if done == total or now - last[0] >= 60:
                last[0], elapsed = now, now - started
                log.info("generation: %d/%d prediction times, %.0f s elapsed, %.1f s per prediction time, about %.0f s "
                         "left", done, total, elapsed, elapsed / done, elapsed / done * (total - done))

        weights = request.pretrained.directory / "model"
        if config.generation_backend == "sglang":
            from . import _sglang

            engine = _sglang.open_engine(weights, config, request.execution.seed)
            try:
                generated = _sglang.generate_many(engine, [prompt for _, _, prompt in rows], seeds, config,
                                                  token_seconds, stop_ids, progress)
            finally:
                engine.shutdown()
            backend = {"name": "sglang", "version": _sglang.version(), "deterministic": config.sglang_deterministic,
                       "mem_fraction_static": config.sglang_mem_fraction_static,
                       "attention_backend": config.sglang_attention_backend}
            sampler = ("SGLang's deterministic sampler: Gumbel-max hashed from (sampling_seed, position), sampling_seed = "
                       "sha256(key seed:future index:attempt); independent of generation_batch_size"
                       if config.sglang_deterministic else "SGLang's sampler, unseeded per future; depends on scheduling")
        else:
            model = _model.load_model(weights, config)
            generated = _model.generate_many(model, [prompt for _, _, prompt in rows], seeds, config, token_seconds,
                                             stop_ids, progress)
            backend = {"name": "hf"}
            sampler = ("inverse CDF of a uniform hashed from (key seed, future index, step); independent of "
                       "generation_batch_size")
        for (subject_id, prediction_time, prompt), seed, futures in zip(rows, seeds, generated):
            draws = np.random.default_rng(seed)
            for sample, (tokens, reason) in enumerate(futures):
                decoded, clock, invalid = vocabulary.decode(tokens, prediction_time, draws.random(len(tokens)))
                events.extend((subject_id, prediction_time, sample, *event) for event in decoded)
                samples.append((subject_id, prediction_time, sample, reason, clock, len(tokens), invalid, len(prompt)))
        output = request.output.directory
        pl.DataFrame(events, orient="row", schema={
            "subject_id": pl.Int64, "prediction_time": pl.Datetime("us"), "sample": pl.Int32,
            "time": pl.Datetime("us"), "code": pl.String, "numeric_value": pl.Float64, "text_value": pl.String,
        }).write_parquet(output / "events.parquet")
        pl.DataFrame(samples, orient="row", schema={
            "subject_id": pl.Int64, "prediction_time": pl.Datetime("us"), "sample": pl.Int32, "stop_reason": pl.String,
            "end_time": pl.Datetime("us"), "generated_tokens": pl.Int32, "invalid_tokens": pl.Int32, "prompt_tokens": pl.Int32,
        }).write_parquet(output / "samples.parquet")
        (output / "payload.json").write_text(json.dumps({
            "vocabulary": _payload(data)["vocabulary"],
            "n_samples": config.n_samples,
            "generation_batch_size": config.generation_batch_size,
            "backend": backend,
            "sampling": {"temperature": config.temperature, "top_k": None, "top_p": None,
                         "key_seed": "sha256(seed:subject_id:prediction_time_us)", "draws": sampler},
            "horizon_days": config.horizon_days,
            "max_new_tokens": config.max_new_tokens, "max_attempts": config.max_attempts,
            "prompt": "BOS, demographics at the start of the visible timeline, events recorded at or before "
                      "prediction_time (vitals not yet superseded by then), then the elapsed-gap time tokens",
            "time_units": "time tokens advance by the geometric mean of their bucket; generated events are placed "
                          "strictly after prediction_time",
            "stop_reasons": {"death": "EOS generated (it follows only a death)", "end_of_record": "BOS generated",
                             "horizon": "generated time passed the horizon", "token_budget": "attempts exhausted"},
        }, indent=1))
        return PayloadMetadata("curiosity-trajectories", 2)

    # ---- predict_zero_shot_materialized --------------------------------------------------------------------
    def predict_zero_shot_materialized(self, request: PredictZeroShotMaterializedRequest) -> PayloadMetadata:
        """Evaluate the ACES task on real history plus each future; probability = positives / resolved futures."""
        from aces_relaxations import extract
        from aces_relaxations.extraction import extract_label_window_bounds

        config, task = self.config, _load_task(request.task)
        keys = request.index.read().select(PREDICTION_KEYS).sort(PREDICTION_KEYS)
        trajectories = request.trajectories.directory
        samples = pl.read_parquet(trajectories / "samples.parquet").join(keys, on=PREDICTION_KEYS, how="semi")
        samples = samples.sort(*PREDICTION_KEYS, "sample").with_row_index("pseudo_id").with_columns(pl.col("pseudo_id").cast(pl.Int64))
        generated = pl.read_parquet(trajectories / "events.parquet")
        meds = pl.scan_parquet(sorted((Path(request.meds_dir) / "data").rglob("*.parquet"))).select(
            "subject_id", "time", "code", "numeric_value"
        )
        outcomes = []
        log.info("evaluating the task on %d prediction times x %d futures", keys.height, self.config.n_samples)
        for start in range(0, keys.height, _KEYS_PER_CHUNK):
            log.info("task evaluation: prediction times %d-%d of %d", start + 1, min(start + _KEYS_PER_CHUNK, keys.height),
                     keys.height)
            chunk = keys.slice(start, _KEYS_PER_CHUNK)
            chunk_samples = samples.join(chunk, on=PREDICTION_KEYS, how="semi")
            real = (
                meds.filter(pl.col("subject_id").is_in(chunk["subject_id"].unique().implode())).collect()
                .join(chunk_samples.select(*PREDICTION_KEYS, "pseudo_id"), on="subject_id")
                .filter(pl.col("time").is_null() | (pl.col("time") <= pl.col("prediction_time")))
            )
            future = generated.join(chunk_samples.select(*PREDICTION_KEYS, "sample", "pseudo_id"), on=[*PREDICTION_KEYS, "sample"])
            columns = [pl.col("pseudo_id").alias("subject_id"), "time", "code", pl.col("numeric_value").cast(pl.Float32)]
            frame = pl.concat([real.select(columns), future.select(columns)]).sort("subject_id", "time", nulls_last=False)
            anchors = chunk_samples.select(pl.col("pseudo_id").alias("subject_id"), "prediction_time")
            anchor = ["subject_id", "prediction_time"]
            # Another trigger could resolve to the same anchor: any positive realization counts as positive.
            labels = extract(task, frame).join(anchors, on=anchor, how="semi").group_by(anchor).agg(pl.col("boolean_value").max())
            bounds = extract_label_window_bounds(task, frame).group_by(anchor).agg(pl.col("label_window_end").max())
            outcomes.append(
                chunk_samples.join(labels, left_on=["pseudo_id", "prediction_time"], right_on=["subject_id", "prediction_time"], how="left")
                .join(bounds, left_on=["pseudo_id", "prediction_time"], right_on=["subject_id", "prediction_time"], how="left")
            )
        per_key = _aggregate(pl.concat(outcomes), config.fallback_probability)
        log.info("predictions: %d prediction times, %d without any resolved future (fallback %.2f)", per_key.height,
                 per_key.filter(pl.col("resolved") == 0).height, config.fallback_probability)
        output = request.output.directory
        # meds-evaluation (MEDS-DEV) needs a decision as well as the probability: positive at 0.5 or more.
        per_key.select(
            *PREDICTION_KEYS,
            (pl.col("predicted_boolean_probability") >= 0.5).alias("predicted_boolean_value"),
            "predicted_boolean_probability",
        ).write_parquet(output / "predictions.parquet")
        unresolved = per_key.filter(pl.col("resolved") == 0).select(*PREDICTION_KEYS, "samples", "resolved")
        unresolved.write_ipc(output / "unresolved_keys.arrow")
        resolved_fraction = float(per_key["resolved"].sum() / max(int(per_key["samples"].sum()), 1))
        self._ledger(trajectories, unresolved.height, per_key.height, resolved_fraction).write(output)
        return PayloadMetadata("curiosity-predictions", 2)

    def _ledger(self, trajectories: Path, unresolved: int, total: int, resolved_fraction: float) -> RelaxationLedger:
        generation = _payload(trajectories)
        n = generation["n_samples"]
        return RelaxationLedger(
            query_language="ACES task evaluated on each key's real history (time <= prediction_time) joined with "
                           "each Curiosity-generated future",
            decoded_quantity=f"positives / resolved futures among {n} sampled futures per key (paper Eq. 2 extended); "
                             f"{self.config.fallback_probability} when no future resolves the task",
            exact=False,
            steps=(
                {"name": "monte_carlo", "kind": "approximation", "direction": "unbiased",
                 "detail": f"{n} futures per key at temperature {generation['sampling']['temperature']}, no top-k/top-p"},
                {"name": "generation_limit", "kind": "approximation", "direction": "unknown",
                 "detail": f"horizon {generation['horizon_days']} days, {generation['max_attempts']} x "
                           f"{generation['max_new_tokens']} new tokens; a negative whose label window ends after "
                           "the future's last generated time (unless it ended in death) is unresolved"},
                {"name": "task_population", "kind": "algorithm_assumption", "direction": "unknown",
                 "detail": "futures that violate the task's post-prediction criteria or never realize its windows "
                           "are excluded: estimates P(label | the future stays in the task population); only the "
                           "label window, not criteria windows, is checked against the generation end"},
                {"name": "fallback", "kind": "algorithm_assumption", "direction": "unknown",
                 "detail": f"{unresolved} of {total} keys had no resolved future (unresolved_keys.arrow); "
                           f"{resolved_fraction:.3f} of all futures resolved"},
            ),
        )


# Declarative implementation/completion metadata, never fitted algorithms or mutable runtime state.
IMPLEMENTATIONS = {
    "zero_shot_materialized": Curiosity,
}
PROFILES = tuple(IMPLEMENTATIONS)
STUB_PROFILES: set[str] = set()


def create_repository():
    return CuriosityRepository(IMPLEMENTATIONS, repo=Path(__file__).resolve().parents[2])
