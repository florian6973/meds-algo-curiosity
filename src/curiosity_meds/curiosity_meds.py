"""Curiosity-0826 (arXiv 2611.15710, building on 2508.12104): a Qwen2 decoder pretrained on tokenized MEDS timelines
whose Monte Carlo futures are scored with the original ACES task (zero_shot_materialized)."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from meds_algorithm import AlgorithmRepository, PayloadMetadata, RelaxationLedger, ZeroShotMaterializedAlgorithm
from meds_algorithm.requests import (
    InferTrajectoriesRequest,
    PredictZeroShotMaterializedRequest,
    PreprocessDataRequest,
    PretrainRequest,
)

from . import _model, _scope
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


class Curiosity(ZeroShotMaterializedAlgorithm):
    name = "curiosity_meds"
    config_type = CuriosityConfig

    def validate_inputs(self, request) -> None:
        # Core's check, except that inference-only settings (generation, estimator) may differ from pretraining's.
        for _, artifact in request.artifact_inputs():
            if artifact.kind.value.endswith("algorithm"):
                producer = artifact.read_manifest().get("algorithm", {})
                recorded = {k: v for k, v in (producer.get("config") or {}).items() if k not in _scope.INFERENCE_ONLY}
                current = {k: v for k, v in self.config.to_dict().items() if k not in _scope.INFERENCE_ONLY}
                if producer.get("name") != self.name or recorded != current:
                    raise ValueError("Fitted algorithm/configuration mismatch; load its recorded configuration")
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
            vocabulary = _Vocabulary.load(request.data.directory / "vocabulary.json")
            _check_generable(_load_task(request.task), vocabulary)

    # ---- preprocess_data -----------------------------------------------------------------------------------
    def preprocess_data(self, request: PreprocessDataRequest) -> PayloadMetadata:
        """Fit the vocabulary and value buckets on the train split only, then write every split's events with them.

        Sequences are not stored: pretraining and inference build them from the events (``_Vocabulary.sequences``),
        so a prompt is assembled from what is recorded at or before its prediction time only."""
        config, output = self.config, request.output.directory
        splits = sorted(path.name for path in (Path(request.meds_dir) / "data").iterdir() if path.is_dir())
        if "train" not in splits or not _shards(request.meds_dir, "train"):
            raise FileNotFoundError(f"{request.meds_dir} has no train split")
        train = pl.scan_parquet(_shards(request.meds_dir, "train"))
        has_race = config.race_column is not None and config.race_column in train.collect_schema()
        hierarchy = load_hierarchy(config.hierarchy_file) if config.hierarchy_file is not None else ()
        vocabulary = _Vocabulary.fit(train, config, self._race(train) if has_race else None, hierarchy)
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
        (output / "payload.json").write_text(json.dumps({
            "vocabulary": _digest(output / "vocabulary.json"),
            "vocabulary_size": len(vocabulary.tokens),
            "fitted_on": "train",
            "hierarchy_file": None if config.hierarchy_file is None else {
                "path": str(config.hierarchy_file), "digest": _digest(config.hierarchy_file)},
            "meds_shards": {str(p.relative_to(request.meds_dir)): _digest(p) for s in splits for p in _shards(request.meds_dir, s)},
            "splits": {split: {"subjects": n, "events": e} for split, (n, e) in counts.items()},
        }, indent=1))
        return PayloadMetadata("curiosity-events", 2)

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
        ids = vocabulary.ids

        def sequences(split: str) -> list[np.ndarray]:
            out = []
            for shard in sorted((data / "events" / split).rglob("*.parquet")):
                subjects = pl.read_parquet(data / "subjects" / split / shard.relative_to(data / "events" / split))
                rows = vocabulary.sequences(pl.read_parquet(shard), subjects)["tokens"].to_list()
                out += [np.asarray(row, dtype=np.int64) for row in rows]
            return out

        model, summary = _model.pretrain(
            sequences("train"), sequences("tuning"), self.config, len(vocabulary.tokens), ids[PAD], request.execution.seed,
        )
        model.save_pretrained(request.output.directory / "model")
        (request.output.directory / "payload.json").write_text(json.dumps({
            "vocabulary": _payload(data)["vocabulary"], "training": summary,
        }, indent=1))
        return PayloadMetadata("curiosity-qwen2", 2)

    # ---- infer_trajectories --------------------------------------------------------------------------------
    def infer_trajectories(self, request: InferTrajectoriesRequest) -> PayloadMetadata:
        """``n_samples`` futures per key from its real history up to and including ``prediction_time``."""
        config, data = self.config, request.data.directory
        vocabulary = _Vocabulary.load(data / "vocabulary.json")
        ids = vocabulary.ids
        model = _model.load_model(request.pretrained.directory / "model", config)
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

        output = request.output.directory
        coverage = _scope.load_coverage(config, vocabulary.codes())
        scope = None
        if coverage is not None:
            shards = []

            def write_summaries(batch, summaries) -> None:
                from meds_algorithm.estimators import write_scope_summaries_batch

                write_scope_summaries_batch(
                    output, coverage, subject_ids=[rows[i][0] for i, _ in batch],
                    prediction_times=[rows[i][1] for i, _ in batch], sample_indices=[j for _, j in batch],
                    batch=summaries, shard=f"{len(shards):05d}")
                shards.append(len(batch))

            scope = (coverage, _scope.token_map(coverage, ids), write_summaries)
            log.info("SCOPE: summarizing %d events (%s), horizons %s h", len(coverage.events),
                     ", ".join(coverage.event_names), list(coverage.horizons_hours))
        generated = _model.generate_many(model, [prompt for _, _, prompt in rows], seeds, config, token_seconds,
                                         stop_ids, progress, scope)
        for (subject_id, prediction_time, prompt), seed, futures in zip(rows, seeds, generated):
            draws = np.random.default_rng(seed)
            for sample, (tokens, reason) in enumerate(futures):
                decoded, clock, invalid = vocabulary.decode(tokens, prediction_time, draws.random(len(tokens)))
                events.extend((subject_id, prediction_time, sample, *event) for event in decoded)
                samples.append((subject_id, prediction_time, sample, reason, clock, len(tokens), invalid, len(prompt)))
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
            "sampling": {"temperature": config.temperature, "top_k": None, "top_p": None,
                         "key_seed": "sha256(seed:subject_id:prediction_time_us)",
                         "draws": "inverse CDF of a uniform hashed from (key seed, future index, step); "
                                  "independent of generation_batch_size"},
            "horizon_days": config.horizon_days,
            "max_new_tokens": config.max_new_tokens, "max_attempts": config.max_attempts,
            "prompt": "BOS, demographics at the start of the visible timeline, events recorded at or before "
                      "prediction_time (vitals not yet superseded by then), then the elapsed-gap time tokens",
            "time_units": "time tokens advance by the geometric mean of their bucket; generated events are placed "
                          "strictly after prediction_time",
            "stop_reasons": {"death": "EOS generated (it follows only a death)", "end_of_record": "BOS generated",
                             "horizon": "generated time passed the horizon", "token_budget": "attempts exhausted"},
            "scope": None if coverage is None else {
                "coverage_digest": coverage.digest(),
                "source": "scope_coverage_file" if config.scope_coverage_file is not None else "task",
                "step_probabilities": "softmax(logits / temperature) the token is drawn from",
                "covered_hours": "infinite after a death, otherwise the future's generated time",
            },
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
        outcomes = pl.concat(outcomes)
        per_key = _aggregate(outcomes, config.fallback_probability)
        log.info("predictions: %d prediction times, %d without any resolved future (fallback %.2f)", per_key.height,
                 per_key.filter(pl.col("resolved") == 0).height, config.fallback_probability)
        output = request.output.directory
        scope_ledger = None
        if config.zero_shot_estimator == "scope":
            per_key, scope_ledger = self._scope_estimate(request, task, keys, outcomes, per_key)
        # meds-evaluation (MEDS-DEV) needs a decision as well as the probability: positive at 0.5 or more.
        per_key.select(
            *PREDICTION_KEYS,
            (pl.col("predicted_boolean_probability") >= 0.5).alias("predicted_boolean_value"),
            "predicted_boolean_probability",
        ).write_parquet(output / "predictions.parquet")
        unresolved = per_key.filter(pl.col("resolved") == 0).select(*PREDICTION_KEYS, "samples", "resolved")
        unresolved.write_ipc(output / "unresolved_keys.arrow")
        resolved_fraction = float(per_key["resolved"].sum() / max(int(per_key["samples"].sum()), 1))
        ledger = self._ledger(trajectories, unresolved.height, per_key.height, resolved_fraction)
        if scope_ledger is not None:
            ledger = RelaxationLedger(query_language=scope_ledger.query_language,
                                      decoded_quantity=scope_ledger.decoded_quantity, exact=False,
                                      steps=(*scope_ledger.steps, *ledger.steps[1:]))
        ledger.write(output)
        return PayloadMetadata("curiosity-predictions", 2)

    def _scope_estimate(self, request, task, keys: pl.DataFrame, outcomes: pl.DataFrame, per_key: pl.DataFrame):
        """SCOPE probabilities for the keys with a resolved future; the others keep the fallback, as with MC.

        The futures ACES does not realize (a criterion fails, or the label window never closes) are rejected,
        so SCOPE estimates the same P(label | the future stays in the task population) as the Monte Carlo
        estimate, which ``mc_probability`` keeps in ``scope_estimates.arrow`` for comparison.
        """
        from meds_algorithm.estimators import ScopeSummaries

        trajectories = request.trajectories.directory
        vocabulary = _Vocabulary.load(request.data.directory / "vocabulary.json")
        predicates = _scope.merged_predicates(request.task.criteria_file, request.task.predicates_file)
        window = _scope.task_window(task, predicates, sorted(vocabulary.codes()))
        resolved = per_key.filter(pl.col("resolved") > 0).select(PREDICTION_KEYS)
        summaries = ScopeSummaries.open(trajectories, index=resolved)
        query = _scope.query_for_task(summaries.coverage, window)
        accepted = outcomes.select(*PREDICTION_KEYS, pl.col("sample").alias("sample_index"),
                                   pl.col("boolean_value").is_not_null().alias("accepted"))
        accepted = accepted.join(resolved, on=PREDICTION_KEYS, how="semi")
        estimate = summaries.estimate(query, accepted_samples=accepted, unresolved="exclude")
        scope = estimate.predictions.select(*PREDICTION_KEYS, pl.col("predicted_boolean_probability").alias("scope"),
                                            "scope_variance", "mc_mean", pl.col("n_samples").alias("scope_samples"))
        per_key = per_key.join(scope, on=PREDICTION_KEYS, how="left")
        per_key.select(*PREDICTION_KEYS, pl.col("predicted_boolean_probability").alias("mc_probability"),
                       pl.col("scope").alias("scope_probability"), "scope_variance", "scope_samples", "resolved"
                       ).write_ipc(request.output.directory / "scope_estimates.arrow")  # not .parquet: read as predictions
        (request.output.directory / "scope_query.json").write_text(json.dumps(estimate.provenance(), indent=1))
        per_key = per_key.with_columns(
            pl.coalesce("scope", "predicted_boolean_probability").alias("predicted_boolean_probability"))
        ledger = estimate.ledger(task_steps=window.steps)
        return per_key, ledger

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
    return AlgorithmRepository(IMPLEMENTATIONS, repo=Path(__file__).resolve().parents[2])
