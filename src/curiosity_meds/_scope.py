"""SCOPE estimator for Curiosity (README "SCOPE estimator"): its coverage, the event tokens, and the task adapter.

SCOPE (arXiv 2602.03730, ``meds_algorithm.estimators``) replaces each future's 0/1 outcome by the sum, over the steps of
the task's window, of the model's probability that the step emits the target event (up to its first occurrence). The
estimate stays unbiased because a step's time is known before it is sampled: Curiosity's time advances only through
time tokens. Its events are sets of single tokens, so this module works on whole-code tokens (``CODE//<code>``) only.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml

from .config import CuriosityConfig

_NAME = re.compile(r"[^A-Za-z0-9_]")
_REGEX = "regex:"
_HOUR = timedelta(hours=1)

# Settings that only affect inference: a model pretrained with other values of these is still the same fitted model.
INFERENCE_ONLY = frozenset({
    "n_samples", "generation_batch_size", "temperature", "max_new_tokens", "max_attempts", "horizon_days",
    "fallback_probability", "zero_shot_estimator", "scope_coverage_file", "scope_task_criteria_file",
    "scope_predicates_file", "device", "generation_backend", "sglang_deterministic", "sglang_mem_fraction_static",
    "sglang_attention_backend",
})


def _event_name(predicate: str) -> str:
    name = _NAME.sub("_", predicate)
    return name if name[:1].isalpha() else f"e_{name}"


@dataclass(frozen=True)
class TaskWindow:
    """The task's label window measured from the prediction time, as SCOPE answers it: the first ``target`` in
    (prediction time + ``start_hours``, the earlier of prediction time + ``horizon_hours`` and the first ``end``]."""

    target: str
    target_codes: tuple[str, ...]
    end: str | None = None
    end_codes: tuple[str, ...] = ()
    start_hours: float | None = None
    horizon_hours: float | None = None
    steps: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def merged_predicates(criteria_file: Path, predicates_file: Path | None) -> dict[str, Any]:
    """The task's predicates with the dataset's definitions filled in (ACES: the dataset file overrides)."""
    predicates = dict(yaml.safe_load(Path(criteria_file).read_text()).get("predicates") or {})
    if predicates_file is not None:
        predicates.update(yaml.safe_load(Path(predicates_file).read_text()).get("predicates") or {})
    return predicates


def _offsets(task):
    """``endpoint(window, "start" | "end")``: its fixed offset from the trigger, or None (event-bound, record start)."""
    from aces.utils import parse_timedelta

    windows, memo = task.windows, {}

    def parse(offset: str | None) -> timedelta:
        if not offset:
            return timedelta(0)
        text = str(offset).strip()
        sign = -1 if text.startswith("-") else 1
        return sign * parse_timedelta(text.lstrip("+-").strip())

    def endpoint(name: str, which: str) -> timedelta | None:
        if (name, which) in memo:
            return memo[name, which]
        memo[name, which] = None  # cycles resolve to "not fixed"
        window = windows[name]
        parsed = window._parsed_start if which == "start" else window._parsed_end
        value = None
        if parsed is not None and not parsed.get("event_bound"):
            reference = parsed["referenced"]
            if reference == "trigger":
                base = timedelta(0)
            elif reference in ("start", "end"):
                base = endpoint(name, reference)
            else:
                other, _, side = reference.partition(".")
                base = endpoint(other, side)
            value = None if base is None else base + parse(parsed.get("offset"))
        memo[name, which] = value
        return value

    return endpoint


def task_window(task, predicates: dict[str, Any], vocabulary_codes) -> TaskWindow:
    """Map an ACES task to a ``TaskWindow``, or raise ``ScopeCoverageError`` naming what SCOPE cannot express.

    Supported: a label window starting a fixed time after the prediction time (``start_hours``, 0 for none) and ending
    a fixed time later or at the next occurrence of a predicate; its label and end predicate must be code sets (exact
    code, ``any``, regex, ``or``). The task's other criteria are not mapped: they are checked by ACES on each future
    (``accepted_samples``), as for the Monte Carlo estimate.
    """
    from meds_algorithm.estimators import ScopeCoverageError, event_from_aces_predicate

    label = task.windows[task.label_window]
    endpoint = _offsets(task)
    index = task.windows[task.index_timestamp_window]
    prediction = endpoint(task.index_timestamp_window, index.index_timestamp)
    start = endpoint(task.label_window, "start")
    if prediction is None or start is None:
        raise ScopeCoverageError("SCOPE needs the prediction time and the label window start at fixed offsets from "
                                 "the trigger")
    start_hours = (start - prediction) / _HOUR
    if start_hours < 0:
        raise ScopeCoverageError("the label window starts before the prediction time (a look-back label)")
    parsed_end = label._parsed_end
    end = None
    horizon_hours = None
    if parsed_end.get("event_bound") and parsed_end["referenced"] == "start" and not parsed_end.get("occurs_before"):
        end = parsed_end["event_bound"]
    else:
        stop = endpoint(task.label_window, "end")
        if stop is None:
            raise ScopeCoverageError("the label window must end a fixed time after its start or at the next "
                                     "occurrence of a predicate")
        horizon_hours = (stop - prediction) / _HOUR
        if horizon_hours <= start_hours:
            raise ScopeCoverageError("the label window must end after it starts")

    codes = tuple(vocabulary_codes)

    def expand(predicate: str):
        try:
            return event_from_aces_predicate(predicate, predicates, codes, name=_event_name(predicate))
        except ScopeCoverageError as error:
            raise ScopeCoverageError(
                f"{error}. SCOPE sums the probability of single tokens; in Curiosity a value bound needs the "
                "code token and then a value-bucket token, and and(...) needs several codes at one time, so "
                "neither is one step's event (README 'SCOPE estimator')"
            ) from error

    target = expand(label.label)
    end_event = None if end is None else expand(end)
    steps = []
    if label.start_inclusive or not label.end_inclusive:
        steps.append({"name": "scope_window_endpoints", "kind": "approximation", "direction": "unknown",
                      "detail": "SCOPE counts (start, end]; the task's label window is "
                                f"{'[' if label.start_inclusive else '('}start, end{']' if label.end_inclusive else ')'}"
                                " (differs only for an event at exactly the start or end time)"})
    return TaskWindow(
        target=target.name, target_codes=target.codes,
        end=None if end_event is None else end_event.name, end_codes=() if end_event is None else end_event.codes,
        start_hours=start_hours or None, horizon_hours=horizon_hours, steps=tuple(steps),
    )


def coverage_for_task(window: TaskWindow):
    """The coverage that answers exactly this task."""
    from meds_algorithm.estimators import ScopeCoverage, ScopeEvent

    events = [ScopeEvent(window.target, window.target_codes)]
    if window.end is not None and window.end != window.target:
        events.append(ScopeEvent(window.end, window.end_codes))
    horizons = sorted({h for h in (window.start_hours, window.horizon_hours) if h is not None})
    return ScopeCoverage(events=tuple(events), horizons_hours=tuple(horizons),
                         window_end_events=() if window.end is None else (window.end,))


def load_coverage(config: CuriosityConfig, vocabulary_codes):
    """The coverage to summarize during generation, or None for the Monte Carlo estimator.

    ``scope_coverage_file`` (YAML: ``events: {name: [codes]}``, ``horizons_hours``, ``window_end_events``; a code
    ``regex:<pattern>`` is a regex search over the vocabulary's codes) takes precedence over the task files.
    Codes absent from the vocabulary are dropped: the model cannot generate them.
    """
    from meds_algorithm.estimators import ScopeCoverage, ScopeCoverageError, ScopeEvent

    if config.zero_shot_estimator != "scope":
        return None
    codes = set(vocabulary_codes)
    if config.scope_coverage_file is not None:
        spec = yaml.safe_load(Path(config.scope_coverage_file).read_text()) or {}
        events = []
        for name, entries in (spec.get("events") or {}).items():
            found = set()
            for entry in entries:
                entry = str(entry)
                if entry.startswith(_REGEX):
                    pattern = re.compile(entry[len(_REGEX):])
                    found |= {code for code in codes if pattern.search(code)}
                elif entry in codes:
                    found.add(entry)
            if not found:
                raise ScopeCoverageError(f"SCOPE event {name!r} matches no code of the fitted vocabulary")
            events.append(ScopeEvent(str(name), tuple(sorted(found))))
        return ScopeCoverage(
            events=tuple(events),
            horizons_hours=tuple(float(h) for h in spec.get("horizons_hours") or ()),
            window_end_events=tuple(spec.get("window_end_events") or ()),
        )
    if config.scope_task_criteria_file is None:
        raise ValueError("zero_shot_estimator=scope needs its coverage before generation: pass the task to "
                         "infer_trajectories (external_task_criteria_file, external_predicates_file), or set "
                         "scope_coverage_file or scope_task_criteria_file (and scope_predicates_file)")
    from aces.config import TaskExtractorConfig

    task = TaskExtractorConfig.load(config.scope_task_criteria_file, config.scope_predicates_file)
    predicates = merged_predicates(config.scope_task_criteria_file, config.scope_predicates_file)
    return coverage_for_task(task_window(task, predicates, sorted(codes)))


def with_task_files(config: CuriosityConfig, criteria_file, predicates_file=None) -> CuriosityConfig:
    """``config`` with SCOPE's coverage taken from the task given to ``infer_trajectories``
    (``external_task_criteria_file`` / ``external_predicates_file``, the files of the early task check), when
    ``zero_shot_estimator=scope`` and the configuration declares no coverage itself (``scope_coverage_file`` or
    ``scope_task_criteria_file``, which win). Otherwise ``config`` unchanged."""
    if (config.zero_shot_estimator != "scope" or config.scope_coverage_file is not None
            or config.scope_task_criteria_file is not None):
        return config
    return dataclasses.replace(config, scope_task_criteria_file=Path(criteria_file),
                               scope_predicates_file=Path(predicates_file) if predicates_file else None)


def token_map(coverage, token_ids: dict[str, int]):
    """``EventTokenMap`` over Curiosity's whole-code tokens."""
    from meds_algorithm.estimators import EventTokenMap

    vocabulary = {code: token_ids[f"CODE//{code}"] for event in coverage.events for code in event.codes}
    return EventTokenMap.from_coverage(coverage, vocabulary)


def query_for_task(coverage, window: TaskWindow):
    """The ``ScopeQuery`` for the task, naming the declared events whose codes equal the task's predicates."""
    from meds_algorithm.estimators import ScopeCoverageError, ScopeQuery

    def declared(name: str, codes: tuple[str, ...]) -> str:
        for event in coverage.events:
            if set(event.codes) == set(codes):
                return event.name
        raise ScopeCoverageError(
            f"no declared SCOPE event has the codes of the task's {name!r} ({len(codes)} codes); declare it "
            f"before generation (scope_coverage_file, or scope_task_criteria_file)"
        )

    target = declared(window.target, window.target_codes)
    ends = () if window.end is None else (declared(window.end, window.end_codes),)
    return ScopeQuery(target, horizon_hours=window.horizon_hours, end_events=ends, start_hours=window.start_hours)
