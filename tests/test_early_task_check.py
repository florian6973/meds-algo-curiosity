"""The task check of predict_zero_shot_materialized, run by infer_trajectories before any generation when it is given
the task files: same verdict in both steps, no model or engine touched on failure, unchanged futures on success."""

import dataclasses
import sys
from datetime import datetime, timedelta

import polars as pl
import pytest
from aces.config import TaskExtractorConfig
from meds_algorithm.tasks.spec import TaskSpec

from curiosity_meds import CuriosityConfig, _model, _sglang
from curiosity_meds import __main__ as cli
from curiosity_meds._tokenizer import _Vocabulary
from curiosity_meds.curiosity_meds import (
    _check_generable,
    _early_task_check,
    check_task_generable,
    create_repository,
)

from .e2e import PREDICATES_FILE, TASK_FILE, TEST_CONFIG

T0 = datetime(2150, 1, 1, 8)
MESSAGE = "cannot generate any matching event"
DEATH = 'regex: "MEDS_DEATH.*"'
# Replacements of the label predicate: (regex, generable by the fixture vocabulary below).
VARIANTS = {
    "death": ("MEDS_DEATH.*", True),
    "chart_code": ("^ICU_CHART//220052//", True),
    "absent_code": ("^NEVER_RECORDED//", False),
}


def _task(tmp_path, regex: str):
    path = tmp_path / f"task_{abs(hash(regex))}.yaml"
    path.write_text(TASK_FILE.read_text().replace(DEATH, f'regex: "{regex}"'))
    return path


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """A prepared-data directory holding only the fitted vocabulary, all ``check_task_generable`` reads."""
    schema = {"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String, "numeric_value": pl.Float32}
    events = pl.DataFrame([
        (3, T0, "ICU_ADMISSION//MICU", None), (3, T0 + timedelta(days=3), "ICU_DISCHARGE//MICU", None),
        (4, T0, "MEDS_DEATH", None), (5, T0, "ICU_CHART//220052//mmHg", 70.0),
    ], orient="row", schema=schema)
    config = CuriosityConfig(min_code_count=1, min_code_share=0.0, min_bucket_observations=5)
    directory = tmp_path_factory.mktemp("data")
    _Vocabulary.fit(events.lazy(), config, None).save(directory / "vocabulary.json")
    return directory


@pytest.mark.parametrize("variant", VARIANTS)
def test_check_task_generable_is_the_predict_check(data_dir, tmp_path, variant):
    regex, generable = VARIANTS[variant]
    task = _task(tmp_path, regex)
    vocabulary = _Vocabulary.load(data_dir / "vocabulary.json")
    if generable:
        _check_generable(TaskExtractorConfig.load(task, PREDICATES_FILE), vocabulary)
        check_task_generable(data_dir, TaskSpec(task, PREDICATES_FILE))
        return
    with pytest.raises(ValueError, match=MESSAGE) as reference:
        _check_generable(TaskExtractorConfig.load(task, PREDICATES_FILE), vocabulary)
    with pytest.raises(ValueError, match=MESSAGE) as early:
        check_task_generable(data_dir, TaskSpec(task, PREDICATES_FILE))
    assert str(early.value) == str(reference.value)
    assert "['death']" in str(early.value)


def test_early_check_only_consumes_its_arguments_for_infer_trajectories(data_dir, tmp_path):
    arguments = {"input_data_dir": str(data_dir), "output_trajectories_dir": "out"}
    assert _early_task_check("infer_trajectories", arguments) is arguments  # without the task files: unchanged
    task = {"external_task_criteria_file": str(TASK_FILE), "external_predicates_file": str(PREDICATES_FILE)}
    assert _early_task_check("infer_trajectories", {**arguments, **task}) == arguments
    predict = {**arguments, **task}
    assert _early_task_check("predict_zero_shot_materialized", predict) is predict  # predict keeps its own check
    bad = {**arguments, "external_task_criteria_file": str(_task(tmp_path, "^NEVER_RECORDED//"))}
    with pytest.raises(ValueError, match=MESSAGE):
        _early_task_check("infer_trajectories", {**bad, "external_predicates_file": str(PREDICATES_FILE)})
    with pytest.raises(ValueError, match="needs external_task_criteria_file"):
        _early_task_check("infer_trajectories", {**arguments, "external_predicates_file": str(PREDICATES_FILE)})
    with pytest.raises(FileNotFoundError):
        _early_task_check("infer_trajectories", {**arguments, "external_task_criteria_file": str(tmp_path / "no.yaml")})


# ---- lifecycle, on the shared signal run's prepared data and model ------------------------------------------------


@pytest.fixture
def generation_calls(monkeypatch):
    """Record every entry into a generation backend (the HF loop, its model loading, the SGLang engine)."""
    calls = []

    def spy(name, function):
        def wrapper(*args, **kwargs):
            calls.append(name)
            return function(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(_model, "load_model", spy("load_model", _model.load_model))
    monkeypatch.setattr(_model, "generate_many", spy("generate_many", _model.generate_many))
    monkeypatch.setattr(_sglang, "open_engine", spy("open_engine", _sglang.open_engine))
    return calls


def _infer_arguments(run, output, config_file, task=None):
    arguments = [
        f"input_data_dir={run.artifacts['preprocess_data']}",
        f"input_pretrained_algorithm_dir={run.artifacts['pretrain']}",
        f"external_index_dir={run.labels_dir}", "splits=[held_out]",
        f"output_trajectories_dir={output}", f"config_file={config_file}", f"seed={run.inputs['seed']}",
    ]
    if task is not None:
        arguments += [f"external_task_criteria_file={task}", f"external_predicates_file={PREDICATES_FILE}"]
    return arguments


def _cli(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["curiosity-meds", "infer_trajectories", "--profile", "zero_shot_materialized",
                                      *arguments])
    cli.main()


def test_infer_trajectories_stops_before_generation_on_an_ungenerable_task(
    signal_run, tmp_path, monkeypatch, capsys, generation_calls,
):
    output = tmp_path / "trajectories"
    task = _task(tmp_path, "^NEVER_RECORDED//")
    with pytest.raises(SystemExit) as exit_:
        _cli(monkeypatch, *_infer_arguments(signal_run, output, TEST_CONFIG.save(tmp_path / "config.json"), task))
    assert exit_.value.code != 0
    error = capsys.readouterr().err
    assert "The task needs predicates ['death'] after the prediction time" in error and MESSAGE in error
    assert generation_calls == []
    assert not output.exists()


@pytest.mark.parametrize("with_task", [True, False], ids=["generable_task", "no_task_files"])
def test_infer_trajectories_generates_as_before_otherwise(signal_run, tmp_path, monkeypatch, generation_calls, with_task):
    """With a generable task, or without the task files (as before), the futures are the shared run's."""
    output = tmp_path / "trajectories"
    task = TASK_FILE if with_task else None
    _cli(monkeypatch, *_infer_arguments(signal_run, output, TEST_CONFIG.save(tmp_path / "config.json"), task))
    assert generation_calls == ["load_model", "generate_many"]
    for name in ("samples.parquet", "events.parquet"):
        reference = pl.read_parquet(signal_run.artifacts["infer_trajectories"] / name)
        assert pl.read_parquet(output / name).equals(reference)


@pytest.mark.parametrize("variant", ["death", "absent_code"])
def test_both_steps_give_the_same_verdict(signal_run, tmp_path, variant):
    """The early check fails exactly when predict_zero_shot_materialized fails it, with the same message."""
    regex, _ = VARIANTS[variant]
    task, data = _task(tmp_path, regex), signal_run.artifacts["preprocess_data"]
    early = later = None
    try:
        check_task_generable(data, TaskSpec(task, PREDICATES_FILE))
    except ValueError as error:
        early = str(error)
    try:
        create_repository().run("predict_zero_shot_materialized", {
            "input_data_dir": str(data), "input_trajectories_dir": str(signal_run.artifacts["infer_trajectories"]),
            "external_meds_dir": str(signal_run.inputs["external_meds_dir"]),
            "external_index_dir": str(signal_run.labels_dir), "splits": ["held_out"],
            "external_task_criteria_file": str(task), "external_predicates_file": str(PREDICATES_FILE),
            "output_predictions_dir": str(tmp_path / "predictions"), "seed": signal_run.inputs["seed"],
            "config_file": str(TEST_CONFIG.save(tmp_path / "config.json")),
        }, profile="zero_shot_materialized")
    except ValueError as error:
        later = str(error)
    assert early == later
    assert (early is None) == VARIANTS[variant][1]


# ---- the generation horizon taken from the task ----------------------------------------------------------------

def _offset_task(tmp_path, days: int):
    """A future-only task: the label (death) counted from 30 days after the prediction time to ``days`` after it."""
    path = tmp_path / f"offset_{days}.yaml"
    path.write_text(f"""predicates:
  death:
    code: {{regex: "MEDS_DEATH.*"}}
  admission:
    code: {{regex: "^ICU_ADMISSION//.*"}}
trigger: admission
windows:
  input:
    start: null
    end: trigger
    start_inclusive: true
    end_inclusive: true
    index_timestamp: end
  blackout:
    start: input.end
    end: start + 30d
    start_inclusive: false
    end_inclusive: true
  target:
    start: blackout.end
    end: start + {days - 30}d
    start_inclusive: false
    end_inclusive: true
    label: death
""")
    return path


def test_the_horizon_is_the_task_windows_reach(tmp_path):
    from curiosity_meds.curiosity_meds import (
        task_generation_settings,
        task_horizon_days,
    )

    long = TaskExtractorConfig.load(_offset_task(tmp_path, 1825))
    assert task_horizon_days(long) == pytest.approx(1825)
    config = CuriosityConfig(horizon_days=365.0, max_attempts=5)
    settings = task_generation_settings(config, long)
    assert settings["horizon_days"] == pytest.approx(1825) and settings["max_attempts"] == 25  # same tokens per day
    short = TaskExtractorConfig.load(_offset_task(tmp_path, 90))
    assert task_horizon_days(short) == pytest.approx(90)
    assert task_generation_settings(config, short) == {}  # a shorter task keeps the configured horizon
    assert task_generation_settings(CuriosityConfig(horizon_days=365.0, horizon_from_task=False), long) == {}


def test_an_event_bound_task_keeps_the_configured_horizon():
    from curiosity_meds.curiosity_meds import task_horizon_days

    task = _load_fixture_task()
    assert task_horizon_days(task) is None or task_horizon_days(task) <= 365


def _load_fixture_task():
    return TaskExtractorConfig.load(TASK_FILE, PREDICATES_FILE)


FIXED_HORIZON_TASK = """predicates:
  icu_admission: ???
  icu_discharge: ???
  death:
    code: { regex: "MEDS_DEATH.*" }
trigger: icu_admission
windows:
  input:
    start: null
    end: trigger + 24h
    start_inclusive: True
    end_inclusive: True
    index_timestamp: end
  target:
    start: input.end
    end: start + 2d
    start_inclusive: False
    end_inclusive: True
    label: death
"""


def test_a_pretrained_model_generates_to_the_task_horizon_through_the_repository(tmp_path):
    """Regression (0.1.11): the task horizon changed the algorithm's configuration, so ``infer_trajectories`` refused
    the pretrained model ("Fitted algorithm/configuration mismatch"). It now applies to generation only."""
    import json

    from .e2e import run_e2e

    task = tmp_path / "fixed_horizon.yaml"
    task.write_text(FIXED_HORIZON_TASK)
    config = dataclasses.replace(TEST_CONFIG, horizon_days=1.0)
    result = run_e2e(tmp_path / "run", profile="zero_shot_materialized", config=config, infer_task_criteria_file=task)
    payload = json.loads((result.artifacts["infer_trajectories"] / "payload.json").read_text())
    assert payload["horizon_days"] == pytest.approx(2.0)
    assert payload["max_attempts"] == 2 * TEST_CONFIG.max_attempts
