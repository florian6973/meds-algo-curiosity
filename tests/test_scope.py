"""SCOPE estimator (README "SCOPE estimator"): task windows, summaries kept during generation, and predictions."""

import dataclasses
import json
import math

import numpy as np
import polars as pl
import pytest
import torch
from aces.config import TaskExtractorConfig
from meds_algorithm.estimators import (
    EventTokenMap,
    ScopeCoverage,
    ScopeCoverageError,
    ScopeEvent,
    ScopeQuery,
    summarize_trajectory,
)

from curiosity_meds import CuriosityConfig, _model, _scope
from curiosity_meds.curiosity_meds import create_repository

from .e2e import PREDICATES_FILE, TASK_FILE, TEST_CONFIG

DATASET_PREDICATES = """
predicates:
  hospital_admission:
    code: {regex: "^HOSPITAL_ADMISSION//.*"}
  hospital_discharge:
    code: {regex: "^HOSPITAL_DISCHARGE//.*"}
  hemoglobin:
    code: "LAB//HGB"
"""
IN_HOSPITAL_MORTALITY = """
predicates:
  hospital_admission: ???
  hospital_discharge: ???
  death: {code: {regex: "MEDS_DEATH.*"}}
  discharge_or_death: {expr: "or(hospital_discharge, death)"}
trigger: hospital_admission
windows:
  input: {start: null, end: trigger + 24h, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  in_stay:
    start: trigger
    end: start + 24h
    start_inclusive: False
    end_inclusive: True
    has:
      hospital_discharge: (None, 0)
      death: (None, 0)
  target: {start: in_stay.end, end: start -> discharge_or_death, start_inclusive: False, end_inclusive: True,
           label: death}
"""
LOS_SHORTER_THAN_7D = IN_HOSPITAL_MORTALITY.replace(
    "end: start -> discharge_or_death", "end: start + 6d").replace("label: death", "label: hospital_discharge")
ANEMIA = """
predicates:
  hospital_admission: ???
  hemoglobin: ???
  low_hemoglobin: {code: "LAB//HGB", value_max: 7.0, value_max_inclusive: False}
trigger: hospital_admission
windows:
  input: {start: null, end: trigger + 24h, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: input.end, end: start + 24h, start_inclusive: False, end_inclusive: True,
           label: low_hemoglobin}
"""
CODES = ("MEDS_DEATH", "HOSPITAL_DISCHARGE//HOME", "HOSPITAL_ADMISSION//ER", "LAB//HGB", "ICU_DISCHARGE//MICU",
         "ICU_ADMISSION//MICU")


def _window(tmp_path, text):
    criteria, predicates = tmp_path / "task.yaml", tmp_path / "predicates.yaml"
    criteria.write_text(text)
    predicates.write_text(DATASET_PREDICATES)
    task = TaskExtractorConfig.load(criteria, predicates)
    return _scope.task_window(task, _scope.merged_predicates(criteria, predicates), CODES)


def test_meds_dev_task_shapes_map_to_scope_windows(tmp_path):
    mortality = _window(tmp_path, IN_HOSPITAL_MORTALITY)  # the label window starts at the prediction time
    assert (mortality.target_codes, mortality.end_codes) == (("MEDS_DEATH",), ("HOSPITAL_DISCHARGE//HOME", "MEDS_DEATH"))
    assert (mortality.start_hours, mortality.horizon_hours) == (None, None)
    los = _window(tmp_path, LOS_SHORTER_THAN_7D)
    assert (los.target_codes, los.end, los.horizon_hours) == (("HOSPITAL_DISCHARGE//HOME",), None, 144.0)
    task = TaskExtractorConfig.load(TASK_FILE, PREDICATES_FILE)  # the fixture: a 24 h gap after the prediction time
    icu = _scope.task_window(task, _scope.merged_predicates(TASK_FILE, PREDICATES_FILE), CODES)
    assert (icu.start_hours, icu.end_codes) == (24.0, ("ICU_DISCHARGE//MICU", "MEDS_DEATH"))
    coverage = _scope.coverage_for_task(icu)
    assert coverage.horizons_hours == (24.0,) and coverage.window_end_events == (icu.end,)
    assert _scope.query_for_task(coverage, icu) == ScopeQuery(icu.target, end_events=(icu.end,), start_hours=24.0)


def test_value_bounds_are_rejected_with_the_reason(tmp_path):
    with pytest.raises(ScopeCoverageError, match="value-bucket token"):
        _window(tmp_path, ANEMIA)


def test_queries_need_declared_events_with_the_same_codes(tmp_path):
    window = _window(tmp_path, IN_HOSPITAL_MORTALITY)
    coverage = ScopeCoverage(events=(ScopeEvent("death", ("MEDS_DEATH",)),))
    with pytest.raises(ScopeCoverageError, match="declare it before generation"):
        _scope.query_for_task(coverage, window)


def test_coverage_file_expands_regexes_over_the_vocabulary(tmp_path):
    spec = tmp_path / "coverage.yaml"
    spec.write_text("events:\n  death: [MEDS_DEATH]\n  out: ['regex:^HOSPITAL_DISCHARGE//', MEDS_DEATH, NOT_FITTED]\n"
                    "horizons_hours: [24, 48]\nwindow_end_events: [out]\n")
    config = CuriosityConfig(zero_shot_estimator="scope", scope_coverage_file=spec)
    coverage = _scope.load_coverage(config, CODES)
    assert coverage.event("out").codes == ("HOSPITAL_DISCHARGE//HOME", "MEDS_DEATH")
    assert coverage.horizons_hours == (24.0, 48.0)
    assert _scope.load_coverage(CuriosityConfig(), CODES) is None
    with pytest.raises(ValueError, match="hierarchy_file"):
        CuriosityConfig(zero_shot_estimator="scope", hierarchy_file=spec)


def test_scope_with_the_sglang_backend_fails_fast():
    """SCOPE is accumulated in the HF decoding loop only: scope + sglang is rejected when the configuration is built,
    not silently generated without summaries."""
    with pytest.raises(ValueError, match="zero_shot_estimator=scope needs generation_backend=hf"):
        dataclasses.replace(TEST_CONFIG, device="cuda", zero_shot_estimator="scope", generation_backend="sglang")
    dataclasses.replace(TEST_CONFIG, device="cuda", generation_backend="sglang")  # MC on SGLang stays allowed


def test_infer_trajectories_task_files_declare_the_coverage(tmp_path):
    """The task files of infer_trajectories' early check are SCOPE's coverage source, unless the configuration
    declares one; they leave a Monte Carlo configuration unchanged."""
    criteria, predicates = tmp_path / "task.yaml", tmp_path / "predicates.yaml"
    scope = dataclasses.replace(TEST_CONFIG, zero_shot_estimator="scope")
    filled = _scope.with_task_files(scope, str(criteria), str(predicates))
    assert (filled.scope_task_criteria_file, filled.scope_predicates_file) == (criteria, predicates)
    assert _scope.with_task_files(scope, str(criteria)).scope_predicates_file is None
    assert _scope.with_task_files(TEST_CONFIG, str(criteria), str(predicates)) is TEST_CONFIG
    explicit = dataclasses.replace(scope, scope_task_criteria_file=TASK_FILE)
    assert _scope.with_task_files(explicit, str(criteria), str(predicates)) is explicit
    declared = dataclasses.replace(scope, scope_coverage_file=tmp_path / "coverage.yaml")
    assert _scope.with_task_files(declared, str(criteria), str(predicates)) is declared


def test_generation_summaries_equal_the_reference_from_recomputed_logits():
    """Every future's summary equals ``summarize_trajectory`` on probabilities recomputed by a fresh forward pass
    over prompt + future, so the accumulator sees exactly the distribution each token was drawn from."""
    config = CuriosityConfig(capacity=1 / 12, num_layers=1, context_length=64, extension_warmup_epochs=0,
                             extension_epochs=0, max_new_tokens=12, max_attempts=1, n_samples=16, horizon_days=1.0,
                             temperature=0.8, device="cpu")
    _model._seeded(3)
    model = _model.build_model(config, 12, 0).eval()
    seconds = np.zeros(12)
    seconds[[2, 3]] = [3 * 3600.0, 9 * 3600.0]  # time tokens: 3 h and 9 h
    stops = {5: "death", 6: "end_of_record"}
    coverage = ScopeCoverage(events=(ScopeEvent("death", ("D",)), ScopeEvent("out", ("O", "D"))),
                             horizons_hours=(6.0, 12.0), window_end_events=("out",))
    tokens = EventTokenMap.from_coverage(coverage, {"D": 5, "O": 7})
    received = []
    prompts, seeds = [[1, 4, 8], [1, 9, 4, 8, 10]], [5, 6]
    futures = _model.generate_many(model, prompts, seeds, config, seconds, stops,
                                   scope=(coverage, tokens, lambda rows, batch: received.append((rows, batch))))
    assert futures == _model.generate_many(model, prompts, seeds, config, seconds, stops)  # draws unchanged
    reasons = set()
    for rows, batch in received:
        for r, (i, j) in enumerate(rows):
            future, reason = futures[i][j]
            reasons.add(reason)
            ids = torch.tensor([prompts[i] + future])
            with torch.no_grad():
                logits = model(input_ids=ids).logits[0, len(prompts[i]) - 1 : -1].float() / config.temperature
            p = torch.softmax(logits, -1).double().numpy()
            probabilities = np.stack([p[:, 5], p[:, 5] + p[:, 7]], axis=1)
            hours = np.concatenate(([0.0], np.cumsum(seconds[future])[:-1])) / 3600.0
            covered = math.inf if reason == "death" else float(np.sum(seconds[future]) / 3600.0)
            expected = summarize_trajectory(coverage, event_probabilities=probabilities,
                                            event_hits=tokens.sampled_events(future), step_hours=hours,
                                            covered_hours=covered)
            got = batch.summary(r)
            np.testing.assert_allclose(got.cumulative, expected.cumulative, rtol=2e-3, atol=1e-5)
            assert got.first_hit_step.tolist() == expected.first_hit_step.tolist()
            assert got.boundary_step.tolist() == expected.boundary_step.tolist()
            assert got.covered_hours == expected.covered_hours
    assert sum(len(rows) for rows, _ in received) == 32 and {"death", "horizon"} <= reasons


def test_scope_predictions_on_an_mc_pretrained_model(signal_run, tmp_path):
    """SCOPE on the shared signal run's pretrained model (fitted with the MC defaults): only inference settings
    differ, so the fitted model is accepted. SCOPE and MC estimate the same probability from the same futures. The
    coverage comes from the task files given to infer_trajectories, as MEDS-DEV's model.yaml passes them."""
    config = dataclasses.replace(TEST_CONFIG, n_samples=32, zero_shot_estimator="scope")
    artifacts, inputs = signal_run.artifacts, signal_run.inputs
    common = {"seed": 0, "config_file": str(config.save(tmp_path / "config.json"))}
    repository = create_repository()
    repository.run("infer_trajectories", {
        "input_data_dir": str(artifacts["preprocess_data"]), "input_pretrained_algorithm_dir": str(artifacts["pretrain"]),
        "external_index_dir": str(inputs["external_index_dir"]), "splits": ["held_out"],
        "external_task_criteria_file": str(TASK_FILE), "external_predicates_file": str(PREDICATES_FILE),
        "output_trajectories_dir": str(tmp_path / "trajectories"), **common,
    }, profile="zero_shot_materialized")
    assert json.loads((tmp_path / "trajectories" / "payload.json").read_text())["scope"]["source"] == "task"
    repository.run("predict_zero_shot_materialized", {
        "input_data_dir": str(artifacts["preprocess_data"]), "input_trajectories_dir": str(tmp_path / "trajectories"),
        "external_meds_dir": str(inputs["external_meds_dir"]), "external_index_dir": str(inputs["external_index_dir"]),
        "splits": ["held_out"], "external_task_criteria_file": str(TASK_FILE),
        "external_predicates_file": str(PREDICATES_FILE), "output_predictions_dir": str(tmp_path / "predictions"),
        "external_evaluation_labels_dir": str(inputs["external_evaluation_labels_dir"]), **common,
    }, profile="zero_shot_materialized")
    estimates = pl.read_ipc(tmp_path / "predictions" / "scope_estimates.arrow")
    predictions = pl.read_parquet(tmp_path / "predictions" / "predictions.parquet")
    assert predictions.height == estimates.height > 0
    scored = estimates.drop_nulls("scope_probability")
    assert scored.height > 0 and scored["scope_probability"].is_between(0, 1).all()
    # Same target on the same accepted futures: the two estimates agree on average.
    assert abs(scored["scope_probability"].mean() - scored["mc_probability"].mean()) < 0.1
    # SCOPE's point: a lower per-future variance than the 0/1 outcomes' p(1 - p) on the same futures.
    bernoulli = (scored["mc_probability"] * (1 - scored["mc_probability"])).mean()
    assert scored["scope_variance"].mean() < bernoulli
    print(f"SCOPE: {scored.height}/{estimates.height} keys; mean probability SCOPE "
          f"{scored['scope_probability'].mean():.4f} vs MC {scored['mc_probability'].mean():.4f}; mean per-future "
          f"variance SCOPE {scored['scope_variance'].mean():.4f} vs MC {bernoulli:.4f}")
    query = json.loads((tmp_path / "predictions" / "scope_query.json").read_text())
    assert query["scope_query"]["start_hours"] == 24.0
    ledger = (tmp_path / "predictions" / "relaxations.yaml").read_text()
    assert "scope_estimator" in ledger and "future_criteria_conditioning" in ledger
