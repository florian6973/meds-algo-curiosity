"""The optional SGLang generation backend (``generation_backend="sglang"``).

SGLang needs CUDA and is not installed with this package, so the driver is tested against stand-ins for its offline
engine that speak its interface (token ids and sampling-parameter dicts in, ``output_ids`` and ``finish_reason`` out):
a scripted engine for the attempt/horizon/stop logic and a seeded sampler over the real Qwen2 model for distributional
agreement with the "hf" loop. ``test_real_sglang_matches_hf`` runs the real engine where SGLang and a GPU are present.
"""

import dataclasses
import importlib.util
import json
import math
from collections import Counter

import numpy as np
import polars as pl
import pytest
import torch

from curiosity_meds import CuriosityConfig
from curiosity_meds import _model, _sglang

from .e2e import TEST_CONFIG, run_e2e


class _ScriptEngine:
    """Emits ``pattern`` cyclically from each request's first new token, honoring ``max_new_tokens`` and
    ``stop_token_ids`` as SGLang does; ``trim`` drops the matched stop token from ``output_ids``. With ``context``, a
    request whose prompt + ``max_new_tokens`` reaches it is rejected, as SGLang 0.5.9 does."""

    def __init__(self, pattern, trim=False, finish=None, context=None):
        self.pattern, self.trim, self.finish, self.context, self.calls = pattern, trim, finish, context, []

    def generate(self, input_ids, sampling_params):
        self.calls.append((input_ids, sampling_params))
        for ids, params in zip(input_ids, sampling_params):
            if self.context is not None and len(ids) + params["max_new_tokens"] >= self.context:
                raise ValueError("Requested token count exceeds the model's maximum context length")
        outputs = []
        for params in sampling_params:
            stops, new = set(params["stop_token_ids"] or ()), []
            finish = {"type": "length", "length": params["max_new_tokens"]}
            for k in range(params["max_new_tokens"]):
                new.append(self.pattern[k % len(self.pattern)])
                if new[-1] in stops:
                    finish = {"type": "stop", "matched": new[-1]}
                    if self.trim:
                        new.pop()
                    break
            outputs.append({"output_ids": new, "meta_info": {"finish_reason": self.finish or finish}})
        return outputs


class _ModelEngine:
    """Ancestral sampling from a Hugging Face model with a generator seeded by each request's ``sampling_seed``."""

    def __init__(self, model, trim=False):
        self.model, self.trim, self.requests = model, trim, 0

    @torch.no_grad()
    def generate(self, input_ids, sampling_params):
        outputs = []
        for ids, params in zip(input_ids, sampling_params):
            self.requests += 1
            assert params["top_k"] == -1 and params["top_p"] == 1.0 and params["min_p"] == 0.0
            generator = torch.Generator().manual_seed(params["sampling_seed"])
            stops, new = set(params["stop_token_ids"] or ()), []
            finish = {"type": "length", "length": params["max_new_tokens"]}
            output = self.model(input_ids=torch.tensor([ids]), use_cache=True)
            for _ in range(params["max_new_tokens"]):
                probs = torch.softmax(output.logits[0, -1].float() / params["temperature"], dim=-1)
                token = int(torch.multinomial(probs, 1, generator=generator))
                new.append(token)
                if token in stops:
                    finish = {"type": "stop", "matched": token}
                    if self.trim:
                        new.pop()
                    break
                output = self.model(input_ids=torch.tensor([[token]]), past_key_values=output.past_key_values,
                                    use_cache=True)
            outputs.append({"output_ids": new, "meta_info": {"finish_reason": finish}})
        return outputs


def _config(**changes):
    settings = dict(capacity=1 / 12, num_layers=1, context_length=64, extension_warmup_epochs=0, extension_epochs=0,
                    max_new_tokens=6, max_attempts=3, n_samples=4, horizon_days=0.5, device="auto",
                    generation_backend="sglang")
    return CuriosityConfig(**{**settings, **changes})


def test_sglang_settings_are_validated_and_serialized(tmp_path):
    config = _config(sglang_mem_fraction_static=0.3, sglang_attention_backend="triton", sglang_deterministic=False)
    assert CuriosityConfig.load(config.save(tmp_path / "config.json")) == config
    with pytest.raises(ValueError, match="generation_backend must be"):
        _config(generation_backend="vllm")
    with pytest.raises(ValueError, match="needs CUDA"):
        _config(device="cpu")
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        _config(sglang_mem_fraction_static=1.5)
    for setting in ({"sglang_mem_fraction_static": 0.3}, {"sglang_attention_backend": "triton"},
                    {"sglang_deterministic": False}):
        with pytest.raises(ValueError, match="generation_backend=sglang only"):
            _config(generation_backend="hf", device="cpu", **setting)
    assert CuriosityConfig().generation_backend == "hf"
    # Generation settings never invalidate a stage-1 checkpoint.
    assert {"generation_backend", "sglang_deterministic", "sglang_mem_fraction_static",
            "sglang_attention_backend"} <= _model._NOT_STAGE_1


@pytest.mark.parametrize("trim", [False, True])
def test_attempts_reprompt_with_the_window_and_cut_at_the_horizon(trim):
    config = _config(max_new_tokens=4, max_attempts=3, n_samples=2, horizon_days=2.5 / 24)
    seconds = np.zeros(8)
    seconds[2] = 3600.0  # an hour a token: the third such token passes the 2.5-hour horizon
    prompt = list(range(1, 8)) * 9  # 63 tokens > the 59-token window (64 - 4 new tokens - 1, as SGLang requires)
    engine = _ScriptEngine([1, 2], trim=trim, context=config.generation_context)
    (futures,) = _sglang.generate_many(engine, [prompt], [7], config, seconds, {5: "death"})
    assert futures == [([1, 2, 1, 2, 1, 2], "horizon")] * 2  # cut inside the second attempt, after the crossing token
    assert len(engine.calls) == 2
    (first, params), (second, _) = engine.calls
    assert config.generation_context == 64
    assert first == [prompt[-59:]] * 2 and second == [(prompt[-59:] + [1, 2, 1, 2])[-59:]] * 2
    assert all(len(ids) == 59 for ids in second)
    assert params[0] == {"max_new_tokens": 4, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
                         "stop_token_ids": [5], "sampling_seed": _sglang.future_seed(7, 0, 0)}


@pytest.mark.parametrize("trim", [False, True])
def test_stop_tokens_end_futures_before_the_horizon_and_budgets_run_out(trim):
    config = _config(max_new_tokens=3, max_attempts=2, n_samples=1, horizon_days=1.0)
    seconds = np.zeros(8)
    seconds[5] = 2 * 86400.0  # a stop token that also passes the horizon: the stop token wins, as in the "hf" loop
    (death,), = _sglang.generate_many(_ScriptEngine([1, 1, 5], trim=trim), [[1]], [0], config, seconds,
                                      {5: "death", 6: "end_of_record"})
    assert death == ([1, 1, 5], "death")
    (budget,), = _sglang.generate_many(_ScriptEngine([1], trim=trim), [[1]], [0], config, seconds, {5: "death"})
    assert budget == ([1] * 6, "token_budget")
    (record,), = _sglang.generate_many(_ScriptEngine([1, 6], trim=trim), [[1]], [0], config, seconds,
                                       {5: "death", 6: "end_of_record"})
    assert record == ([1, 6], "end_of_record")


def test_engine_failures_are_reported():
    config = _config(n_samples=1)
    with pytest.raises(RuntimeError, match="did not finish"):
        _sglang.generate_many(_ScriptEngine([1], finish={"type": "abort", "message": "out of memory"}), [[1]], [0],
                              config, np.zeros(4), {})
    with pytest.raises(RuntimeError, match="not a stop token"):
        _sglang.generate_many(_ScriptEngine([1], finish={"type": "stop", "matched": "</s>"}), [[1]], [0], config,
                              np.zeros(4), {})


def test_seeds_are_per_key_future_and_attempt_and_futures_do_not_depend_on_batching():
    seeds = {_sglang.future_seed(s, j, a) for s in (0, 2**63 - 1) for j in range(10) for a in range(5)}
    assert len(seeds) == 100 and all(0 <= s < 2**63 for s in seeds)
    config = _config()
    _model._seeded(0)
    model = _model.build_model(config, 12, 0).eval()
    seconds = np.full(12, 7200.0)
    seconds[[0, 5]] = 0.0
    prompts = [[1 + (i * 7) % 11 for i in range(length)] for length in (30, 13, 22, 61)]
    keys = [11, 2**40 + 3, 7, 2**62 + 5]
    reference = _sglang.generate_many(_ModelEngine(model), prompts, keys, config, seconds, {5: "death"})
    for group in (1, 3, 7):
        regrouped = dataclasses.replace(config, generation_batch_size=group)
        done = []
        assert _sglang.generate_many(_ModelEngine(model, trim=True), prompts, keys, regrouped, seconds, {5: "death"},
                                     lambda finished, total: done.append((finished, total))) == reference
        assert done[-1] == (4, 4) and [f for f, _ in done] == sorted(f for f, _ in done)
    assert _sglang.generate_many(_ModelEngine(model), prompts, [k + 1 for k in keys], config, seconds,
                                 {5: "death"}) != reference


def _agree(hf, sglang, n):
    """Stop-reason frequencies and mean future length agree within 4.5 standard errors."""
    reasons = Counter(r for futures in hf for _, r in futures), Counter(r for futures in sglang for _, r in futures)
    for reason in set(reasons[0]) | set(reasons[1]):
        p, q = reasons[0][reason] / n, reasons[1][reason] / n
        pooled = (p + q) / 2
        assert abs(p - q) <= 4.5 * math.sqrt(max(pooled * (1 - pooled), 1 / n) * 2 / n), (reason, reasons)
    lengths = [np.array([len(t) for futures in run for t, _ in futures], dtype=float) for run in (hf, sglang)]
    spread = math.sqrt((lengths[0].var() + lengths[1].var()) / n)
    assert abs(lengths[0].mean() - lengths[1].mean()) <= 4.5 * max(spread, 1e-9), [x.mean() for x in lengths]
    return reasons


def test_futures_follow_the_hf_distribution():
    """Same model, same procedure, other draws: stop reasons and lengths agree statistically (attempts re-prompt,
    the 61-token prompt is left-truncated, the horizon is passed in the second attempt)."""
    n_samples = 150
    config = _config(n_samples=n_samples)
    _model._seeded(1)
    model = _model.build_model(config, 12, 0).eval()
    seconds = np.full(12, 7200.0)
    seconds[[0, 5]] = 0.0
    prompts = [[1 + (i * 7) % 11 for i in range(length)] for length in (30, 61)]
    hf_config = dataclasses.replace(config, generation_backend="hf", device="cpu")
    hf = _model.generate_many(model, prompts, [3, 4], hf_config, seconds, {5: "death"})
    sglang = _sglang.generate_many(_ModelEngine(model), prompts, [3, 4], config, seconds, {5: "death"})
    reasons = _agree(hf, sglang, len(prompts) * n_samples)
    assert {"death", "horizon"} <= set(reasons[1])


def test_lifecycle_runs_on_the_sglang_engine(signal_run, tmp_path, monkeypatch):
    """The real profile with generation_backend=sglang (core requires one configuration for every step), on a
    stand-in engine over the fitted model: the engine is opened on the saved model and shut down, every requested key
    gets all its futures and a prediction, and the payload records the backend."""
    from transformers import Qwen2ForCausalLM

    opened = []

    class Engine(_ModelEngine):
        def shutdown(self):
            opened.append("shutdown")

    def open_engine(directory, config, seed):
        opened.append((directory.name, config.generation_backend, seed))
        return Engine(Qwen2ForCausalLM.from_pretrained(directory).eval())

    monkeypatch.setattr(_sglang, "open_engine", open_engine)
    monkeypatch.setattr(_sglang, "version", lambda: "test")
    run = run_e2e(tmp_path, profile="zero_shot_materialized",
                  config=dataclasses.replace(TEST_CONFIG, device="auto", generation_backend="sglang"))
    assert opened == [("model", "sglang", run.inputs["seed"]), "shutdown"]
    trajectories = run.artifacts["infer_trajectories"]
    payload = json.loads((trajectories / "payload.json").read_text())
    assert payload["backend"] == {"name": "sglang", "version": "test", "deterministic": True,
                                  "mem_fraction_static": None, "attention_backend": None}
    keys = ["subject_id", "prediction_time"]
    samples = pl.read_parquet(trajectories / "samples.parquet")
    reference = pl.read_parquet(signal_run.artifacts["infer_trajectories"] / "samples.parquet")
    assert samples.select(*keys, "sample").sort(pl.all()).equals(reference.select(*keys, "sample").sort(pl.all()))
    assert set(samples["stop_reason"]) <= {"death", "end_of_record", "horizon", "token_budget"}
    events = pl.read_parquet(trajectories / "events.parquet")
    assert (events["time"] > events["prediction_time"]).all()
    predictions = pl.read_parquet(run.artifacts["predict_zero_shot_materialized"] / "predictions.parquet")
    requested = pl.read_parquet(run.labels_dir / "held_out.parquet").select(keys)
    assert predictions.select(keys).sort(keys).equals(requested.sort(keys))


@pytest.mark.skipif(importlib.util.find_spec("sglang") is None or not torch.cuda.is_available(),
                    reason="needs SGLang and a CUDA GPU (README 'SGLang backend')")
def test_real_sglang_matches_hf(tmp_path):
    n_samples = 200
    config = _config(n_samples=n_samples, sglang_attention_backend="triton")
    _model._seeded(1)
    model = _model.build_model(config, 12, 0).eval()
    model.save_pretrained(tmp_path / "model")
    seconds = np.full(12, 7200.0)
    seconds[[0, 5]] = 0.0
    prompts = [[1 + (i * 7) % 11 for i in range(length)] for length in (30, 61)]
    engine = _sglang.open_engine(tmp_path / "model", config, 0)
    try:
        sglang = _sglang.generate_many(engine, prompts, [3, 4], config, seconds, {5: "death"})
        assert _sglang.generate_many(engine, prompts, [3, 4], dataclasses.replace(config, generation_batch_size=7),
                                     seconds, {5: "death"}) == sglang  # deterministic inference
    finally:
        engine.shutdown()
    hf = _model.generate_many(_model.load_model(tmp_path / "model", config), prompts, [3, 4],
                              dataclasses.replace(config, generation_backend="hf", sglang_attention_backend=None),
                              seconds, {5: "death"})
    _agree(hf, sglang, len(prompts) * n_samples)


def test_chunks_stop_a_future_at_its_horizon_with_the_same_context():
    """Chunked calls check the horizon between chunks (fewer tokens generated past it) and see the context one call
    per attempt sees: the attempt's starting window plus what the attempt has generated so far."""
    seconds = np.zeros(8)
    seconds[2] = 3600.0  # an hour a token: the fifth passes the 4.5-hour horizon
    prompt = list(range(1, 8)) * 9
    whole = _config(max_new_tokens=8, max_attempts=2, n_samples=1, horizon_days=4.5 / 24, generation_chunk_tokens=None)
    chunked = dataclasses.replace(whole, generation_chunk_tokens=3)
    one, three = _ScriptEngine([2], context=64), _ScriptEngine([2], context=64)
    ((a,),) = _sglang.generate_many(one, [prompt], [7], whole, seconds, {5: "death"})
    ((b,),) = _sglang.generate_many(three, [prompt], [7], chunked, seconds, {5: "death"})
    assert a == b == ([2] * 5, "horizon")
    assert [p["max_new_tokens"] for _, ps in one.calls for p in ps] == [8]  # 8 generated, 3 of them past the horizon
    assert [p["max_new_tokens"] for _, ps in three.calls for p in ps] == [3, 3]  # stopped after the second chunk
    window = 64 - 8 - 1
    (first, p0), (second, p1) = three.calls
    assert first == [prompt[-window:]] and second == [prompt[-window:] + [2, 2, 2]]
    assert p0[0]["sampling_seed"] == _sglang.future_seed(7, 0, 0)
    assert p1[0]["sampling_seed"] == _sglang.future_seed(7, 0, "0.1")


def test_chunks_spend_the_same_budget_and_restart_the_window_each_attempt():
    config = _config(max_new_tokens=4, max_attempts=2, n_samples=1, horizon_days=10.0, generation_chunk_tokens=3)
    engine = _ScriptEngine([1], context=config.generation_context)
    ((future,),) = _sglang.generate_many(engine, [[9] * 70], [0], config, np.zeros(10), {5: "death"})
    assert future == ([1] * 8, "token_budget")
    assert [p["max_new_tokens"] for _, ps in engine.calls for p in ps] == [3, 1, 3, 1]
    window = config.generation_context - 4 - 1
    assert engine.calls[2][0] == [([9] * 70 + [1] * 4)[-window:]]
    with pytest.raises(ValueError, match="generation_chunk_tokens"):
        _config(generation_chunk_tokens=0)
