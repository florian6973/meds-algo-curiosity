"""The scaling interface (meds_algorithm.scaling): parameter and FLOP counts, sizing, and budget runs."""

import dataclasses
import json
import math

import numpy as np
import pytest
from meds_algorithm.conformance.scaling import assert_scaling_interface, assert_training_curve
from meds_algorithm.scaling import RUN_FILE, budget_steps, read_training_curve

from curiosity_meds import CuriosityConfig, _model
from curiosity_meds.curiosity_meds import create_repository

from .e2e import build_fixture

TINY = dict(capacity=1 / 12, num_layers=1, batch_size=2, sequences_per_step=4, context_length=16,
            extended_context_length=32, extension_warmup_epochs=0.0, extension_epochs=1.0, max_new_tokens=4,
            max_epochs=2, device="cpu")


@pytest.mark.parametrize("overrides", [
    {},  # Curiosity-S
    {"capacity": 2.0, "num_layers": 3},
    {"size": "large", "num_layers": 2},
    {"capacity": 1 / 12, "num_layers": 1, "mlp_ratio": 2},
])
def test_n_params_counts_the_instantiated_qwen2_model_without_its_embedding(overrides):
    config = CuriosityConfig(**overrides)
    model = _model.build_model(config, 7105, 0)
    embedding = model.get_input_embeddings().weight
    assert embedding.shape == (7105, config.hidden_size) and model.lm_head.weight is embedding  # tied
    assert config.n_params() == sum(p.numel() for p in model.parameters()) - embedding.numel()


def test_curiosity_s_flops_count_the_output_projection():
    config = CuriosityConfig(vocabulary_size=7105)
    h, layers, context = 768, 6, 8192
    assert config.n_params() + 7105 * h == pytest.approx(62e6, rel=0.02)  # the paper counts the embedding
    # 6 FLOPs per matrix weight, the tied output projection included; attention adds 12 x layers x context x width.
    attention = 3 * 4 * layers * context * h
    assert config.train_flops_per_token() - attention == pytest.approx(6 * (config.n_params() + 7105 * h), rel=0.01)
    # At small widths the output projection is most of the compute: why the FLOPs need the vocabulary.
    small = CuriosityConfig(vocabulary_size=7105, reference_heads=2, num_layers=2)
    head = 6 * 7105 * small.hidden_size
    assert head / small.train_flops_per_token(1) > 0.6
    assert config.train_flops_per_token(2 * context) - config.train_flops_per_token() == attention


def test_flops_take_the_vocabulary_from_the_prepared_data(tmp_path):
    assert CuriosityConfig().n_params() > 0  # no dataset dependence
    with pytest.raises(ValueError, match="with_data"):
        CuriosityConfig().train_flops_per_token()
    with pytest.raises(ValueError, match="vocabulary_size"):
        CuriosityConfig(vocabulary_size=0)
    (tmp_path / "vocabulary.json").write_text(json.dumps({"tokens": [f"t{i}" for i in range(321)], "quantiles": {}}))
    config = CuriosityConfig().with_data(tmp_path)
    assert config.vocabulary_size == 321 and config == CuriosityConfig(vocabulary_size=321)


def test_shape_labels_and_sizing_follow_heads_of_head_dim():
    config = CuriosityConfig(vocabulary_size=7105)
    assert config.shape == (768, 6)
    wider = config.with_shape(1024, 8)
    assert (wider.num_heads, wider.layers, wider.capacity) == (16, 8, 1.0) and wider.shape == (1024, 8)
    with pytest.raises(ValueError, match="multiple of head_dim"):
        config.with_shape(1000, 8)
    for target in (1e6, 1e7, 1e8, 1e9):
        sized = config.config_for_params(target)
        assert abs(math.log(sized.n_params() / target)) < math.log(2), (target, sized.shape)
        hidden, layers = sized.shape
        assert hidden % 64 == 0 and layers == min(48, max(2, round(hidden / 64)))
    deep = config.config_for_params(1e8, aspect=32, max_layers=12)
    assert deep.layers <= 12
    with pytest.raises(TypeError):
        config.config_for_params(1e8, depth=4)


def test_scaling_interface_conformance(tmp_path):
    assert_scaling_interface(CuriosityConfig(vocabulary_size=7105), tmp_path)
    assert_scaling_interface(CuriosityConfig(vocabulary_size=200, **TINY), tmp_path)


def test_budget_mode_skips_stage_2_and_only_has_cosine():
    config = CuriosityConfig(train_flops_budget=1e17)
    assert config.budget_mode and config.resolved_schedule == "cosine" and not config.anytime
    assert not config.runs_stage_2 and config.generation_context == config.context_length == 8192
    assert CuriosityConfig().runs_stage_2 and CuriosityConfig().generation_context == 16384
    with pytest.raises(ValueError, match="schedule"):
        CuriosityConfig(train_flops_budget=1e17, schedule="inv_sqrt")


def test_budget_run_trains_to_its_flops_with_a_cosine_to_the_end(monkeypatch):
    rates, lengths = [], set()
    real_step, real_loss = _model.torch.optim.AdamW.step, _model._loss

    def step(self, *args, **kwargs):
        rates.append(self.param_groups[0]["lr"])
        return real_step(self, *args, **kwargs)

    def loss(model, batch, pad_id, device):
        lengths.add(batch.shape[1])
        return real_loss(model, batch, pad_id, device)

    monkeypatch.setattr(_model.torch.optim.AdamW, "step", step)
    monkeypatch.setattr(_model, "_loss", loss)
    train = [np.arange(1, 31) % 9 + 1 for _ in range(4)]  # 8 windows of 16: two optimizer steps a pass
    tuning = train[:2]
    probe = CuriosityConfig(vocabulary_size=10, **TINY)
    flops_per_step = probe.train_flops_per_token() * 4 * 16
    budget = 7 * flops_per_step  # 7 steps: passes run back to back, with stage 2 configured but skipped
    config = dataclasses.replace(probe, vocabulary_size=None, train_flops_budget=budget, budget_evaluations=3,
                                 learning_rate=1e-3, warmup_fraction=0.0, final_lr_ratio=0.1)
    model, summary, curve = _model.pretrain_budget(train, tuning, config, 10, 0, seed=0)
    assert summary["optimizer_steps"] == budget_steps(budget, flops_per_step) == 7 == len(rates)
    assert summary["budget"]["passes_started"] == 4 and lengths == {16}  # no stage 2 at 32 tokens
    # Cosine over exactly the 7 steps: the last step runs at schedule(6), the decay ends right after it.
    assert rates[0] == pytest.approx(1e-3)
    assert rates[-1] == pytest.approx(1e-3 * (0.1 + 0.45 * (1 + math.cos(math.pi * 6 / 7))))
    assert [p["step"] for p in curve.points] == [2, 5, 7]  # evenly spaced for a cosine schedule
    assert curve.points[-1]["flops"] == pytest.approx(budget)
    assert summary["parameters"] == curve.config.n_params() + 10 * 64 == sum(p.numel() for p in model.parameters())
    with pytest.raises(ValueError, match="tuning"):
        _model.pretrain_budget(train, [], config, 10, 0, seed=0)


def test_budget_runs_warn_when_whole_steps_miss_the_budget(caplog):
    train = [np.arange(1, 31) % 9 + 1 for _ in range(4)]
    probe = CuriosityConfig(vocabulary_size=10, **TINY)
    flops_per_step = probe.train_flops_per_token() * 4 * 16
    config = dataclasses.replace(probe, vocabulary_size=None, train_flops_budget=1.4 * flops_per_step,
                                 budget_evaluations=1)
    with caplog.at_level("WARNING", logger="curiosity_meds"):
        _, summary, _ = _model.pretrain_budget(train, train[:2], config, 10, 0, seed=0)
    assert summary["optimizer_steps"] == 1 and "71.4% of train_flops_budget" in caplog.text


def test_pretrain_step_writes_the_scaling_run(tmp_path):
    """The real step through the core runner: a budget config writes scaling/run.json that scale-ladder reads."""
    fixture, _ = build_fixture(tmp_path / "fixture", seed=0, sizes=(60, 20, 10))
    config = CuriosityConfig(**{**TINY, "context_length": 32, "extended_context_length": 64}, learning_rate=3e-3,
                             min_bucket_observations=20, train_flops_budget=5e9, budget_evaluations=4)
    common = {"seed": 0, "config_file": str(config.save(tmp_path / "config.json"))}
    repository = create_repository()
    repository.run("preprocess_data", {"external_meds_dir": str(fixture), "output_data_dir": str(tmp_path / "data"),
                                       **common}, profile="zero_shot_materialized")
    repository.run("pretrain", {"input_data_dir": str(tmp_path / "data"),
                                "output_pretrained_algorithm_dir": str(tmp_path / "pretrained"), **common},
                   profile="zero_shot_materialized")
    run = assert_training_curve(tmp_path / "pretrained")
    vocabulary = json.loads((tmp_path / "data" / "vocabulary.json").read_text())
    assert run["config"]["vocabulary_size"] == len(vocabulary["tokens"])
    assert CuriosityConfig.from_dict(run["config"]) == config.with_data(tmp_path / "data")
    assert run["stages"] == [{"hidden": 64, "layers": 1, "seq_len": 32, "flops_frac": 1.0}]
    assert run["options"] == {"schedule": "cosine"} and run["budget"] == 5e9 and not run["anytime"]
    assert len(run["curve"]) == 4 and read_training_curve(tmp_path / "pretrained" / RUN_FILE) == run
    payload = json.loads((tmp_path / "pretrained" / "payload.json").read_text())
    assert payload["training"]["budget"]["schedule"] == "cosine"
