"""Pretraining killed mid-run (e.g. at a SLURM time limit) resumes from its last saved epoch, with the same result as
an uninterrupted run: stage 1 per epoch, stage 2 per pass, by default next to the prepared data."""

import os
import shutil
import signal

import numpy as np
import pytest
import torch

from curiosity_meds import __main__ as cli
from curiosity_meds import _model
from curiosity_meds.curiosity_meds import CHECKPOINT_DIR_NAME, create_repository

from .test_curiosity import _tiny

TRAIN = [np.arange(1, 31 + i) % 9 + 1 for i in range(6)]
TUNING = [np.arange(2, 20) % 9 + 1 for _ in range(2)]
PROFILE = "zero_shot_materialized"


class Killed(BaseException):
    """Stands in for the end of the process (as SIGKILL or a SIGTERM turned into SystemExit)."""


def _kill_after(monkeypatch, stage: int, count: int):
    """Let the ``count``-th checkpoint of ``stage`` be written, then end the run."""
    real, seen = _model._save, []

    def save(path, state):
        real(path, state)
        if path.name.startswith(f"stage{stage}-") and not state.get("finished"):
            seen.append(path)
            if len(seen) == count:
                raise Killed

    monkeypatch.setattr(_model, "_save", save)


def _same_weights(a, b) -> bool:
    first, second = a.state_dict(), b.state_dict()
    return first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


def _config(directory, **overrides):
    # Dropout on, so the torch random state must be restored too; no early stop within 5 epochs.
    values = {"max_epochs": 5, "early_stopping_patience": 10, "dropout": 0.1, "learning_rate": 3e-3, "checkpoint_dir": directory}
    return _tiny(**{**values, **overrides})


@pytest.mark.parametrize("killed_after", [1, 3])
def test_stage_1_resumes_after_its_last_epoch_with_the_uninterrupted_result(tmp_path, monkeypatch, caplog, killed_after):
    reference_model, reference = _model.pretrain(TRAIN, TUNING, _config(tmp_path / "reference"), 10, 0, seed=3)
    directory = tmp_path / "killed"
    with monkeypatch.context() as patch:
        _kill_after(patch, stage=1, count=killed_after)
        with pytest.raises(Killed):
            _model.pretrain(TRAIN, TUNING, _config(directory), 10, 0, seed=3)
    path = next(directory.glob("stage1-*.pt"))
    saved = torch.load(path, weights_only=False)
    assert saved["finished"] is False and saved["next_epoch"] == killed_after and len(saved["history"]) == killed_after
    with caplog.at_level("INFO", logger="curiosity_meds._model"):
        model, summary = _model.pretrain(TRAIN, TUNING, _config(directory), 10, 0, seed=3)
    assert f"stage 1: resuming from checkpoint {path} after epoch {killed_after}/5" in caplog.text
    assert f"stage 1 epoch {killed_after}/5: train loss" not in caplog.text
    assert f"stage 1 epoch {killed_after + 1}/5: train loss" in caplog.text
    assert summary["stage1_checkpoint"]["resumed_after_epoch"] == killed_after
    assert summary["history"] == reference["history"] and summary["optimizer_steps"] == reference["optimizer_steps"]
    assert summary["best_tuning_loss"] == reference["best_tuning_loss"]
    assert summary["extension"] == reference["extension"]
    assert _same_weights(model, reference_model)  # bitwise on CPU
    # The checkpoint is now a finished stage 1, as an uninterrupted run leaves it.
    finished = torch.load(next(directory.glob("stage1-*.pt")), weights_only=False)
    assert finished["finished"] is True and "best_state" not in finished


def test_resumed_early_stopping_keeps_the_best_epoch(tmp_path, monkeypatch):
    # A high learning rate and a patience of 1: stage 1 stops early, and the kept epoch is not the last one.
    config = {"learning_rate": 0.3, "early_stopping_patience": 1, "max_epochs": 8}
    reference_model, reference = _model.pretrain(TRAIN, TUNING, _config(tmp_path / "reference", **config), 10, 0, seed=1)
    epochs = len(reference["history"])
    best = min(h["tuning_loss"] for h in reference["history"])
    assert epochs < 8 and reference["history"][-1]["tuning_loss"] > best, reference["history"]
    directory = tmp_path / "killed"
    with monkeypatch.context() as patch:
        _kill_after(patch, stage=1, count=epochs - 1)  # after the last epoch saved as unfinished
        with pytest.raises(Killed):
            _model.pretrain(TRAIN, TUNING, _config(directory, **config), 10, 0, seed=1)
    model, summary = _model.pretrain(TRAIN, TUNING, _config(directory, **config), 10, 0, seed=1)
    assert summary["history"] == reference["history"] and summary["best_tuning_loss"] == best
    assert _same_weights(model, reference_model)


def test_stage_2_resumes_after_its_last_pass(tmp_path, monkeypatch, caplog):
    config = {"max_epochs": 2, "extension_epochs": 3.0}
    reference_model, reference = _model.pretrain(TRAIN, TUNING, _config(tmp_path / "reference", **config), 10, 0, seed=0)
    assert not list((tmp_path / "reference").glob("stage2-*"))  # deleted once stage 2 is done
    directory = tmp_path / "killed"
    with monkeypatch.context() as patch:
        _kill_after(patch, stage=2, count=2)
        with pytest.raises(Killed):
            _model.pretrain(TRAIN, TUNING, _config(directory, **config), 10, 0, seed=0)
    assert len(list(directory.glob("stage2-*.pt"))) == 1
    with caplog.at_level("INFO", logger="curiosity_meds._model"):
        model, summary = _model.pretrain(TRAIN, TUNING, _config(directory, **config), 10, 0, seed=0)
    assert "stage 1: reusing checkpoint" in caplog.text and "stage 2: resuming from checkpoint" in caplog.text
    assert "after pass 2" in caplog.text
    assert summary["extension"] == reference["extension"] and _same_weights(model, reference_model)
    assert not list(directory.glob("stage2-*")) and not list(directory.glob("*.partial"))
    # Another stage 2 does not take over this one's state.
    with monkeypatch.context() as patch:
        _kill_after(patch, stage=2, count=1)
        with pytest.raises(Killed):
            _model.pretrain(TRAIN, TUNING, _config(directory, **config), 10, 0, seed=0)
    caplog.clear()
    with caplog.at_level("INFO", logger="curiosity_meds._model"):
        _model.pretrain(TRAIN, TUNING, _config(directory, max_epochs=2, extension_epochs=2.0), 10, 0, seed=0)
    assert "stage 2: resuming" not in caplog.text


def test_finished_stage_1_is_skipped(tmp_path, monkeypatch, caplog):
    _, first = _model.pretrain(TRAIN, TUNING, _config(tmp_path), 10, 0, seed=0)
    calls = []
    monkeypatch.setattr(_model, "_accumulate", lambda *a, **k: calls.append(a[1].shape) or [0.0])
    with caplog.at_level("INFO", logger="curiosity_meds._model"):
        _, again = _model.pretrain(TRAIN, TUNING, _config(tmp_path, extension_epochs=0.0), 10, 0, seed=0)
    assert "stage 1: reusing checkpoint" in caplog.text and "stage 1 epoch" not in caplog.text
    assert calls == [] and again["history"] == first["history"] and again["stage1_checkpoint"]["reused"] is True


def test_unfinished_checkpoint_of_another_stage_1_is_not_resumed(tmp_path, monkeypatch, caplog):
    with monkeypatch.context() as patch:
        _kill_after(patch, stage=1, count=2)
        with pytest.raises(Killed):
            _model.pretrain(TRAIN, TUNING, _config(tmp_path), 10, 0, seed=0)
    for config, seed, train in ((_config(tmp_path, learning_rate=1e-3), 0, TRAIN), (_config(tmp_path), 1, TRAIN),
                                (_config(tmp_path), 0, TRAIN[:5]), (_config(tmp_path, max_epochs=6), 0, TRAIN)):
        caplog.clear()
        with caplog.at_level("INFO", logger="curiosity_meds._model"):
            _, summary = _model.pretrain(train, TUNING, config, 10, 0, seed=seed)
        assert "resuming" not in caplog.text and "reusing" not in caplog.text
        assert summary["stage1_checkpoint"]["resumed_after_epoch"] is None
        assert summary["stage1_checkpoint"]["reused"] is False and summary["history"][0]["epoch"] == 0


# ---- through the repository: default location, core's staging and do_overwrite -------------------------------


def _pretrain(data, output, config_file, seed, overwrite=False):
    arguments = {"input_data_dir": str(data), "output_pretrained_algorithm_dir": str(output),
                 "config_file": str(config_file), "seed": seed}
    if overwrite:
        arguments["do_overwrite"] = True
    return create_repository().run("pretrain", arguments, profile=PROFILE)


def test_default_checkpoints_survive_a_killed_step_and_do_overwrite(signal_run, tmp_path, monkeypatch, caplog):
    data = tmp_path / "data"
    shutil.copytree(signal_run.artifacts["preprocess_data"], data)
    config_file = _tiny(max_epochs=3, early_stopping_patience=10, context_length=64, extended_context_length=128,
                        extension_epochs=0.0).save(tmp_path / "config.json")
    checkpoints = data / CHECKPOINT_DIR_NAME
    # An uninterrupted seed-1 run, for comparison; a successful run leaves no checkpoint behind.
    _pretrain(data, tmp_path / "reference", config_file, seed=1)
    assert not checkpoints.exists()
    # A published seed-0 artifact, then a seed-1 rerun over it (do_overwrite) killed after epoch 1 of 3.
    output = tmp_path / "pretrained"
    _pretrain(data, output, config_file, seed=0)
    published = (output / "payload.json").read_text()
    with monkeypatch.context() as patch:
        _kill_after(patch, stage=1, count=1)
        with pytest.raises(Killed):
            _pretrain(data, output, config_file, seed=1, overwrite=True)
    # Core dropped its staging directory and lock and kept the published artifact; the checkpoint is in the data dir.
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []
    assert (output / "payload.json").read_text() == published
    assert len(list(checkpoints.glob("stage1-*.pt"))) == 1
    with caplog.at_level("INFO", logger="curiosity_meds._model"):
        _pretrain(data, output, config_file, seed=1, overwrite=True)
    assert f"stage 1: resuming from checkpoint {checkpoints}" in caplog.text and "after epoch 1/3" in caplog.text
    reference = _model.load_model(tmp_path / "reference" / "model", _tiny())
    assert _same_weights(_model.load_model(output / "model", _tiny()), reference)
    payload = (output / "payload.json").read_text()
    assert '"resumed_after_epoch": 1' in payload and '"removed": true' in payload
    assert not checkpoints.exists()  # removed with the default location's last checkpoint


def test_explicit_checkpoint_dir_wins_and_is_kept(signal_run, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(signal_run.artifacts["preprocess_data"], data)
    config_file = _tiny(max_epochs=1, context_length=64, extended_context_length=128, extension_epochs=0.0,
                        checkpoint_dir=tmp_path / "mine").save(tmp_path / "config.json")
    _pretrain(data, tmp_path / "pretrained", config_file, seed=0)
    assert not (data / CHECKPOINT_DIR_NAME).exists() and len(list((tmp_path / "mine").glob("stage1-*.pt"))) == 1


def test_sigterm_ends_the_step_through_cleanup():
    reached = []
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as exit_, cli._exit_on_termination():
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            reached.append("not reached")
        finally:
            reached.append("finally")
    assert exit_.value.code == 128 + signal.SIGTERM and reached == ["finally"]
    assert signal.getsignal(signal.SIGTERM) is previous
