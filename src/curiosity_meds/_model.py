"""Qwen2 decoder (0226 paper Sec. 5.3.1; 0826 paper Sec. 3): construction, two-stage packed next-token pretraining
and Monte Carlo generation."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .config import CuriosityConfig

IGNORE = -100
log = logging.getLogger(__name__)
# Settings that do not affect stage 1, so a stage-1 checkpoint stays valid when they change.
_NOT_STAGE_1 = {
    "batch_size", "device", "checkpoint_dir", "extended_context_length", "extension_warmup_epochs", "extension_epochs",
    "n_samples", "generation_batch_size", "temperature", "max_new_tokens", "max_attempts", "horizon_days",
    "generation_backend", "generation_chunk_tokens", "sglang_deterministic", "sglang_mem_fraction_static", "sglang_attention_backend",
    "fallback_probability",
    # Scaling fields: absent from 0.1.7 checkpoints' keys; a budget run (train_flops_budget) never uses checkpoints.
    "vocabulary_size", "train_flops_budget", "schedule", "budget_evaluations",
}


class _Progress:
    """Throttled progress lines for a phase of ``total`` optimizer steps: aggregates only (step, loss, rate)."""

    def __init__(self, phase: str, total: int, sequences_per_step: int, every_seconds: float = 60.0):
        self.phase, self.total, self.sequences_per_step, self.every = phase, total, sequences_per_step, every_seconds
        self.start = self.last = time.monotonic()

    def step(self, step: int, loss: float, lr: float) -> None:
        now = time.monotonic()
        if step not in (1, self.total) and now - self.last < self.every:
            return
        self.last, elapsed = now, now - self.start
        log.info("%s: step %d/%d, train loss %.4f, lr %.2e, %.0f s elapsed, %.2f sequences/s", self.phase, step,
                 self.total, loss, lr, elapsed, step * self.sequences_per_step / max(elapsed, 1e-9))


def _device(config: CuriosityConfig) -> torch.device:
    if config.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config.device)


def _seeded(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(config: CuriosityConfig, vocab_size: int, pad_id: int):
    """Randomly initialized Qwen2ForCausalLM. Embeddings are tied: this reproduces the 0226 paper's 62M/119M counts.
    RoPE is unscaled at every context length (0826 Sec. 3.2: YaRN scaling was rejected)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    hidden = config.hidden_size
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=vocab_size,
            hidden_size=hidden,
            intermediate_size=config.mlp_ratio * hidden,
            num_hidden_layers=config.layers,
            num_attention_heads=config.num_heads,
            num_key_value_heads=config.num_heads,
            max_position_embeddings=config.generation_context,
            rope_scaling=None,
            attention_dropout=config.dropout,
            tie_word_embeddings=True,
            pad_token_id=pad_id,
            use_cache=True,
        )
    )


def load_model(directory: Path, config: CuriosityConfig):
    """The saved model for generation: bf16 weights on CUDA (training computes in bf16 under autocast), so attention
    uses the fused SDPA kernels and never materializes the attention matrix; float32 on CPU."""
    from transformers import Qwen2ForCausalLM

    device = _device(config)
    model = Qwen2ForCausalLM.from_pretrained(directory, attn_implementation="sdpa")
    return model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()


class Sequences:
    """Token sequences as one flat array and offsets (sequence ``i`` is ``tokens[offsets[i]:offsets[i + 1]]``): a few
    bytes per token (int32 for a split's training sequences) rather than one numpy array per subject, and packing
    writes the windows directly instead of concatenating copies."""

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray):
        self.tokens, self.offsets = tokens, offsets

    @classmethod
    def from_parts(cls, tokens: list[np.ndarray], lengths: list[np.ndarray]) -> Sequences:
        """From consecutive chunks: flat tokens and the lengths of the sequences they hold."""
        flat = np.concatenate(tokens) if tokens else np.empty(0, dtype=np.int32)
        sizes = np.concatenate(lengths) if lengths else np.empty(0, dtype=np.int64)
        offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
        np.cumsum(sizes, out=offsets[1:])
        if offsets[-1] != len(flat):
            raise ValueError("sequence lengths do not add up to the tokens")
        return cls(flat, offsets)

    @classmethod
    def of(cls, sequences) -> Sequences:
        """``sequences`` itself, or the sequences of a list of arrays."""
        if isinstance(sequences, Sequences):
            return sequences
        arrays = [np.asarray(s, dtype=np.int64) for s in sequences]
        return cls.from_parts(arrays, [np.array([len(a) for a in arrays], dtype=np.int64)])

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> np.ndarray:
        return self.tokens[self.offsets[i]: self.offsets[i + 1]]

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    @property
    def total(self) -> int:
        return int(self.offsets[-1])


def _windows(sequences: Sequences, length: int) -> int:
    return math.ceil(sequences.total / length)


def _pack(sequences: Sequences, pad_id: int, length: int, order: np.ndarray | None = None) -> np.ndarray:
    """Dense packing (0226 Sec. 5.3.1): subjects (in ``order``, by default as stored) concatenated (each starts with
    BOS, 0826 Sec. 2.2.1), cut into ``length`` windows, in the sequences' integer type (ids as int64 per batch)."""
    total, tokens, offsets = sequences.total, sequences.tokens, sequences.offsets
    padded = np.full(_windows(sequences, length) * length, pad_id, dtype=tokens.dtype)
    if order is None:
        padded[:total] = tokens
    else:
        cursor = 0
        for start, end in zip(offsets[order].tolist(), offsets[np.asarray(order) + 1].tolist()):
            padded[cursor: cursor + end - start] = tokens[start:end]
            cursor += end - start
    return padded.reshape(-1, length)


def _loss(model, batch: torch.Tensor, pad_id: int, device: torch.device) -> torch.Tensor:
    batch = batch.to(device)
    labels = batch.masked_fill(batch == pad_id, IGNORE)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(input_ids=batch, labels=labels).loss


def _micro_batch(config: CuriosityConfig, length: int) -> int:
    """Sequences per micro-batch at ``length``: as many tokens as ``batch_size`` sequences of ``context_length``."""
    return max(1, config.batch_size * config.context_length // length)


def _accumulate(model, chunk: np.ndarray, micro: int, pad_id: int, device: torch.device) -> list[float]:
    """Backward over one optimizer step's sequences in micro-batches; the gradient is their mean loss's."""
    losses = []
    for start in range(0, len(chunk), micro):
        batch = chunk[start : start + micro]
        loss = _loss(model, torch.from_numpy(batch.astype(np.int64)), pad_id, device)
        (loss * len(batch) / len(chunk)).backward()
        losses.append(float(loss.detach()))
    return losses


def _stage1_key(config: CuriosityConfig, train, tuning, vocab_size: int, pad_id: int, seed: int) -> str:
    """Identity of a stage-1 run: its settings, seed, vocabulary size and the training and tuning tokens."""
    digest = hashlib.sha256()
    settings = {k: v for k, v in config.to_dict().items() if k not in _NOT_STAGE_1}
    digest.update(json.dumps([settings, seed, vocab_size, pad_id], sort_keys=True, default=str).encode())
    for split in (train, tuning):
        digest.update(len(split).to_bytes(8, "little"))
        for sequence in split:
            digest.update(len(sequence).to_bytes(8, "little"))
            digest.update(np.ascontiguousarray(sequence, dtype=np.int64).tobytes())
    return digest.hexdigest()


@torch.no_grad()
def _evaluate(model, windows: np.ndarray, config: CuriosityConfig, pad_id: int, device: torch.device,
              micro: int | None = None) -> float:
    model.eval()
    total, count = 0.0, 0
    micro = micro or config.batch_size
    for start in range(0, len(windows), micro):
        batch = torch.from_numpy(windows[start : start + micro].astype(np.int64))
        tokens = int((batch[:, 1:] != pad_id).sum())
        total += float(_loss(model, batch, pad_id, device)) * tokens
        count += tokens
    return total / max(count, 1)


def _stage2_key(config: CuriosityConfig, stage1_key: str) -> str:
    """Identity of a stage-2 run: its stage 1 and the stage-2 settings (``batch_size`` excluded, as in stage 1)."""
    settings = [stage1_key, config.extended_context_length, config.extension_warmup_epochs, config.extension_epochs]
    return hashlib.sha256(json.dumps(settings).encode()).hexdigest()


def _save(path: Path, state: dict) -> None:
    """Write ``state`` atomically: to a partial file of this process, then renamed over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    torch.save(state, partial)
    partial.replace(path)


def _rng_state(rng: np.random.Generator, device: torch.device) -> dict:
    """The random state training draws from: the epoch permutations (numpy) and dropout (torch)."""
    return {"rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}


def _restore_rng(rng: np.random.Generator, state: dict) -> None:
    rng.bit_generator.state = state["rng"]
    if state.get("torch_rng") is not None:  # absent from 0.1.6 checkpoints
        torch.set_rng_state(state["torch_rng"].cpu())
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])


def pretrain(train: Sequences | list[np.ndarray], tuning: Sequences | list[np.ndarray], config: CuriosityConfig, vocab_size: int,
             pad_id: int, seed: int, checkpoint_dir: Path | None = None):
    """Stage 1: AdamW with linear warmup then cosine decay to ``final_lr_ratio`` (0226: 10x decay) at
    ``context_length``; keep the epoch with the lowest tuning loss and stop after ``early_stopping_patience`` epochs
    without improvement. Stage 2 (0826 Sec. 3.2): ``extension_warmup_epochs`` plus ``extension_epochs``
    passes at ``extended_context_length`` with unscaled RoPE, at the final stage-1 learning rate (routine).

    Checkpoints (in ``checkpoint_dir``, else ``config.checkpoint_dir``; none if both are None): stage 1 saves its
    whole state after every epoch (model, optimizer, schedule, random states, history, best epoch's weights, early
    stopping counter), then once finished the kept model. A run with the same stage-1 key (``_stage1_key``) skips a
    finished stage 1 and continues an unfinished one after its last saved epoch, with the same result as without
    the interruption. Stage 2 saves its state after every pass over the data and deletes it when done."""
    train, tuning = Sequences.of(train), Sequences.of(tuning)
    _seeded(seed)
    device = _device(config)
    model = build_model(config, vocab_size, pad_id).to(device)
    rng = np.random.default_rng(seed)
    tuning_windows = _pack(tuning, pad_id, config.context_length)
    windows_per_epoch = _windows(train, config.context_length)
    steps_per_epoch = max(1, math.ceil(windows_per_epoch / config.sequences_per_step))
    total_steps = steps_per_epoch * config.max_epochs
    warmup = int(config.warmup_fraction * total_steps)
    log.info("pretraining on %s: %d parameters, %d training and %d tuning subjects, %d training tokens", device,
             sum(p.numel() for p in model.parameters()), len(train), len(tuning), train.total)

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return config.final_lr_ratio + (1 - config.final_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    history, best, best_state, stale, step, first_epoch, stop = [], math.inf, None, 0, 0, 0, False
    checkpoint, stage2_checkpoint, resumed, resumed_after = None, None, False, None
    directory = checkpoint_dir if checkpoint_dir is not None else config.checkpoint_dir
    if directory is not None:
        key = _stage1_key(config, train, tuning, vocab_size, pad_id, seed)
        checkpoint = Path(directory) / f"stage1-{key[:32]}.pt"
        stage2_checkpoint = Path(directory) / f"stage2-{_stage2_key(config, key)[:32]}.pt"
    state = None
    if checkpoint is not None and checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        _restore_rng(rng, state)
        history, best, step = state["history"], state["best"], state["step"]
    if state is not None and state.get("finished", True):  # 0.1.6 saved finished stage 1s only
        best_state, resumed = (True if state["kept_best"] else None), True
        log.info("stage 1: reusing checkpoint %s (%d optimizer steps, %d epochs)", checkpoint, step, len(history))
    elif state is not None:
        scheduler.load_state_dict(state["scheduler"])
        best_state, stale, first_epoch, stop = state["best_state"], state["stale"], state["next_epoch"], state["stop"]
        resumed_after = first_epoch
        log.info("stage 1: resuming from checkpoint %s after epoch %d/%d (%d optimizer steps)", checkpoint,
                 first_epoch, config.max_epochs, step)
    else:
        log.info("stage 1: context %d, up to %d epochs of %d optimizer steps (%d sequences each, micro-batch %d), "
                 "early stopping after %d epochs without improvement", config.context_length, config.max_epochs,
                 steps_per_epoch, config.sequences_per_step, config.batch_size, config.early_stopping_patience)
    del state
    started = time.monotonic()
    epoch = config.max_epochs if resumed else first_epoch
    while epoch < config.max_epochs and not stop:
        model.train()
        order = rng.permutation(len(train))
        windows = _pack(train, pad_id, config.context_length, order)
        train_loss = []
        progress = _Progress(f"stage 1 epoch {epoch + 1}/{config.max_epochs}", math.ceil(len(windows) / config.sequences_per_step),
                             config.sequences_per_step)
        for i, start in enumerate(range(0, len(windows), config.sequences_per_step), 1):
            optimizer.zero_grad(set_to_none=True)
            chunk = windows[start : start + config.sequences_per_step]
            losses = _accumulate(model, chunk, config.batch_size, pad_id, device)
            train_loss += losses
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            progress.step(i, float(np.mean(losses)), scheduler.get_last_lr()[0])
        tuning_loss = _evaluate(model, tuning_windows, config, pad_id, device) if len(tuning_windows) else None
        history.append({"epoch": epoch, "step": step, "train_loss": float(np.mean(train_loss)), "tuning_loss": tuning_loss})
        log.info("stage 1 epoch %d/%d: train loss %.4f, tuning loss %s, %.0f s elapsed", epoch + 1, config.max_epochs,
                 history[-1]["train_loss"], "n/a" if tuning_loss is None else f"{tuning_loss:.4f}",
                 time.monotonic() - started)
        if tuning_loss is not None and tuning_loss < best:
            best, best_state, stale = tuning_loss, copy.deepcopy(model.state_dict()), 0
            log.info("stage 1: epoch %d is the best so far", epoch + 1)
        elif tuning_loss is not None:
            stale += 1
            if stale >= config.early_stopping_patience:
                log.info("stage 1: stopping early after %d epochs without improvement", stale)
                stop = True
        epoch += 1
        if checkpoint is not None and epoch < config.max_epochs and not stop:  # the last epoch: saved as finished below
            _save(checkpoint, {"finished": False, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), **_rng_state(rng, device), "history": history,
                               "best": best, "best_state": best_state, "stale": stale, "step": step,
                               "next_epoch": epoch, "stop": stop})
            log.info("stage 1: epoch %d/%d saved to %s", epoch, config.max_epochs, checkpoint)
    if not resumed:
        if best_state is not None:
            model.load_state_dict(best_state)
            log.info("stage 1 done: keeping the epoch with tuning loss %.4f", best)
        else:
            log.info("stage 1 done: keeping the last epoch (no tuning data)")
        if checkpoint is not None:
            _save(checkpoint, {"finished": True, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               **_rng_state(rng, device), "history": history, "best": best, "step": step,
                               "kept_best": best_state is not None})
            log.info("stage 1: checkpoint saved to %s", checkpoint)
    extension = _extend(model, optimizer, train, tuning, config, pad_id, rng, device, stage2_checkpoint)
    summary = {
        "history": history,
        "optimizer_steps": step,
        "extension": extension,
        "stage1_checkpoint": None if checkpoint is None else {
            "path": str(checkpoint), "reused": resumed, "resumed_after_epoch": resumed_after},
        "best_tuning_loss": None if best_state is None else best,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_tokens_per_epoch": train.total,
        "device": str(device),
    }
    return model.cpu(), summary


def pretrain_budget(train: Sequences | list[np.ndarray], tuning: Sequences | list[np.ndarray], config: CuriosityConfig,
                    vocab_size: int, pad_id: int, seed: int):
    """A budget run (``config.train_flops_budget``) for scaling studies: stage 1 only, for ``budget_steps`` optimizer
    steps of exactly ``sequences_per_step`` windows of ``context_length`` tokens (passes over the data run back to
    back, each in its own permutation, so a step can span two passes), AdamW with linear warmup then cosine decay
    to ``final_lr_ratio`` at the last step. The tuning loss is evaluated after the steps of ``evaluation_steps``; the
    final weights are kept. FLOPs count every token of every window, padding included (it is computed).

    Returns ``(model, summary, curve)``; ``curve`` is the ``TrainingCurve`` to write into the artifact."""
    from meds_algorithm.scaling import TrainingCurve, budget_steps, evaluation_steps

    train, tuning = Sequences.of(train), Sequences.of(tuning)
    length = config.context_length
    # the run's dataset values, as with_data gives them: recorded in its config (scaling/run.json)
    config = replace(config, vocabulary_size=vocab_size, train_windows=_windows(train, length))
    tuning_windows = _pack(tuning, pad_id, length)
    if not len(tuning_windows):
        raise ValueError("a budget run needs tuning sequences: its curve is the tuning loss")
    if not _windows(train, length):
        raise ValueError("a budget run needs training sequences")
    _seeded(seed)
    device = _device(config)
    model = build_model(config, vocab_size, pad_id).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != config.n_params() + vocab_size * config.hidden_size:  # n_params excludes the tied embedding
        raise RuntimeError(f"CuriosityConfig.n_params() = {config.n_params()} non-embedding parameters, but the model "
                           f"has {parameters} with a {vocab_size} x {config.hidden_size} embedding")
    rng = np.random.default_rng(seed)
    tokens_per_step = config.sequences_per_step * length
    flops_per_step = config.train_flops_per_token() * tokens_per_step
    total = budget_steps(config.train_flops_budget, flops_per_step)
    evaluations = set(evaluation_steps(total, config.budget_evaluations, anytime=config.anytime))
    warmup = int(config.warmup_fraction * total)

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return config.final_lr_ratio + (1 - config.final_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    curve = TrainingCurve(config, seed=seed)
    log.info("budget run on %s: %d parameters, %.3g FLOPs = %d optimizer steps of %d tokens (%.3g FLOPs each), "
             "%.2f passes over %d training tokens, %d tuning evaluations, %s schedule", device, parameters,
             config.train_flops_budget, total, tokens_per_step, flops_per_step,
             total * tokens_per_step / max(1, _windows(train, length) * length), train.total, len(evaluations),
             config.resolved_schedule)
    if abs(total * flops_per_step / config.train_flops_budget - 1) > 0.02:
        log.warning("budget run: %d whole optimizer steps spend %.1f%% of train_flops_budget; scaling tools use a "
                    "fixed-schedule run only within 2%% of its budget (raise the budget or lower sequences_per_step)",
                    total, 100 * total * flops_per_step / config.train_flops_budget)
    if config.checkpoint_dir is not None:
        log.warning("budget run: checkpoint_dir is ignored (budget runs do not checkpoint)")
    history, pending, passes = [], np.empty((0, length), dtype=train.tokens.dtype), 0
    progress = _Progress("budget run", total, config.sequences_per_step)
    started = time.monotonic()
    model.train()
    for step in range(1, total + 1):
        while len(pending) < config.sequences_per_step:
            pending = np.concatenate([pending, _pack(train, pad_id, length, rng.permutation(len(train)))])
            passes += 1
        chunk, pending = pending[: config.sequences_per_step], pending[config.sequences_per_step :]
        optimizer.zero_grad(set_to_none=True)
        losses = _accumulate(model, chunk, config.batch_size, pad_id, device)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        scheduler.step()
        progress.step(step, float(np.mean(losses)), scheduler.get_last_lr()[0])
        if step in evaluations:
            tuning_loss = _evaluate(model, tuning_windows, config, pad_id, device)
            model.train()
            curve.record(step * flops_per_step, tuning_loss, tokens=step * tokens_per_step, step=step)
            history.append({"step": step, "flops": step * flops_per_step, "train_loss": float(np.mean(losses)),
                            "tuning_loss": tuning_loss})
            log.info("budget run step %d/%d (%.3g FLOPs): tuning loss %.4f, %.0f s elapsed", step, total,
                     step * flops_per_step, tuning_loss, time.monotonic() - started)
    summary = {
        "history": history,
        "optimizer_steps": total,
        "extension": None,
        "stage1_checkpoint": None,
        "best_tuning_loss": None,
        "parameters": parameters,
        "train_tokens_per_epoch": train.total,
        "device": str(device),
        "budget": {"non_embedding_parameters": config.n_params(), "train_flops_budget": config.train_flops_budget, "schedule": config.resolved_schedule,
                   "flops_per_token": config.train_flops_per_token(), "tokens_per_step": tokens_per_step,
                   "flops": total * flops_per_step, "passes_started": passes},
    }
    return model.cpu(), summary, curve


def _extend(model, optimizer, train, tuning, config: CuriosityConfig, pad_id: int, rng, device,
            checkpoint: Path | None = None) -> dict | None:
    """Stage 2: continue at the extended context for a warm-up fraction of a pass, then ``extension_epochs`` passes.
    With ``checkpoint``, the state is saved after every full pass (each pass draws its own permutation, so a resumed
    run continues identically) and deleted once stage 2 is done."""
    if not config.runs_stage_2:
        return None
    length = config.extended_context_length
    lr = config.learning_rate * config.final_lr_ratio
    for group in optimizer.param_groups:
        group["lr"] = lr
    windows_per_epoch = _windows(train, length)
    steps_per_epoch = max(1, math.ceil(windows_per_epoch / config.sequences_per_step))
    passes = config.extension_warmup_epochs + config.extension_epochs
    total = max(1, math.ceil(passes * steps_per_epoch))
    micro = _micro_batch(config, length)
    step, losses, done = 0, [], 0
    if checkpoint is not None and checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        _restore_rng(rng, state)
        step, losses, done = state["step"], state["losses"], state["passes_done"]
        del state
        log.info("stage 2: resuming from checkpoint %s after pass %d (%d/%d optimizer steps)", checkpoint, done, step,
                 total)
    log.info("stage 2: context %d, %d optimizer steps (%.3f passes of %d steps), micro-batch %d", length, total,
             passes, steps_per_epoch, micro)
    progress = _Progress("stage 2", total, config.sequences_per_step)
    model.train()
    while step < total and windows_per_epoch:
        windows = _pack(train, pad_id, length, rng.permutation(len(train)))
        for start in range(0, len(windows), config.sequences_per_step):
            if step >= total:
                break
            optimizer.zero_grad(set_to_none=True)
            step_losses = _accumulate(model, windows[start : start + config.sequences_per_step], micro, pad_id, device)
            losses += step_losses
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            step += 1
            progress.step(step, float(np.mean(step_losses)), lr)
        done += 1
        if checkpoint is not None and step < total:
            _save(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               **_rng_state(rng, device), "step": step, "losses": losses, "passes_done": done})
            log.info("stage 2: pass %d saved to %s", done, checkpoint)
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)
    tuning_windows = _pack(tuning, pad_id, length)
    tuning_loss = _evaluate(model, tuning_windows, config, pad_id, device, micro) if len(tuning_windows) else None
    log.info("stage 2 done: %d optimizer steps, train loss %s, tuning loss %s", step,
             "n/a" if not losses else f"{np.mean(losses):.4f}", "n/a" if tuning_loss is None else f"{tuning_loss:.4f}")
    return {"context_length": length, "optimizer_steps": step, "passes": passes, "steps_per_pass": steps_per_epoch,
            "micro_batch": micro, "train_loss": float(np.mean(losses)) if losses else None, "tuning_loss": tuning_loss}


def key_seed(seed: int, subject_id: int, prediction_time_us: int) -> int:
    """Per-key RNG seed, independent of row order and batch composition."""
    digest = hashlib.sha256(f"{seed}:{subject_id}:{prediction_time_us}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


@torch.no_grad()
def generate(model, prompt: list[int], config: CuriosityConfig, seed: int, token_seconds: np.ndarray,
             stop_ids: dict[int, str]) -> list[tuple[list[int], str]]:
    """``n_samples`` futures continuing ``prompt``; see :func:`generate_many`."""
    return generate_many(model, [prompt], [seed], config, token_seconds, stop_ids)[0]


def generate_many(model, prompts: list[list[int]], seeds: list[int], config: CuriosityConfig, token_seconds: np.ndarray,
                  stop_ids: dict[int, str], progress=None) -> list[list[tuple[list[int], str]]]:
    """``n_samples`` futures continuing each prompt at ``temperature`` (no top-k/top-p, paper Sec. 5.5).

    Up to ``max_attempts`` attempts of ``max_new_tokens`` each; every attempt re-prompts with the most recent
    ``generation_context - max_new_tokens`` tokens (left truncation). A future stops at a stop token (death, end of
    record), once generated time passes the horizon, or when the token budget is spent.

    Speed and memory: futures of several prompts share a batch (prompts sorted by length, left-padded with an
    attention mask and per-row positions), as many as fit in ~70% of the available GPU memory or at most
    ``generation_batch_size``. Each attempt gets a preallocated attention cache sized to its context plus
    ``max_new_tokens``, filled in ``_PREFILL_CHUNK``-token chunks with last-position logits only; only futures still
    running are re-prompted. Stopping is decided on the device with a host check every ``_CHECK_EVERY`` tokens.
    Each token's random number is a hash of (prompt seed, future index, step), so futures depend neither on the
    batching nor on the other prompts. ``progress(done, total)`` is called after each batch.
    """
    device = next(model.parameters()).device
    n, window = config.n_samples, config.generation_context - config.max_new_tokens
    names = ["token_budget", "horizon", *sorted(set(stop_ids.values()))]
    codes = torch.zeros(len(token_seconds), dtype=torch.long, device=device)
    for token_id, reason in stop_ids.items():
        codes[token_id] = names.index(reason)
    tables = (codes, torch.as_tensor(token_seconds, dtype=torch.float64, device=device), names)
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    rows = [(i, j) for i in order for j in range(n)]
    fits = _batch_fits(model, config, device)
    results: list[list] = [[None] * n for _ in prompts]
    first = finished = 0
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        while first < len(rows):
            last = first + 1
            while last < len(rows) and fits(last + 1 - first, min(len(prompts[rows[last][0]]), window)):
                last += 1
            batch = rows[first:last]
            for (i, j), future in zip(batch, _generate_rows(model, prompts, seeds, batch, config, tables, fits, device)):
                results[i][j] = future
            first = last
            finished += sum(1 for _, j in batch if j == n - 1)  # prompts whose last future is done
            if progress is not None:
                progress(finished, len(prompts))
    return results


_PREFILL_CHUNK = 512
_CHECK_EVERY = 32
_M32 = 0xFFFFFFFF


def _fmix32(h: torch.Tensor) -> torch.Tensor:
    """MurmurHash3's 32-bit finalizer on int64 tensors holding 32-bit values (products wrap; low bits are exact)."""
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & _M32
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & _M32
    return h ^ (h >> 16)


def _uniforms(seed_lo, seed_hi, futures: torch.Tensor, step: int) -> torch.Tensor:
    """One uniform in (0, 1) per row for generated token ``step``: a hash of (seed, future index, step). The seed's
    low and high 32 bits are integers or per-row tensors."""
    h = _fmix32((futures * 0x9E3779B1 + step * 0x7FEB352D + seed_lo) & _M32)
    h = _fmix32(h ^ seed_hi)
    return (h.to(torch.float64) + 0.5) / 2.0**32


def _batch_fits(model, config: CuriosityConfig, device):
    """``fits(rows, context)``: whether ``rows`` futures whose longest context is ``context`` tokens fit in a batch.

    At most ``generation_batch_size`` rows; on CUDA, their attention caches (context + ``max_new_tokens`` positions,
    bf16) and a prefill chunk's activations within ~70% of the available memory: free memory plus what PyTorch has
    reserved but not allocated (memory released by earlier batches stays reserved). On CPU, no memory bound.
    """
    cap = config.generation_batch_size
    if device.type != "cuda":
        return lambda rows, context: cap is None or rows <= cap
    c = model.config
    per_token = c.num_hidden_layers * 2 * c.num_key_value_heads * (c.hidden_size // c.num_attention_heads) * 2
    per_row = 4 * _PREFILL_CHUNK * c.intermediate_size * 2 + 4 * c.vocab_size * 4

    def fits(rows: int, context: int) -> bool:
        if cap is not None and rows > cap:
            return False
        free, _ = torch.cuda.mem_get_info(device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return rows * (per_token * (context + config.max_new_tokens) + per_row) <= 0.7 * free

    return fits


def _generate_rows(model, prompts, seeds, rows, config: CuriosityConfig, tables, fits, device):
    """Futures for ``rows`` (prompt index, future index), in lockstep attempts; finished rows are dropped."""
    codes, seconds, names = tables
    pad = model.config.pad_token_id if model.config.pad_token_id is not None else 0
    window, budget = config.generation_context - config.max_new_tokens, config.max_new_tokens
    horizon = config.horizon_days * 86400.0
    unique = sorted({i for i, _ in rows})
    trimmed = {i: prompts[i][-window:] for i in unique}
    longest = max(len(trimmed[i]) for i in unique)
    count = len(rows)
    buffer = torch.full((count, longest + config.max_attempts * budget), pad, dtype=torch.long, device=device)
    starts = torch.empty(count, dtype=torch.long)
    for r, (i, _) in enumerate(rows):
        starts[r] = longest - len(trimmed[i])
    for i in unique:
        members = torch.tensor([r for r, (k, _) in enumerate(rows) if k == i], device=device)
        buffer[members, longest - len(trimmed[i]) : longest] = torch.tensor(trimmed[i], dtype=torch.long, device=device)
    starts = starts.to(device)
    seed_lo = torch.tensor([seeds[i] & _M32 for i, _ in rows], dtype=torch.long, device=device)
    seed_hi = torch.tensor([(seeds[i] >> 32) & _M32 for i, _ in rows], dtype=torch.long, device=device)
    futures = torch.tensor([j for _, j in rows], dtype=torch.long, device=device)
    state = {
        "elapsed": torch.zeros(count, dtype=torch.float64, device=device),
        "active": torch.ones(count, dtype=torch.bool, device=device),
        "lengths": torch.zeros(count, dtype=torch.long, device=device),
        "reason": torch.zeros(count, dtype=torch.long, device=device),  # 0: token budget
    }
    for attempt in range(config.max_attempts):
        live = torch.nonzero(state["active"]).flatten()
        if live.numel() == 0:
            break
        end = longest + attempt * budget
        begin = max(0, end - window)
        size = 1
        while size < live.numel() and fits(size + 1, end - begin):
            size += 1
        for part in torch.split(live, size):
            _attempt(model, buffer, starts, part, begin, end, attempt * budget, seed_lo, seed_hi, futures, state,
                     codes, seconds, horizon, config, device)
    tokens, lengths, reason = buffer[:, longest:].cpu(), state["lengths"].tolist(), state["reason"].tolist()
    return [(tokens[r, : lengths[r]].tolist(), names[reason[r]]) for r in range(count)]


def _attempt(model, buffer, starts, part, begin: int, end: int, step0: int, seed_lo, seed_hi, futures, state, codes,
             seconds, horizon: float, config: CuriosityConfig, device) -> None:
    """One attempt for rows ``part``: re-prompt with columns ``begin:end`` of ``buffer`` (left padding masked), then
    up to ``max_new_tokens`` tokens written from column ``end``; updates ``state`` for those rows."""
    from transformers import StaticCache

    span, budget = end - begin, config.max_new_tokens
    context = buffer[part, begin:end]
    valid = torch.arange(begin, end, device=device)[None, :] >= starts[part][:, None]
    mask = torch.zeros((len(part), span + budget), dtype=torch.long, device=device)
    mask[:, :span] = valid
    positions = (valid.long().cumsum(1) - 1).clamp_(min=0)
    cache = StaticCache(config=model.config, max_cache_len=span + budget)
    for start in range(0, span, _PREFILL_CHUNK):
        stop = min(start + _PREFILL_CHUNK, span)
        output = model(input_ids=context[:, start:stop], attention_mask=mask[:, :stop],
                       position_ids=positions[:, start:stop], past_key_values=cache,
                       cache_position=torch.arange(start, stop, device=device), use_cache=True, logits_to_keep=1)
    logits = output.logits[:, -1]
    following = valid.sum(1)
    elapsed, active = state["elapsed"][part], state["active"][part]
    lengths, reason = state["lengths"][part], state["reason"][part]
    lo, hi, index = seed_lo[part], seed_hi[part], futures[part]
    for k in range(budget):
        cdf = torch.cumsum(torch.softmax(logits.float() / config.temperature, dim=-1), dim=-1)
        draw = (_uniforms(lo, hi, index, step0 + k) * cdf[:, -1].double()).float()
        token = torch.searchsorted(cdf, draw[:, None]).clamp_(max=cdf.shape[1] - 1)[:, 0]
        buffer[part, end + k] = token
        lengths += active
        elapsed += torch.where(active, seconds[token], 0.0)
        code = codes[token]
        code = torch.where((code == 0) & (elapsed > horizon), 1, code)
        stopped = active & (code != 0)
        reason = torch.where(stopped, code, reason)
        active &= ~stopped
        if k + 1 == budget or ((k + 1) % _CHECK_EVERY == 0 and not bool(active.any())):
            break
        mask[:, span + k] = 1
        output = model(input_ids=token[:, None], attention_mask=mask[:, : span + k + 1],
                       position_ids=(following + k)[:, None], past_key_values=cache,
                       cache_position=torch.tensor([span + k], device=device), use_cache=True)
        logits = output.logits[:, -1]
    state["elapsed"][part], state["active"][part] = elapsed, active
    state["lengths"][part], state["reason"][part] = lengths, reason
