"""Qwen2 decoder (0226 paper Sec. 5.3.1; 0826 paper Sec. 3): construction, two-stage packed next-token pretraining
and Monte Carlo generation."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import time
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
    "fallback_probability",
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


def _pack(sequences: list[np.ndarray], pad_id: int, length: int) -> np.ndarray:
    """Dense packing (0226 Sec. 5.3.1): subjects concatenated (each starts with BOS, 0826 Sec. 2.2.1), cut into
    ``length`` windows."""
    if not sequences:
        return np.empty((0, length), dtype=np.int64)
    stream = np.concatenate(sequences).astype(np.int64)
    windows = math.ceil(len(stream) / length)
    padded = np.full(windows * length, pad_id, dtype=np.int64)
    padded[: len(stream)] = stream
    return padded.reshape(windows, length)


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
        loss = _loss(model, torch.from_numpy(batch), pad_id, device)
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
        batch = torch.from_numpy(windows[start : start + micro])
        tokens = int((batch[:, 1:] != pad_id).sum())
        total += float(_loss(model, batch, pad_id, device)) * tokens
        count += tokens
    return total / max(count, 1)


def pretrain(train: list[np.ndarray], tuning: list[np.ndarray], config: CuriosityConfig, vocab_size: int,
             pad_id: int, seed: int):
    """Stage 1: AdamW with linear warmup then cosine decay to ``final_lr_ratio`` (0226: 10x decay) at
    ``context_length``; keep the epoch with the lowest tuning loss and stop after ``early_stopping_patience`` epochs
    without improvement. Stage 2 (0826 Sec. 3.2): ``extension_warmup_epochs`` plus ``extension_epochs``
    passes at ``extended_context_length`` with unscaled RoPE, at the final stage-1 learning rate (routine)."""
    _seeded(seed)
    device = _device(config)
    model = build_model(config, vocab_size, pad_id).to(device)
    rng = np.random.default_rng(seed)
    tuning_windows = _pack(tuning, pad_id, config.context_length)
    windows_per_epoch = len(_pack(train, pad_id, config.context_length))
    steps_per_epoch = max(1, math.ceil(windows_per_epoch / config.sequences_per_step))
    total_steps = steps_per_epoch * config.max_epochs
    warmup = int(config.warmup_fraction * total_steps)
    log.info("pretraining on %s: %d parameters, %d training and %d tuning subjects, %d training tokens", device,
             sum(p.numel() for p in model.parameters()), len(train), len(tuning), int(sum(len(s) for s in train)))

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return config.final_lr_ratio + (1 - config.final_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    history, best, best_state, stale, step = [], math.inf, None, 0, 0
    checkpoint, resumed = None, False
    if config.checkpoint_dir is not None:
        key = _stage1_key(config, train, tuning, vocab_size, pad_id, seed)
        checkpoint = Path(config.checkpoint_dir) / f"stage1-{key[:32]}.pt"
    if checkpoint is not None and checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        history, best, step = state["history"], state["best"], state["step"]
        best_state, resumed = (True if state["kept_best"] else None), True
        log.info("stage 1: reusing checkpoint %s (%d optimizer steps, %d epochs)", checkpoint, step, len(history))
    else:
        log.info("stage 1: context %d, up to %d epochs of %d optimizer steps (%d sequences each, micro-batch %d), "
                 "early stopping after %d epochs without improvement", config.context_length, config.max_epochs,
                 steps_per_epoch, config.sequences_per_step, config.batch_size, config.early_stopping_patience)
    started = time.monotonic()
    for epoch in range(0 if resumed else config.max_epochs):
        model.train()
        order = rng.permutation(len(train))
        windows = _pack([train[i] for i in order], pad_id, config.context_length)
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
        if tuning_loss is None:
            continue
        if tuning_loss < best:
            best, best_state, stale = tuning_loss, copy.deepcopy(model.state_dict()), 0
            log.info("stage 1: epoch %d is the best so far", epoch + 1)
        else:
            stale += 1
            if stale >= config.early_stopping_patience:
                log.info("stage 1: stopping early after %d epochs without improvement", stale)
                break
    if not resumed:
        if best_state is not None:
            model.load_state_dict(best_state)
            log.info("stage 1 done: keeping the epoch with tuning loss %.4f", best)
        else:
            log.info("stage 1 done: keeping the last epoch (no tuning data)")
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            partial = checkpoint.with_suffix(".partial")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state,
                        "history": history, "best": best, "step": step, "kept_best": best_state is not None}, partial)
            partial.replace(checkpoint)
            log.info("stage 1: checkpoint saved to %s", checkpoint)
    extension = _extend(model, optimizer, train, tuning, config, pad_id, rng, device)
    summary = {
        "history": history,
        "optimizer_steps": step,
        "extension": extension,
        "stage1_checkpoint": None if checkpoint is None else {"path": str(checkpoint), "reused": resumed},
        "best_tuning_loss": None if best_state is None else best,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_tokens_per_epoch": int(sum(len(s) for s in train)),
        "device": str(device),
    }
    return model.cpu(), summary


def _extend(model, optimizer, train, tuning, config: CuriosityConfig, pad_id: int, rng, device) -> dict | None:
    """Stage 2: continue at the extended context for a warm-up fraction of a pass, then ``extension_epochs`` passes."""
    if not (config.extension_warmup_epochs or config.extension_epochs):
        return None
    length = config.extended_context_length
    lr = config.learning_rate * config.final_lr_ratio
    for group in optimizer.param_groups:
        group["lr"] = lr
    windows_per_epoch = len(_pack(train, pad_id, length))
    steps_per_epoch = max(1, math.ceil(windows_per_epoch / config.sequences_per_step))
    passes = config.extension_warmup_epochs + config.extension_epochs
    total = max(1, math.ceil(passes * steps_per_epoch))
    micro = _micro_batch(config, length)
    log.info("stage 2: context %d, %d optimizer steps (%.3f passes of %d steps), micro-batch %d", length, total,
             passes, steps_per_epoch, micro)
    step, losses = 0, []
    progress = _Progress("stage 2", total, config.sequences_per_step)
    model.train()
    while step < total and windows_per_epoch:
        windows = _pack([train[i] for i in rng.permutation(len(train))], pad_id, length)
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
    """``n_samples`` futures continuing ``prompt`` at ``temperature`` (no top-k/top-p, paper Sec. 5.5).

    Up to ``max_attempts`` attempts of ``max_new_tokens`` each; every attempt re-prompts with the most recent
    ``generation_context - max_new_tokens`` tokens (left truncation). A sample stops at a stop token (death, end of
    record), once generated time passes the horizon, or when the token budget is spent.

    Speed and memory: futures run in groups (``generation_batch_size``, by default as many as fit, split evenly);
    each group has one preallocated attention cache, prompts are fed in ``_PREFILL_CHUNK``-token chunks with
    last-position logits only, positions are passed explicitly, and stopping is decided on the device with a host
    check every ``_CHECK_EVERY`` tokens. Each token's random number is a hash of (``seed``, future index, step), so
    futures do not depend on grouping.
    """
    device = next(model.parameters()).device
    n = config.n_samples
    names = ["token_budget", "horizon", *sorted(set(stop_ids.values()))]
    codes = torch.zeros(len(token_seconds), dtype=torch.long, device=device)
    for token_id, reason in stop_ids.items():
        codes[token_id] = names.index(reason)
    seconds = torch.as_tensor(token_seconds, dtype=torch.float64, device=device)
    largest = _group_size(model, config, device)
    size = math.ceil(n / math.ceil(n / largest))  # even groups: 50 + 50 rather than 92 + 8
    futures = []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for first in range(0, n, size):
            futures += _generate_group(model, prompt, range(first, min(first + size, n)), config, seed, seconds,
                                       codes, names, device)
    return futures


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


def _uniforms(seed: int, futures: torch.Tensor, step: int) -> torch.Tensor:
    """One uniform in (0, 1) per future for generated token ``step``: a hash of (seed, future index, step)."""
    h = _fmix32((futures * 0x9E3779B1 + (step * 0x7FEB352D + (seed & _M32))) & _M32)
    h = _fmix32(h ^ ((seed >> 32) & _M32))
    return (h.to(torch.float64) + 0.5) / 2.0**32


def _group_size(model, config: CuriosityConfig, device) -> int:
    """Largest group: ``generation_batch_size``, else as many futures as fit in ~70% of free GPU memory (all on CPU).

    Per future: its preallocated KV cache at ``generation_context`` (bf16), plus a prefill chunk's activations
    (chunked prefill bounds them to ``_PREFILL_CHUNK`` positions).
    """
    n = config.n_samples
    if config.generation_batch_size is not None:
        return min(config.generation_batch_size, n)
    if device.type != "cuda":
        return n
    c = model.config
    head_dim = c.hidden_size // c.num_attention_heads
    cache = c.num_hidden_layers * 2 * c.num_key_value_heads * head_dim * config.generation_context * 2
    activations = 4 * _PREFILL_CHUNK * c.intermediate_size * 2  # a chunk's MLP tensors (bf16)
    free, _ = torch.cuda.mem_get_info(device)
    return max(1, min(n, int(0.7 * free) // (cache + activations)))


def _prefill(model, cache, context: torch.Tensor, device) -> torch.Tensor:
    """Feed ``context`` into an emptied ``cache`` in chunks; the last position's logits."""
    cache.reset()
    for start in range(0, context.shape[1], _PREFILL_CHUNK):
        chunk = context[:, start : start + _PREFILL_CHUNK]
        positions = torch.arange(start, start + chunk.shape[1], device=device)
        output = model(input_ids=chunk, past_key_values=cache, cache_position=positions, use_cache=True,
                       logits_to_keep=1)
    return output.logits[:, -1]


def _generate_group(model, prompt, futures: range, config: CuriosityConfig, seed: int, seconds, codes, names,
                    device) -> list[tuple[list[int], str]]:
    from transformers import StaticCache

    n = len(futures)
    index = torch.arange(futures.start, futures.stop, device=device)
    horizon = config.horizon_days * 86400.0
    window = config.generation_context - config.max_new_tokens
    cache = StaticCache(config=model.config, max_cache_len=config.generation_context)
    start = len(prompt)
    sequence = torch.empty((n, start + config.max_attempts * config.max_new_tokens), dtype=torch.long, device=device)
    sequence[:, :start] = torch.tensor(prompt, dtype=torch.long, device=device)
    position, step = start, 0
    elapsed = torch.zeros(n, dtype=torch.float64, device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)
    lengths = torch.zeros(n, dtype=torch.long, device=device)
    reason = torch.zeros(n, dtype=torch.long, device=device)  # 0: token budget
    for _ in range(config.max_attempts):
        context = sequence[:, max(0, position - window) : position]
        logits = _prefill(model, cache, context, device)
        filled = context.shape[1]
        for k in range(config.max_new_tokens):
            cdf = torch.cumsum(torch.softmax(logits.float() / config.temperature, dim=-1), dim=-1)
            draw = (_uniforms(seed, index, step) * cdf[:, -1].double()).float()
            token = torch.searchsorted(cdf, draw[:, None]).clamp_(max=cdf.shape[1] - 1)[:, 0]
            sequence[:, position] = token
            position, step = position + 1, step + 1
            lengths += active
            elapsed += torch.where(active, seconds[token], 0.0)
            code = codes[token]
            code = torch.where((code == 0) & (elapsed > horizon), 1, code)
            stopped = active & (code != 0)
            reason = torch.where(stopped, code, reason)
            active &= ~stopped
            if k + 1 == config.max_new_tokens or ((k + 1) % _CHECK_EVERY == 0 and not bool(active.any())):
                break
            output = model(input_ids=token[:, None], past_key_values=cache, use_cache=True,
                           cache_position=torch.tensor([filled + k], device=device))
            logits = output.logits[:, -1]
        if not bool(active.any()):
            break
    sequence, lengths, reason = sequence.cpu(), lengths.tolist(), reason.tolist()
    return [(sequence[i, start : start + lengths[i]].tolist(), names[reason[i]]) for i in range(n)]
