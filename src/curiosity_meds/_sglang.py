"""Optional SGLang generation backend (``generation_backend="sglang"``): the procedure of ``_model.generate_many`` (up
to ``max_attempts`` attempts of ``max_new_tokens``, left-truncated re-prompts, stop tokens, horizon) on SGLang's offline
engine. SGLang is not a dependency of this package (README "SGLang backend"); it is imported only here."""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path

import numpy as np

from .config import CuriosityConfig

# Futures per engine call when generation_batch_size is None: SGLang schedules its own batches inside a call
# (continuous batching, paged KV cache), so this only bounds host memory and sets the progress granularity.
_FUTURES_PER_CALL = 8192


def version() -> str:
    return metadata.version("sglang")


def open_engine(directory: Path, config: CuriosityConfig, seed: int):
    """SGLang offline engine serving the saved Qwen2 model on token ids, in bf16 at the generation context.
    The model's config has no EOS id (``_model.build_model``), so only the stop tokens passed per request end a future.
    Close it with ``engine.shutdown()``."""
    try:
        import sglang
    except ImportError as error:
        raise ImportError("generation_backend=sglang needs SGLang, which is not installed with this package; "
                          'see README "SGLang backend"') from error
    settings = {"mem_fraction_static": config.sglang_mem_fraction_static,
                "attention_backend": config.sglang_attention_backend}
    return sglang.Engine(
        model_path=str(directory), skip_tokenizer_init=True, dtype="bfloat16",
        context_length=config.generation_context, random_seed=seed & 0x7FFFFFFF,
        enable_deterministic_inference=config.sglang_deterministic,
        **{name: value for name, value in settings.items() if value is not None},
    )


def future_seed(key_seed: int, future: int, attempt: int | str) -> int:
    """SGLang ``sampling_seed`` of one attempt of one future: independent of batching and of the other futures."""
    digest = hashlib.sha256(f"{key_seed}:{future}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


def generate_many(engine, prompts: list[list[int]], seeds: list[int], config: CuriosityConfig, token_seconds: np.ndarray,
                  stop_ids: dict[int, str], progress=None) -> list[list[tuple[list[int], str]]]:
    """``n_samples`` futures per prompt as ``(tokens, stop reason)``, like ``_model.generate_many``.

    Each attempt asks SGLang for up to ``max_new_tokens`` tokens at ``temperature`` (no top-k/top-p/min-p), stopping
    at a stop token, in calls of at most ``generation_chunk_tokens`` tokens; the horizon is applied after each call: a
    future is cut after the token whose time passes the horizon (a stop token takes precedence, as in the "hf" loop)
    and is not continued. Futures still running are re-prompted with the most recent
    ``generation_context - max_new_tokens - 1`` tokens of prompt + future (SGLang requires prompt + ``max_new_tokens``
    to stay below the context length, so one token less than the "hf" loop keeps). Rows are sorted by prompt so the futures of a
    prompt share an engine call (SGLang's prefix cache then computes the prompt once). ``progress(done, total)`` is
    called after each call.
    """
    # SGLang rejects a request whose prompt + max_new_tokens reaches its context length (the "hf" loop allows it).
    n, window, budget = config.n_samples, config.generation_context - config.max_new_tokens - 1, config.max_new_tokens
    horizon = config.horizon_days * 86400.0
    seconds = np.asarray(token_seconds, dtype=np.float64)
    stops = np.zeros(len(seconds), dtype=bool)
    stops[list(stop_ids)] = True
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    rows = [(i, j) for i in order for j in range(n)]
    size = config.generation_batch_size or _FUTURES_PER_CALL
    step = min(config.generation_chunk_tokens or budget, budget)
    results: list[list] = [[None] * n for _ in prompts]
    finished = 0
    for first in range(0, len(rows), size):
        batch = rows[first:first + size]
        futures: list[list[int]] = [[] for _ in batch]
        elapsed = [0.0] * len(batch)
        reasons: list[str | None] = [None] * len(batch)
        for attempt in range(config.max_attempts):
            live = [r for r, reason in enumerate(reasons) if reason is None]
            if not live:
                break
            # The attempt's context is fixed at its start (as before); its max_new_tokens are asked for in chunks of
            # generation_chunk_tokens, with the horizon checked after each, so a future past its horizon stops within
            # one chunk instead of running to the attempt's budget. Chunk 0 keeps the attempt's seed: with chunks of
            # at least max_new_tokens, futures are those of one call per attempt.
            base = {r: (prompts[batch[r][0]][-window:] + futures[r])[-window:] for r in live}
            produced = {r: 0 for r in live}
            stalled: set[int] = set()
            for chunk in range(budget):
                active = [r for r in live if reasons[r] is None and produced[r] < budget and r not in stalled]
                if not active:
                    break
                outputs = engine.generate(
                    input_ids=[base[r] + futures[r][len(futures[r]) - produced[r]:] for r in active],
                    sampling_params=[{
                        "max_new_tokens": min(step, budget - produced[r]), "temperature": config.temperature,
                        "top_p": 1.0, "top_k": -1, "min_p": 0.0, "stop_token_ids": sorted(stop_ids) or None,
                        "sampling_seed": future_seed(seeds[batch[r][0]], batch[r][1],
                                                     attempt if chunk == 0 else f"{attempt}.{chunk}"),
                    } for r in active],
                )
                if len(outputs) != len(active):
                    raise RuntimeError(f"SGLang returned {len(outputs)} outputs for {len(active)} requests")
                for r, output in zip(active, outputs):
                    tokens = _new_tokens(output)
                    if not tokens:
                        stalled.add(r)
                        continue
                    ids = np.asarray(tokens, dtype=np.int64)
                    clock = np.cumsum(np.concatenate(([elapsed[r]], seconds[ids])))[1:]  # the "hf" summation order
                    ended = stops[ids] | (clock > horizon)
                    if ended.any():
                        k = int(np.argmax(ended))
                        reasons[r] = stop_ids[tokens[k]] if stops[ids[k]] else "horizon"
                        tokens = tokens[: k + 1]
                    futures[r] += tokens
                    produced[r] += len(tokens)
                    elapsed[r] = float(clock[len(tokens) - 1])
        for (i, j), tokens, reason in zip(batch, futures, reasons):
            results[i][j] = (tokens, reason or "token_budget")
        finished += sum(1 for _, j in batch if j == n - 1)
        if progress is not None:
            progress(finished, len(prompts))
    return results


def _new_tokens(output: dict) -> list[int]:
    """Generated ids of one SGLang output, including the stop token that ended it (whether or not SGLang trims it)."""
    tokens = [int(t) for t in output["output_ids"]]
    finish = output["meta_info"]["finish_reason"]
    kind = finish.get("type") if finish else None
    if kind == "stop":
        matched = finish.get("matched")
        if not isinstance(matched, int):
            raise RuntimeError(f"SGLang stopped a future on {matched!r}, not a stop token")
        if not tokens or tokens[-1] != matched:
            tokens.append(matched)
    elif kind != "length":
        raise RuntimeError(f"SGLang did not finish a future: {finish}")
    return tokens
