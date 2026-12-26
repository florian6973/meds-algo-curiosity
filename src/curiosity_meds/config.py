"""Curiosity configuration. Paper = arXiv 2611.15710 (Curiosity-0826-4B), which states that every representation
it does not describe is unchanged from Curiosity-0226-1B (arXiv 2508.12104v3). "Routine" marks defaults the papers
leave unspecified (IMPLEMENTATION_REPORT.md)."""

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

from meds_algorithm import ScalableNNConfig

# Model sizes: (layers, attention heads of 64 dimensions; MLP = 4 x width). small, medium and large are
# Curiosity-0226 S/M/L (2508.12104v3 Table 3: 62M, 119M, 1B parameters at its 7,105-token vocabulary). xlarge is
# Curiosity-0826-4B: 40 layers and ~4.3B parameters (2611.15710 Sec. 3.1); its width is not reported, and 2,560
# (40 heads) is the width that gives ~4.2B parameters at 40 layers.
SIZES = {"small": (6, 12), "medium": (12, 12), "large": (16, 32), "xlarge": (40, 40)}


@dataclass(frozen=True, kw_only=True)
class CuriosityConfig(ScalableNNConfig):
    """Curiosity settings.

    ``size`` preselects the architecture (``SIZES``: small, medium, large, xlarge); ``num_layers`` and
    ``reference_heads`` override its depth and heads. Then ``heads = max(1, round(reference_heads * capacity))``,
    ``hidden = heads * head_dim``, ``intermediate = mlp_ratio * hidden``; depth is not scaled by ``capacity``.
    ``batch_size`` is sequences per device microbatch; ``sequences_per_step`` is reached by gradient accumulation.
    ``dropout`` is Qwen2's attention dropout (Qwen2 has no other dropout).

    Scaling studies (``meds_algorithm.scaling``): ``n_params()`` counts the Qwen2 model's non-embedding parameters
    (every parameter but the tied token embedding, so the papers' counts minus vocabulary x width);
    ``train_flops_per_token`` is 3 x the forward FLOPs: 2 per weight of every matrix multiplication (the tied output
    projection included, the embedding lookup not) plus 4 x layers x context x width for the attention scores and
    their weighted sum. The FLOPs need ``vocabulary_size``, the dataset's fitted vocabulary: ``with_data`` reads it
    from a prepared-data artifact, and pretraining fills it in, so it is not set by hand.
    A budget run (``train_flops_budget``) trains stage 1 only, for ``budget_steps`` optimizer steps of
    ``sequences_per_step`` full windows, under a cosine schedule over exactly those steps; ``max_epochs``, early
    stopping, stage 2 and checkpoints do not apply, and the final weights are kept.
    """

    SCHEDULES: ClassVar[tuple[str, ...]] = ("cosine",)

    # NNConfig: routine defaults (papers: learning rate and batch size were swept, values not given).
    learning_rate: float = 6e-4
    batch_size: int = 8
    weight_decay: float = 0.1

    # Tokenization (dataset-agnostic adaptation, IMPLEMENTATION_REPORT.md). A code, a text result value or an
    # attribute value seen fewer than max(min_code_count, min_code_share x training events) times is rare: a rare code
    # becomes [UNK] (as in the paper), a rare result RESULT//[OTHER], a rare attribute value no token. A code gets the
    # 30 value buckets when it has at least min_bucket_observations numeric values (0826 Sec. 2.3.3: 500). The latest
    # value of each numeric code in each downsample_hours window is kept (0826 Sec. 2.4 does this for vitals; None
    # keeps every value).
    min_code_count: int = 10
    min_code_share: float = 1e-6
    min_bucket_observations: int = 500
    downsample_hours: float | None = 6.0
    # Optional YAML of hierarchy rules: codes a rule matches are split after the rule's matched prefix, on a separator
    # or into character widths, into a head token and depth-tagged sub-tokens (rare parts truncate the code to its
    # known ancestor). None keeps every code whole. Example: curiosity_meds/hierarchies/MIMIC-IV.yaml (ICD 3/2/2).
    hierarchy_file: Path | None = None
    race_column: str | None = "race"
    # Right-censoring (paper Sec. 2.2.2): a record without death is padded with six-month time tokens up to the
    # data cutoff. Cutoff per subject = min(latest training time, last event + follow_up_days); MIMIC-IV records
    # out-of-hospital deaths for one year after the last discharge.
    follow_up_days: float = 365.0

    # Architecture (Qwen2, random initialization).
    size: str = "small"
    num_layers: int | None = None  # None: the size's depth
    reference_heads: int | None = None  # None: the size's heads
    head_dim: int = 64
    mlp_ratio: int = 4
    context_length: int = 8192  # stage 1 (paper Sec. 3)
    # Stage 2 (paper Sec. 3.2): unscaled RoPE, context extended for "1,000 steps followed by 1.5 epochs over the
    # dataset, processing an additional 435.6B tokens" of a 289B-token training split (Appendix B, Table 3). So the
    # 1,000 steps were about 435.6 - 1.5 x 289 = 2B tokens, 0.007 of a pass; both parts are expressed in passes over
    # the training windows, so stage 2 scales with the dataset: ceil((extension_warmup_epochs + extension_epochs) x
    # optimizer steps per pass) steps. A fixed 1,000 steps would be dozens of passes over a small cohort. Both 0
    # disable stage 2. Its micro-batch holds batch_size x context_length / extended_context_length sequences (at
    # least one), as many tokens as in stage 1; gradient accumulation keeps sequences_per_step.
    extended_context_length: int = 16384
    extension_warmup_epochs: float = 0.007
    extension_epochs: float = 1.5

    # Pretraining (stage 1): batch 512 sequences, cosine schedule with 10x decay (0226 paper); rest routine.
    sequences_per_step: int = 512
    max_epochs: int = 20
    early_stopping_patience: int = 2
    warmup_fraction: float = 0.01
    final_lr_ratio: float = 0.1
    gradient_clip: float = 1.0
    device: str = "auto"
    # Directory for pretraining checkpoints, so a killed run (e.g. at a SLURM time limit) resumes: stage 1 saves its
    # whole state after every epoch and, once finished, its kept model; stage 2 saves its state after every pass.
    # A later run continues (or skips a finished stage 1) when the training and tuning tokens, the seed and every
    # stage-1 setting match (batch_size excluded: gradient accumulation keeps the same optimizer steps), with the
    # same result as an uninterrupted run. Kept after a successful run. None: <input_data_dir>/.curiosity-checkpoints,
    # removed once the model is saved (curiosity_meds._default_checkpoint_dir explains the location).
    checkpoint_dir: Path | None = None

    # Generation: 100 futures (chosen by Florent; the paper uses 20-80 per task, 60 for 365-day mortality, Sec. 4.1),
    # up to 4,000 tokens and four retries (the paper's 365-day mortality setting).
    n_samples: int = 100
    # Most futures generated together, across prediction times (routine; speed and memory only). None: as many as
    # fit in about 70% of the available GPU memory (no limit on CPU). An attempt's attention cache takes about
    # (context + max_new_tokens) x layers x 2 x hidden x 2 bytes per future in bf16 (Curiosity-S: 18 KB a token).
    # Draws do not depend on it: each token's random number is a hash of (key seed, future index, step).
    # With generation_backend=sglang: futures per engine call (None: 8,192); SGLang batches inside a call.
    generation_batch_size: int | None = None
    temperature: float = 1.0
    max_new_tokens: int = 4000
    max_attempts: int = 5
    # SGLang only: each attempt's max_new_tokens are asked for in calls of at most this many tokens, and the horizon
    # is checked after each call, so a future that passes its horizon stops within one chunk instead of generating
    # to the end of the attempt. The context the model sees is unchanged; None (or >= max_new_tokens) = one call per
    # attempt, the futures of versions <= 0.1.10.
    generation_chunk_tokens: int | None = 512
    horizon_days: float = 365.0
    # When infer_trajectories is given the task files (MEDS-DEV passes {task_criteria_path}), the horizon becomes
    # max(horizon_days, the task's horizon): the furthest fixed offset after the prediction time that any window of
    # the task's normal form reaches (aces_relaxations), e.g. 1,825 days for a label window 30 + 1,795 days ahead. A
    # task whose windows end at an event, or that is not future-only, keeps horizon_days. max_attempts grows with
    # the horizon (ceil(max_attempts x horizon / horizon_days)), so futures keep the same token budget per day.
    horizon_from_task: bool = True
    # Generation engine (routine; speed only, IMPLEMENTATION_REPORT.md): "hf" runs this package's own loop;
    # "sglang" runs the same procedure (attempts, left-truncated re-prompts, stop tokens, horizon) on SGLang's offline
    # engine, CUDA only. SGLang is not a dependency of this package: see README "SGLang backend". With "sglang", futures
    # are generated to the token budget of each attempt and cut at the horizon afterwards, and draws come from
    # SGLang's sampler (same distribution, other draws than "hf"). sglang_deterministic seeds every future and makes
    # results independent of batching (SGLang's deterministic inference; slower). The two engine settings are passed
    # to SGLang when set: the fraction of GPU memory reserved for weights and KV cache, and the attention kernel.
    generation_backend: str = "hf"
    sglang_deterministic: bool = True
    sglang_mem_fraction_static: float | None = None
    sglang_attention_backend: str | None = None

    # Prediction: probability for a key none of whose futures resolves the task (flagged in unresolved_keys.arrow).
    fallback_probability: float = 0.5

    # Scaling studies: the fitted vocabulary size, for FLOP counts (see above). Filled by with_data and pretraining.
    vocabulary_size: int | None = None
    # Scaling studies: how many context_length-token windows one pass over the prepared train split has (so a budget
    # run's tokens give its epochs: tokens / (train_windows x context_length)). Filled by with_data; informational,
    # never used in training.
    train_windows: int | None = None

    @property
    def layers(self) -> int:
        return self.num_layers if self.num_layers is not None else SIZES[self.size][0]

    @property
    def num_heads(self) -> int:
        heads = self.reference_heads if self.reference_heads is not None else SIZES[self.size][1]
        return max(1, round(heads * self.capacity))

    @property
    def hidden_size(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def runs_stage_2(self) -> bool:
        """Stage 2 (context extension) runs: it has passes to run and this is not a budget run."""
        return bool(self.extension_warmup_epochs or self.extension_epochs) and not self.budget_mode

    @property
    def generation_context(self) -> int:
        """Context available at inference: the extended length when stage 2 runs."""
        return self.extended_context_length if self.runs_stage_2 else self.context_length

    # ---- scaling interface (meds_algorithm.scaling.ScalableNNConfig) -----------------------------------------
    def _vocabulary(self) -> int:
        if self.vocabulary_size is None:
            raise ValueError("FLOP counts need vocabulary_size: use with_data(<prepared data directory>)")
        return self.vocabulary_size

    def with_data(self, prepared_data_dir) -> "CuriosityConfig":
        """This configuration with the dataset values a ``preprocess_data`` artifact gives: ``vocabulary_size`` (from
        ``vocabulary.json``) and, when the artifact has the train split's events, ``train_windows`` (the training
        sequences packed into ``context_length`` windows, as pretraining packs them)."""
        data = Path(prepared_data_dir)
        vocabulary = json.loads((data / "vocabulary.json").read_text())
        config = replace(self, vocabulary_size=len(vocabulary["tokens"]))
        if (data / "events" / "train").is_dir():
            from .curiosity_meds import training_windows

            config = replace(config, train_windows=training_windows(data, self.context_length))
        return config

    def n_params(self) -> int:
        """Qwen2ForCausalLM's non-embedding parameters: per layer q/k/v projections with biases, the attention
        output projection without, a SwiGLU MLP (gate, up, down) and two RMSNorms; and a final RMSNorm. The tied
        token embedding (vocabulary x width) is not counted."""
        h, layers, m = self.hidden_size, self.layers, self.mlp_ratio
        per_layer = 4 * h * h + 3 * h + 3 * m * h * h + 2 * h
        return layers * per_layer + h

    def train_flops_per_token(self, context: int | None = None) -> float:
        context = self.training_context if context is None else context
        h, layers = self.hidden_size, self.layers
        matmul_weights = layers * (4 + 3 * self.mlp_ratio) * h * h + self._vocabulary() * h
        return 3.0 * (2.0 * matmul_weights + 4.0 * layers * context * h)

    @property
    def training_context(self) -> int:
        return self.context_length

    @property
    def shape(self) -> tuple[int, int]:
        return self.hidden_size, self.layers

    def with_shape(self, hidden: int, layers: int) -> "CuriosityConfig":
        """``hidden`` must be a whole number of ``head_dim`` heads; sets ``reference_heads`` and ``num_layers``
        with ``capacity`` 1."""
        if hidden < self.head_dim or hidden % self.head_dim:
            raise ValueError(f"hidden must be a positive multiple of head_dim ({self.head_dim})")
        return replace(self, capacity=1.0, reference_heads=hidden // self.head_dim, num_layers=layers)

    def config_for_params(self, n_params: float, *, aspect: float = 64.0, min_layers: int = 2,
                          max_layers: int = 48) -> "CuriosityConfig":
        """Closest to ``n_params`` (in log) among ``heads`` x ``head_dim`` widths with ``layers = clip(round(width /
        aspect), min_layers, max_layers)``. The default aspect (64) is Curiosity-M's and -XL's width per layer; S
        and L have 128."""
        if n_params <= 0 or aspect <= 0 or not 1 <= min_layers <= max_layers:
            raise ValueError("n_params and aspect must be positive and 1 <= min_layers <= max_layers")
        best, heads = None, 1
        while True:
            hidden = heads * self.head_dim
            candidate = self.with_shape(hidden, int(min(max_layers, max(min_layers, round(hidden / aspect)))))
            count = candidate.n_params()
            error = abs(math.log(count / n_params))
            if best is None or error < best[0]:
                best = (error, candidate)
            if count > 4 * n_params:
                return best[1]
            heads += 1

    def validate(self):
        super().validate()
        if self.size not in SIZES:
            raise ValueError(f"size must be one of {sorted(SIZES)}")
        for name in ("num_layers", "reference_heads"):
            if getattr(self, name) is not None and getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        positive = (
            "head_dim", "mlp_ratio", "sequences_per_step", "max_epochs", "n_samples",
            "max_new_tokens", "max_attempts", "min_bucket_observations", "min_code_count",
        )
        for name in positive:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.generation_batch_size is not None and self.generation_batch_size < 1:
            raise ValueError("generation_batch_size must be positive or None")
        if not 0 <= self.min_code_share < 1:
            raise ValueError("min_code_share must be in [0, 1)")
        if self.sequences_per_step % self.batch_size:
            raise ValueError("sequences_per_step must be a multiple of batch_size")
        if self.extended_context_length < self.context_length:
            raise ValueError("extended_context_length must be at least context_length")
        if self.extension_warmup_epochs < 0 or self.extension_epochs < 0:
            raise ValueError("extension_warmup_epochs and extension_epochs must be nonnegative")
        if self.vocabulary_size is not None and self.vocabulary_size < 1:
            raise ValueError("vocabulary_size must be positive or None")
        if self.train_windows is not None and self.train_windows < 0:
            raise ValueError("train_windows must be non-negative or None")
        if self.generation_chunk_tokens is not None and self.generation_chunk_tokens < 1:
            raise ValueError("generation_chunk_tokens must be positive (or None)")
        if self.generation_context <= self.max_new_tokens:
            raise ValueError("the generation context must exceed max_new_tokens to leave room for the prompt")
        if self.downsample_hours is not None and self.downsample_hours <= 0:
            raise ValueError("downsample_hours must be positive or None")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be nonnegative")
        if not 0 <= self.warmup_fraction < 1 or not 0 < self.final_lr_ratio <= 1:
            raise ValueError("warmup_fraction must be in [0, 1) and final_lr_ratio in (0, 1]")
        if self.gradient_clip <= 0 or self.temperature <= 0 or self.horizon_days <= 0 or self.follow_up_days < 0:
            raise ValueError("gradient_clip, temperature and horizon_days must be positive, follow_up_days nonnegative")
        if not 0 <= self.fallback_probability <= 1:
            raise ValueError("fallback_probability must be in [0, 1]")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        if self.generation_backend not in {"hf", "sglang"}:
            raise ValueError("generation_backend must be hf or sglang")
        if self.generation_backend == "sglang":
            if self.device == "cpu":
                raise ValueError("generation_backend=sglang needs CUDA: set device to auto or cuda")
            if self.sglang_mem_fraction_static is not None and not 0 < self.sglang_mem_fraction_static < 1:
                raise ValueError("sglang_mem_fraction_static must be in (0, 1)")
        elif (self.sglang_mem_fraction_static, self.sglang_attention_backend) != (None, None) or not self.sglang_deterministic:
            raise ValueError("sglang_* settings apply to generation_backend=sglang only")
