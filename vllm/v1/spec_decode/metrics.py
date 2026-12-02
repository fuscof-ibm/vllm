# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import prometheus_client

from vllm.config import SpeculativeConfig
from vllm.logger import init_logger
from vllm.v1.metrics.utils import create_metric_per_engine

logger = init_logger(__name__)

# Confidence buckets of width 1 / NUM_CONFIDENCE_BUCKETS for reliability curves.
NUM_CONFIDENCE_BUCKETS = 10


@dataclass(slots=True)
class ConfidenceStats:
    """Adaptive verification confidences graded against the target's verdicts.

    A draft slot is labeled when it was verified and every earlier draft of its
    request was accepted; its label is whether it was accepted. All fields are
    sums over labeled slots since the previous snapshot, indexed by draft
    position unless noted.
    """

    source: str
    labeled: list[float]
    # Σ c, Σ label, Σ c(1 - c) and Σ Bernoulli log-loss of the confidence c.
    predicted: list[float]
    accepted: list[float]
    variance: list[float]
    log_loss: list[float]
    # Σ survival probability over all verified slots: the accepted draft tokens
    # adaptive verification expected.
    predicted_accepted_tokens: float
    # Indexed by confidence bucket, pooled over positions.
    bucket_labeled: list[float]
    bucket_accepted: list[float]


@dataclass(slots=True)
class SpecDecodingStats:
    """Per-step iteration decoding stats from scheduler.

    Each scheduler step, statistics on spec decoding performance are
    aggregated across requests by the scheduler and returned to the
    frontend in EngineCoreOutputs->SchedulerStats.
    """

    num_spec_tokens: int
    num_drafts: int = 0
    num_draft_tokens: int = 0
    num_verified_tokens: int = 0
    num_accepted_tokens: int = 0
    num_accepted_tokens_per_pos: list[int] = field(default_factory=list)
    num_draft_tokens_per_pos: list[int] = field(default_factory=list)
    num_verified_tokens_per_pos: list[int] = field(default_factory=list)
    # Verified drafts whose earlier drafts were all accepted, i.e. the drafts
    # rejection sampling reached.
    num_reached_tokens_per_pos: list[int] = field(default_factory=list)
    confidence_stats: ConfidenceStats | None = None

    @classmethod
    def new(cls, num_spec_tokens: int) -> "SpecDecodingStats":
        return cls(
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens_per_pos=[0] * num_spec_tokens,
            num_draft_tokens_per_pos=[0] * num_spec_tokens,
            num_verified_tokens_per_pos=[0] * num_spec_tokens,
            num_reached_tokens_per_pos=[0] * num_spec_tokens,
        )

    def observe_draft_stats_per_req(
        self,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_verified_tokens: int,
    ):
        self.num_drafts += 1
        self.num_draft_tokens += num_draft_tokens
        self.num_accepted_tokens += num_accepted_tokens
        self.num_verified_tokens += num_verified_tokens
        for i in range(num_verified_tokens):
            self.num_verified_tokens_per_pos[i] += 1
        assert num_accepted_tokens <= self.num_spec_tokens
        for i in range(num_accepted_tokens):
            self.num_accepted_tokens_per_pos[i] += 1
        for i in range(num_draft_tokens):
            self.num_draft_tokens_per_pos[i] += 1
        for i in range(min(num_accepted_tokens + 1, num_verified_tokens)):
            self.num_reached_tokens_per_pos[i] += 1


class SpecDecodingLogging:
    """Aggregate and log spec decoding metrics.

    LoggingStatLogger aggregates per-iteration metrics over a set
    time interval using observe() and then logs them using log()
    before resetting to zero.
    """

    def __init__(self, is_diffusion: bool = False):
        # Diffusion (dLLM) models reuse the spec-decode data path with
        # overloaded semantics, so the raw spec-decode framing (drafts, bonus
        # token, per-position vector) is logged with diffusion-native terms.
        self.is_diffusion = is_diffusion
        self.reset()

    def reset(self):
        self.num_drafts: list[int] = []
        self.num_draft_tokens: list[int] = []
        self.num_verified_tokens: list[int] = []
        self.num_accepted_tokens: list[int] = []
        self.accepted_tokens_per_pos_lists: list[list[int]] = []
        self.last_log_time = time.monotonic()

    def observe(self, spec_decoding_stats: SpecDecodingStats):
        # Stats that only carry a confidence snapshot have nothing to log.
        if spec_decoding_stats.num_drafts == 0:
            return
        self.num_drafts.append(spec_decoding_stats.num_drafts)
        self.num_draft_tokens.append(spec_decoding_stats.num_draft_tokens)
        self.num_verified_tokens.append(spec_decoding_stats.num_verified_tokens)
        self.num_accepted_tokens.append(spec_decoding_stats.num_accepted_tokens)
        self.accepted_tokens_per_pos_lists.append(
            spec_decoding_stats.num_accepted_tokens_per_pos
        )

    def log(self, log_fn=logger.info):
        if not self.num_drafts:
            self.reset()
            return
        num_drafts = np.sum(self.num_drafts)
        num_draft_tokens = np.sum(self.num_draft_tokens)
        num_verified_tokens = np.sum(self.num_verified_tokens)
        num_accepted_tokens = np.sum(self.num_accepted_tokens)
        draft_throughput = 0
        accepted_throughput = 0

        elapsed_time = time.monotonic() - self.last_log_time
        if elapsed_time > 0:
            draft_throughput = num_draft_tokens / elapsed_time
            accepted_throughput = num_accepted_tokens / elapsed_time

        if self.is_diffusion:
            self._log_diffusion(
                log_fn,
                num_denoising_steps=num_drafts,
                num_canvas_tokens=num_draft_tokens,
                num_committed_tokens=num_accepted_tokens,
                committed_throughput=accepted_throughput,
            )
            self.reset()
            return

        draft_acceptance_rate = (
            num_accepted_tokens / num_draft_tokens * 100
            if num_draft_tokens > 0
            else float("nan")
        )

        # Conventionally, mean acceptance length includes the bonus token
        mean_acceptance_length = 1 + (num_accepted_tokens / num_drafts)

        pos_matrix = np.array(self.accepted_tokens_per_pos_lists)
        acceptance_rates = np.sum(pos_matrix, axis=0) / num_drafts
        rates_str = ", ".join(f"{p:.3f}" for p in acceptance_rates)

        log_fn(
            "SpecDecoding metrics: "
            "Mean acceptance length: %.2f, "
            "Accepted throughput: %.2f tokens/s, "
            "Drafted throughput: %.2f tokens/s, "
            "Accepted: %d tokens, "
            "Drafted: %d tokens, "
            "Verified: %d tokens, "
            "Per-position acceptance rate: %s, "
            "Avg Draft acceptance rate: %.1f%%",
            mean_acceptance_length,
            accepted_throughput,
            draft_throughput,
            num_accepted_tokens,
            num_draft_tokens,
            num_verified_tokens,
            rates_str,
            draft_acceptance_rate,
        )
        self.reset()

    def _log_diffusion(
        self,
        log_fn,
        num_denoising_steps: int,
        num_canvas_tokens: int,
        num_committed_tokens: int,
        committed_throughput: float,
    ):
        # Each "draft" is one denoising step that re-evaluates the canvas block
        # and finalizes some of its positions.
        mean_committed_per_step = (
            num_committed_tokens / num_denoising_steps
            if num_denoising_steps > 0
            else float("nan")
        )
        mean_steps_per_canvas = (
            num_canvas_tokens / num_committed_tokens
            if num_committed_tokens > 0
            else float("nan")
        )

        log_fn(
            "DiffusionDecoding metrics: "
            "Committed token throughput: %.2f tokens/s, "
            "Mean denoising steps per canvas: %.2f, "
            "Mean tokens committed per denoising step: %.2f, "
            "Committed: %d tokens, "
            "Denoising steps: %d, "
            "Canvas positions evaluated: %d",
            committed_throughput,
            mean_steps_per_canvas,
            mean_committed_per_step,
            num_committed_tokens,
            num_denoising_steps,
            num_canvas_tokens,
        )


class SpecDecodingProm:
    """Record spec decoding metrics in Prometheus.

    The acceptance rate can be calculated using a PromQL query:

      rate(vllm:spec_decode_num_accepted_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_draft_tokens_total[$interval])

    The mean acceptance length (conventionally including bonus tokens)
    can be calculated using:

      1 + (
      rate(vllm:spec_decode_num_accepted_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_drafts_total[$interval]))

    A per-position acceptance rate vector can be computed using

      vllm:spec_decode_num_accepted_tokens_per_pos_total[$interval] /
      vllm:spec_decode_num_drafts_total[$interval]
    """

    _counter_cls = prometheus_client.Counter

    def __init__(
        self,
        speculative_config: SpeculativeConfig | None,
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
        is_diffusion: bool = False,
        registry: prometheus_client.CollectorRegistry | None = None,
    ):
        # Diffusion (dLLM) models reuse the spec-decode counters but expose them
        # under diffusion-native names; the per-position acceptance vector does
        # not apply, so it is omitted.
        self.is_diffusion = is_diffusion
        self.spec_decoding_enabled = speculative_config is not None or is_diffusion
        if not self.spec_decoding_enabled:
            return

        if registry is not None:
            self._counter_cls = partial(self._counter_cls, registry=registry)

        if is_diffusion:
            counter_specs = [
                ("vllm:diffusion_num_denoising_steps", "Number of denoising steps."),
                (
                    "vllm:diffusion_num_canvas_positions",
                    "Number of canvas positions evaluated.",
                ),
                (
                    "vllm:diffusion_num_committed_tokens",
                    "Number of committed (finalized) tokens.",
                ),
            ]
        else:
            counter_specs = [
                ("vllm:spec_decode_num_drafts", "Number of spec decoding drafts."),
                ("vllm:spec_decode_num_draft_tokens", "Number of draft tokens."),
                ("vllm:spec_decode_num_accepted_tokens", "Number of accepted tokens."),
                (
                    "vllm:spec_decode_num_verified_tokens",
                    "Number of draft tokens verified by the target.",
                ),
            ]

        counters = [
            create_metric_per_engine(
                self._counter_cls(name=name, documentation=doc, labelnames=labelnames),
                per_engine_labelvalues,
            )
            for name, doc in counter_specs
        ]
        # num_drafts/num_draft_tokens/num_accepted_tokens map onto denoising
        # steps/canvas positions/committed tokens in the diffusion path.
        self.counter_spec_decode_num_drafts = counters[0]
        self.counter_spec_decode_num_draft_tokens = counters[1]
        self.counter_spec_decode_num_accepted_tokens = counters[2]
        self.counter_spec_decode_num_verified_tokens = (
            None if is_diffusion else counters[3]
        )

        self.counter_spec_decode_num_accepted_tokens_per_pos: dict[
            int, list[prometheus_client.Counter]
        ] = {}
        self.counter_spec_decode_num_verified_tokens_per_pos: dict[
            int, list[prometheus_client.Counter]
        ] = {}
        self.counter_spec_decode_num_draft_tokens_per_pos: dict[
            int, list[prometheus_client.Counter]
        ] = {}
        self.counter_spec_decode_num_reached_tokens_per_pos: dict[
            int, list[prometheus_client.Counter]
        ] = {}
        self._confidence_counters: dict[str, prometheus_client.Counter] = {}
        self._confidence_children: dict[tuple[int, str], dict[str, list]] = {}
        if not is_diffusion:
            assert speculative_config is not None
            num_spec_tokens = speculative_config.num_speculative_tokens
            pos_labelnames = labelnames + ["position"]

            def per_pos_counter(name: str, doc: str):
                counter = self._counter_cls(
                    name=name, documentation=doc, labelnames=pos_labelnames
                )
                return create_metric_per_engine_and_pos(
                    counter, per_engine_labelvalues, num_spec_tokens
                )

            self.counter_spec_decode_num_accepted_tokens_per_pos = per_pos_counter(
                "vllm:spec_decode_num_accepted_tokens_per_pos",
                "Accepted tokens per draft position.",
            )
            self.counter_spec_decode_num_verified_tokens_per_pos = per_pos_counter(
                "vllm:spec_decode_num_verified_tokens_per_pos",
                "Verified draft tokens per draft position.",
            )
            self.counter_spec_decode_num_draft_tokens_per_pos = per_pos_counter(
                "vllm:spec_decode_num_draft_tokens_per_pos",
                "Draft tokens per draft position.",
            )
            self.counter_spec_decode_num_reached_tokens_per_pos = per_pos_counter(
                "vllm:spec_decode_num_reached_tokens_per_pos",
                "Verified draft tokens per draft position whose earlier drafts "
                "were all accepted.",
            )
            if speculative_config.enable_adaptive_verification:
                self._per_engine_labelvalues = per_engine_labelvalues
                self._confidence_counters = {
                    field_name: self._counter_cls(
                        name=f"vllm:spec_decode_{metric}",
                        documentation=doc,
                        labelnames=labelnames + ["source", *extra],
                    )
                    for field_name, metric, doc, extra in _CONFIDENCE_COUNTER_SPECS
                }

    def observe(self, spec_decoding_stats: SpecDecodingStats, engine_idx: int = 0):
        if not self.spec_decoding_enabled:
            return
        self.counter_spec_decode_num_drafts[engine_idx].inc(
            spec_decoding_stats.num_drafts
        )
        self.counter_spec_decode_num_draft_tokens[engine_idx].inc(
            spec_decoding_stats.num_draft_tokens
        )
        self.counter_spec_decode_num_accepted_tokens[engine_idx].inc(
            spec_decoding_stats.num_accepted_tokens
        )
        if self.counter_spec_decode_num_verified_tokens is not None:
            self.counter_spec_decode_num_verified_tokens[engine_idx].inc(
                spec_decoding_stats.num_verified_tokens
            )
        for pos, counter in enumerate(
            self.counter_spec_decode_num_verified_tokens_per_pos.get(engine_idx, [])
        ):
            counter.inc(spec_decoding_stats.num_verified_tokens_per_pos[pos])
        for pos, counter in enumerate(
            self.counter_spec_decode_num_accepted_tokens_per_pos.get(engine_idx, [])
        ):
            counter.inc(spec_decoding_stats.num_accepted_tokens_per_pos[pos])
        for pos, counter in enumerate(
            self.counter_spec_decode_num_draft_tokens_per_pos.get(engine_idx, [])
        ):
            counter.inc(spec_decoding_stats.num_draft_tokens_per_pos[pos])
        for pos, counter in enumerate(
            self.counter_spec_decode_num_reached_tokens_per_pos.get(engine_idx, [])
        ):
            counter.inc(spec_decoding_stats.num_reached_tokens_per_pos[pos])
        if spec_decoding_stats.confidence_stats is not None:
            self._observe_confidence(spec_decoding_stats.confidence_stats, engine_idx)

    def _observe_confidence(self, stats: ConfidenceStats, engine_idx: int) -> None:
        if not self._confidence_counters:
            return
        # The source is only known once the worker reports it.
        key = (engine_idx, stats.source)
        children = self._confidence_children.get(key)
        if children is None:
            labelvalues = [*self._per_engine_labelvalues[engine_idx], stats.source]
            children = {}
            for field_name, _, _, extra in _CONFIDENCE_COUNTER_SPECS:
                counter = self._confidence_counters[field_name]
                values = getattr(stats, field_name)
                if not extra:
                    children[field_name] = [counter.labels(*labelvalues)]
                elif extra == ["position"]:
                    children[field_name] = [
                        counter.labels(*labelvalues, str(pos))
                        for pos in range(len(values))
                    ]
                else:
                    children[field_name] = [
                        counter.labels(*labelvalues, _bucket_label(b))
                        for b in range(len(values))
                    ]
            self._confidence_children[key] = children
        for field_name, counters in children.items():
            values = getattr(stats, field_name)
            if not isinstance(values, list):
                values = [values]
            for counter, value in zip(counters, values, strict=True):
                counter.inc(value)


# (ConfidenceStats field, metric name suffix, documentation, extra labels)
_CONFIDENCE_COUNTER_SPECS: list[tuple[str, str, str, list[str]]] = [
    (
        "labeled",
        "confidence_labeled",
        (
            "Verified draft tokens whose earlier drafts were all accepted, which "
            "grade the adaptive verification confidence."
        ),
        ["position"],
    ),
    (
        "predicted",
        "confidence_predicted",
        "Sum of confidences over labeled draft tokens.",
        ["position"],
    ),
    (
        "accepted",
        "confidence_accepted",
        "Accepted labeled draft tokens.",
        ["position"],
    ),
    (
        "variance",
        "confidence_variance",
        "Sum of c * (1 - c) over labeled draft tokens with confidence c.",
        ["position"],
    ),
    (
        "log_loss",
        "confidence_log_loss",
        "Sum of the Bernoulli log-loss of the confidence over labeled draft tokens.",
        ["position"],
    ),
    (
        "predicted_accepted_tokens",
        "adaptive_predicted_accepted_tokens",
        (
            "Accepted draft tokens expected by adaptive verification: the sum of "
            "survival probabilities over verified draft tokens."
        ),
        [],
    ),
    (
        "bucket_labeled",
        "confidence_bucket_labeled",
        "Labeled draft tokens per confidence bucket (lower bucket edge).",
        ["bucket"],
    ),
    (
        "bucket_accepted",
        "confidence_bucket_accepted",
        "Accepted labeled draft tokens per confidence bucket (lower bucket edge).",
        ["bucket"],
    ),
]


def _bucket_label(bucket: int) -> str:
    return f"{bucket / NUM_CONFIDENCE_BUCKETS:.1f}"


def create_metric_per_engine_and_pos(
    metric: prometheus_client.Counter,
    per_engine_labelvalues: dict[int, list[object]],
    num_positions: int,
) -> dict[int, list[prometheus_client.Counter]]:
    """Create a labeled metric child for each engine index and position."""
    return {
        idx: [metric.labels(*lv, str(pos)) for pos in range(num_positions)]
        for idx, lv in per_engine_labelvalues.items()
    }
