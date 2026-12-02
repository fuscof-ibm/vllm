# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`vllm bench serve` reads spec-decode totals from the server's /metrics.

Counters that share a name prefix with a total (per-position draft tokens,
reached tokens, the adaptive verification confidence counters) must not be
added to it.
"""

import asyncio

import pytest

from vllm.benchmarks.serve import fetch_spec_decode_metrics

pytestmark = pytest.mark.skip_global_cleanup

METRICS = """\
# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 70.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 30.0
vllm:spec_decode_num_verified_tokens_total{engine="0",model_name="m"} 50.0
vllm:spec_decode_num_draft_tokens_per_pos_total{engine="0",model_name="m",position="0"} 10.0
vllm:spec_decode_num_draft_tokens_per_pos_total{engine="0",model_name="m",position="1"} 60.0
vllm:spec_decode_num_verified_tokens_per_pos_total{engine="0",model_name="m",position="0"} 50.0
vllm:spec_decode_num_reached_tokens_per_pos_total{engine="0",model_name="m",position="0"} 40.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="0"} 20.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="1"} 10.0
vllm:spec_decode_confidence_accepted_total{engine="0",model_name="m",position="0",source="estimator"} 20.0
"""  # noqa: E501


class _FakeResponse:
    status = 200

    async def text(self) -> str:
        return METRICS

    async def __aenter__(self) -> "_FakeResponse":
        return self

    async def __aexit__(self, *exc) -> None:
        return None


class _FakeSession:
    def get(self, url: str) -> _FakeResponse:
        assert url.endswith("/metrics")
        return _FakeResponse()


def test_totals_ignore_counters_sharing_their_name_prefix():
    metrics = asyncio.run(
        fetch_spec_decode_metrics("http://server", _FakeSession())  # type: ignore[arg-type]
    )
    assert metrics is not None
    assert metrics.num_drafts == 10
    assert metrics.num_draft_tokens == 70
    assert metrics.num_accepted_tokens == 30
    assert metrics.num_verified_tokens == 50
    assert metrics.accepted_per_pos == {0: 20, 1: 10}
