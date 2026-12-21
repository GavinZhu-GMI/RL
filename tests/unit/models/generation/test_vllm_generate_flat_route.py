# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""/tinkercloud/v1/generate answers with flat per-token logprobs: the request's
SamplingParams and cache_salt reach the engine intact, output_kind is forced to
FINAL_ONLY, each choice carries {"content": [{"logprob": x}]} with non-finite
values floored to -9999, prompt logprobs are a flat list with None at 0.

Every engine call the routes make runs on the engine loop. Here the test's own
loop plays the engine loop and requests come from another thread, as uvicorn's
do in the worker."""

import asyncio
import math
import threading

import pytest

# The marker deselects after the module is imported: skip the collection where
# vllm is not installed.
pytest.importorskip("vllm")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from vllm.logprobs import Logprob  # noqa: E402
from vllm.outputs import CompletionOutput, RequestOutput  # noqa: E402
from vllm.sampling_params import RequestOutputKind  # noqa: E402

from nemo_rl.models.generation.vllm.tinkercloud_routes import (  # noqa: E402
    CLAMPED_LOGPROB,
    register_tinkercloud_routes,
)
from nemo_rl.models.generation.vllm.vllm_worker_async import (  # noqa: E402
    _AsyncLLMHTTPClient,
)

pytestmark = pytest.mark.vllm


class FakeEngine:
    model_config = "model-config"
    renderer = "renderer"
    input_processor = "input-processor"
    vllm_config = "vllm-config"

    def __init__(self):
        self.calls = []
        self.threads = []

    async def generate(self, prompt, params, request_id, **kwargs):
        self.threads.append(threading.get_ident())
        self.calls.append((prompt, params))
        if prompt["prompt_token_ids"] == [999]:
            raise ValueError("prompt too long")
        outputs = [
            CompletionOutput(
                index=i,
                text="",
                token_ids=[10 + i, 11],
                cumulative_logprob=None,
                logprobs=[
                    {10 + i: Logprob(-0.5 - i), 3: Logprob(-0.1)},
                    {11: Logprob(-math.inf)},
                ],
                finish_reason="length",
            )
            for i in reversed(range(params.n))
        ]
        prompt_logprobs = None
        if params.prompt_logprobs is not None:
            prompt_logprobs = [None] + [
                {t: Logprob(-1.0 - i), 5: Logprob(-9.0)}
                for i, t in enumerate(prompt["prompt_token_ids"][1:])
            ]
        yield RequestOutput(
            request_id=request_id,
            prompt=None,
            prompt_token_ids=prompt["prompt_token_ids"],
            prompt_logprobs=prompt_logprobs,
            outputs=outputs,
            finished=True,
        )

    async def abort(self, request_id):
        self.threads.append(threading.get_ident())


class FakeWorker:
    def __init__(self):
        self.update_ok = True
        self.resets = 0
        self.threads = []

    async def update_weights_from_collective_async(self):
        self.threads.append(threading.get_ident())
        return self.update_ok

    async def reset_prefix_cache_async(self):
        self.threads.append(threading.get_ident())
        self.resets += 1


def make_routes(serves_refit=True):
    """(post, engine, worker, engine_thread); call from a running test loop,
    which plays the engine loop. post sends from another thread."""
    engine_loop = asyncio.get_running_loop()
    engine, worker = FakeEngine(), FakeWorker()
    app = FastAPI()
    register_tinkercloud_routes(
        app,
        _AsyncLLMHTTPClient(engine, engine_loop, flat_logprobs=False),
        worker,
        engine_loop,
        serves_refit=serves_refit,
    )
    client = TestClient(app)

    async def post(path, json=None):
        return await asyncio.to_thread(client.post, path, json=json)

    return post, engine, worker, threading.get_ident()


@pytest.mark.asyncio
async def test_flat_logprobs_per_choice_and_params_reach_the_engine():
    post, engine, _, engine_thread = make_routes()
    body = {
        "token_ids": [1, 2, 3],
        "cache_salt": "m@3",
        "sampling_params": {
            "n": 2,
            "seed": 11,
            "max_tokens": 5,
            "temperature": 0.7,
            "stop_token_ids": [9],
            "logprobs": 0,
            "detokenize": False,
        },
    }
    r = await post("/tinkercloud/v1/generate", json=body)
    assert r.status_code == 200, r.text
    choices = sorted(r.json()["choices"], key=lambda c: c["index"])
    assert [c["token_ids"] for c in choices] == [[10, 11], [11, 11]]
    flat = [[e["logprob"] for e in c["logprobs"]["content"]] for c in choices]
    assert flat == [[-0.5, CLAMPED_LOGPROB], [-1.5, CLAMPED_LOGPROB]]  # -inf -> floor
    assert choices[0]["finish_reason"] == "length"
    assert r.json()["prompt_logprobs"] is None
    ((prompt, sp),) = engine.calls
    assert prompt["prompt_token_ids"] == [1, 2, 3] and prompt["cache_salt"] == "m@3"
    assert (sp.n, sp.seed, sp.max_tokens, sp.temperature) == (2, 11, 5, 0.7)
    assert sp.stop_token_ids == [9] and sp.logprobs == 0 and sp.detokenize is False
    assert sp.output_kind is RequestOutputKind.FINAL_ONLY  # forced by the route
    # Catches a route that calls the engine from the HTTP thread: AsyncLLM's
    # request state belongs to the engine loop.
    assert engine.threads == [engine_thread]


@pytest.mark.asyncio
async def test_prompt_logprobs_are_flat_with_none_at_position_zero():
    post, _, _, _ = make_routes()
    body = {
        "token_ids": [1, 2, 3],
        "sampling_params": {"max_tokens": 1, "prompt_logprobs": 1, "detokenize": False},
    }
    r = await post("/tinkercloud/v1/generate", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["prompt_logprobs"] == [None, -1.0, -2.0]


@pytest.mark.asyncio
async def test_whole_vocab_logprobs_cover_any_top_k():
    # catches: logprobs=-1 (vLLM's whole vocab) read as fewer than k entries and refused
    post, _, _, _ = make_routes()
    body = {
        "token_ids": [1, 2, 3],
        "topk_sample_logprobs": 2,
        "sampling_params": {"max_tokens": 2, "logprobs": -1, "detokenize": False},
    }
    r = await post("/tinkercloud/v1/generate", json=body)
    assert r.status_code == 200, r.text
    (choice,) = r.json()["choices"]
    assert choice["logprobs"]["content"][0]["top_logprobs"] == [
        {"token": 3, "logprob": -0.1},
        {"token": 10, "logprob": -0.5},
    ]


@pytest.mark.asyncio
async def test_invalid_requests_are_rejected_before_the_engine_and_engine_errors_are_400():
    post, engine, _, _ = make_routes()
    r = await post(
        "/tinkercloud/v1/generate",
        json={"token_ids": [1], "sampling_params": {"max_tokens": 0}},
    )
    assert r.status_code == 422 and engine.calls == []
    r = await post("/tinkercloud/v1/generate", json={"sampling_params": {}})  # schema
    assert r.status_code == 422 and engine.calls == []
    # the engine raises on its own loop; the error crosses back to the route
    r = await post(
        "/tinkercloud/v1/generate",
        json={"token_ids": [999], "sampling_params": {"max_tokens": 1}},
    )
    assert r.status_code == 400 and "prompt too long" in r.json()["error"]


@pytest.mark.asyncio
async def test_refit_routes_run_the_worker_methods_on_the_engine_loop():
    post, _, worker, engine_thread = make_routes()
    r = await post("/tinkercloud/v1/update_weights_from_collective")
    assert r.status_code == 200 and r.json() == {"ok": True}
    worker.update_ok = False
    r = await post("/tinkercloud/v1/update_weights_from_collective")
    assert r.json() == {"ok": False}
    r = await post("/tinkercloud/v1/reset_prefix_cache")
    assert r.status_code == 200 and r.json() == {"ok": True} and worker.resets == 1
    # Catches a refit route that awaits the worker's coroutine on the HTTP loop,
    # where it would reach the engine core beside the engine loop's own calls.
    assert worker.threads == [engine_thread] * 3


@pytest.mark.asyncio
async def test_refit_routes_refuse_when_frontends_share_the_socket():
    # catches: a refit POST that lands on a child frontend, which does not own the engine
    post, _, worker, _ = make_routes(serves_refit=False)
    for path in (
        "/tinkercloud/v1/update_weights_from_collective",
        "/tinkercloud/v1/reset_prefix_cache",
    ):
        r = await post(path)
        assert r.status_code == 501 and "http_api_server_count=1" in r.json()["error"]
    assert worker.threads == [] and worker.resets == 0
