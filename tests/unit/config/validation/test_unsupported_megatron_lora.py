# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
"""Unsupported combinations of Megatron LoRA and rollout generation."""

import pytest
from pydantic import BaseModel

from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.unsupported_checks.policy import check_policy

_COLOCATED = {
    "backend": "megatron",
    "colocated": {"enabled": True},
    "mcore_generation_config": {},
}
_SEPARATE_MODEL = {
    **_COLOCATED,
    "mcore_generation_config": {"transformer_impl": "inference_optimized"},
}
_SLOTS = {
    **_COLOCATED,
    "mcore_generation_config": {
        "transformer_impl": "inference_optimized",
        "num_lora_slots": 2,
    },
}
_OTHER_LAYOUT = {
    **_COLOCATED,
    "mcore_generation_config": {"expert_model_parallel_size": 2},
}


class _Config(BaseModel):
    policy: dict
    teacher: dict | None = None


def _policy(generation, lora=True, **megatron_cfg):
    return {
        "megatron_cfg": {
            "enabled": True,
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "expert_model_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "context_parallel_size": 1,
            "sequence_parallel": False,
            "transformer_impl": "transformer_engine",
            "peft": {"enabled": lora},
            **megatron_cfg,
        },
        "generation": generation,
    }


def _blockwise_fp8(enabled):
    return {"enabled": enabled, "fp8_param": True, "fp8_recipe": "blockwise"}


@pytest.mark.parametrize(
    "policy, message",
    [
        (
            _policy({"backend": "vllm", "refit_transport": "nccl_reshard"}),
            "nccl_reshard",
        ),
        (
            _policy({"backend": "vllm"}, fp8_cfg=_blockwise_fp8(True)),
            "blockwise FP8",
        ),
        (
            _policy({**_COLOCATED, "colocated": {"enabled": False}}),
            "non-colocated",
        ),
        (_policy(_OTHER_LAYOUT), "another parallel layout"),
        (_policy(_SLOTS), "num_lora_slots"),
        (
            _policy(
                _SEPARATE_MODEL, tensor_model_parallel_size=2, sequence_parallel=True
            ),
            "TP>1",
        ),
    ],
)
def test_lora_rollouts_that_would_miss_the_adapters_are_refused(policy, message):
    """Without the check rollouts come from the base model, or the workers fail late."""
    with pytest.raises(ValueError, match=message):
        check_policy(_Config(policy=policy), entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize(
    "policy, teacher",
    [
        # a check on the backend alone would refuse the layout that shares the model
        (_policy(_COLOCATED), None),
        # the inference model gets its own copy of the adapters
        (_policy(_SEPARATE_MODEL), None),
        # fp8_param without fp8 leaves ordinary parameters
        (_policy({"backend": "vllm"}, fp8_cfg=_blockwise_fp8(False)), None),
        # a teacher inherits a generation section but generates nothing
        (_policy(_COLOCATED, lora=False), _policy(_SEPARATE_MODEL)),
    ],
    ids=["shared-model", "separate-model", "fp8-off", "lora-teacher"],
)
def test_lora_rollouts_that_get_the_adapters_are_accepted(policy, teacher):
    check_policy(
        _Config(policy=policy, teacher=teacher), entrypoint=EntryPoint.DISTILLATION
    )
