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

"""The mapping from megatron_cfg.peft to Megatron-LM's LoRAConfig."""

from types import SimpleNamespace

import pytest

pytest.importorskip("megatron.training.peft")

from nemo_rl.models.megatron.peft import configure_lora

pytestmark = pytest.mark.mcore


def _lora(**layout):
    cfg = SimpleNamespace(model=SimpleNamespace(peft=None))
    peft = {
        "enabled": True,
        "target_modules": ["linear_qkv"],
        "exclude_modules": [],
        "dim": 8,
        "alpha": 16,
        "dropout": 0.0,
        "dropout_position": "post",
        "lora_A_init_method": "kaiming",
        "lora_B_init_method": "zero",
        "a2a_experimental": False,
        "lora_dtype": None,
        **layout,
    }
    configure_lora(
        cfg,
        {
            "megatron_cfg": {"peft": peft},
            "generation": {"backend": "vllm", "lora_refit_mode": "merged"},
        },
    )
    return cfg.model.peft


def test_adapter_layout_reaches_the_lora_config_of_a_policy_with_generation():
    """A dropped layout key trains fused q/k/v adapters or fully shared expert adapters without an error."""
    lora = _lora(split_qkv_adapters=True, experts_shared_outer_loras=True)

    assert lora.canonical_qkv_projections is True
    assert lora.experts_shared_outer_loras is True


def test_absent_layout_keys_keep_megatron_lm_defaults():
    lora = _lora()

    assert lora.canonical_qkv_projections is False
    assert lora.experts_shared_outer_loras is False
    assert lora.share_expert_adapters is True


@pytest.mark.parametrize("separate", [False, True])
def test_separate_gate_and_up_reach_the_lora_config(separate):
    """A dropped key trains one fused gate/up adapter where two were asked for."""
    lora = _lora(
        experts_shared_outer_loras=True, experts_shared_outer_separate_gate_up=separate
    )

    assert lora.experts_shared_outer_separate_gate_up is separate


def test_warm_start_refuses_the_other_gate_up_layout(monkeypatch):
    """The two layouts store different widths: the mismatch must name the setting, before tensors load."""
    from nemo_rl.models.megatron import peft

    saved = SimpleNamespace(
        peft=_lora(
            experts_shared_outer_loras=True, experts_shared_outer_separate_gate_up=True
        )
    )
    monkeypatch.setattr(peft, "require_native_checkpoint_metadata", lambda path: None)
    monkeypatch.setattr(peft, "checkpoint_directory", lambda path: path)
    monkeypatch.setattr(
        "megatron.bridge.conversion.checkpoint.load_model_config",
        lambda path: (saved, None),
    )
    peft.validate_adapter_checkpoint("donor", saved.peft)
    with pytest.raises(ValueError, match="experts_shared_outer_separate_gate_up"):
        peft.validate_adapter_checkpoint(
            "donor", _lora(experts_shared_outer_loras=True)
        )
