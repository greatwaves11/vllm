# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A stacked parameter that received only some of its shards must be reported.

`track_weights_loading` diffs parameter names, so `qkv_proj.weight` counts as
loaded once any one shard is written. These tests pin the shard-level check
that closes that gap for `QKVParallelLinear` and `MergedColumnParallelLinear`.
"""

import pytest
import torch
from torch import nn

from vllm.config import LoadConfig
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

HIDDEN = 8
HEAD = 2

pytestmark = [pytest.mark.cpu_test, pytest.mark.usefixtures("dist_init")]


def shard(shape: tuple[int, ...], shard_id) -> torch.Tensor:
    weight = torch.ones(shape)
    weight.shard_id = shard_id
    return weight


def load(layer: nn.Module, *weights: tuple[str, torch.Tensor]) -> set[str]:
    return set(layer.load_weights(weights))


def make_qkv(total_num_heads: int = 2) -> QKVParallelLinear:
    return QKVParallelLinear(HIDDEN, HEAD, total_num_heads, total_num_kv_heads=1)


Q = ("weight", shard((2 * HEAD, HIDDEN), "q"))
K = ("weight", shard((HEAD, HIDDEN), "k"))
V = ("weight", shard((HEAD, HIDDEN), "v"))


def test_qkv_reports_shards_the_checkpoint_never_filled():
    layer = make_qkv()
    load(layer, Q)
    assert layer.pop_missing_shards() == ["weight.k", "weight.v"]

    load(layer, Q, K, V)
    assert layer.pop_missing_shards() == []


def test_qkv_stacked_on_disk_fills_every_shard():
    layer = make_qkv()
    load(layer, ("weight", torch.ones(4 * HEAD, HIDDEN)))
    assert layer.pop_missing_shards() == []


def test_record_is_per_load_so_a_reload_cannot_coast_on_the_first():
    layer = make_qkv()
    load(layer, Q, K, V)
    assert layer.pop_missing_shards() == []

    load(layer, K, V)
    assert layer.pop_missing_shards() == ["weight.q"]


def test_each_parameter_is_checked_on_its_own():
    """A complete weight must not hide a bias that is missing a shard."""
    layer = make_qkv()
    load(layer, Q, K, V, ("bias", shard((2 * HEAD,), "q")))
    assert layer.pop_missing_shards() == ["bias.k", "bias.v"]


def test_shard_with_no_rows_is_never_expected():
    """Cross-attention kv_proj is a QKV layer with zero query heads."""
    layer = make_qkv(total_num_heads=0)
    load(layer, K, V)
    assert layer.pop_missing_shards() == []


def test_unknown_shard_id_is_rejected():
    with pytest.raises(ValueError, match="should be one of"):
        make_qkv().validate_shard_id("x")


def test_merged_column_tuple_shard_is_one_span():
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4, 4], bias=False)
    load(layer, ("weight", shard((8, HIDDEN), (0, 1))))
    assert layer.pop_missing_shards() == ["weight.2"]

    load(
        layer, ("weight", shard((8, HIDDEN), (0, 1))), ("weight", shard((4, HIDDEN), 2))
    )
    assert layer.pop_missing_shards() == []


@pytest.mark.parametrize("loader_name", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("shard_id", [None, (0, 1)])
def test_merged_fused_checkpoint_excludes_output_padding(loader_name, shard_id):
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4], bias=False, padding_size=3)
    expected = torch.arange(8 * HIDDEN, dtype=layer.weight.dtype).reshape(8, HIDDEN)
    with torch.no_grad():
        layer.weight.fill_(float("nan"))

    getattr(layer, loader_name)(layer.weight, expected, shard_id)

    torch.testing.assert_close(layer.weight[:8], expected, rtol=0, atol=0)
    assert not layer.weight[8:].any()
    assert layer.pop_missing_shards() == []


def test_merged_padding_does_not_hide_a_missing_checkpoint_shard():
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4], bias=False, padding_size=3)
    load(layer, ("weight", shard((4, HIDDEN), 0)))
    assert layer.pop_missing_shards() == ["weight.1"]
    with pytest.raises(ValueError, match="should be one of"):
        layer.validate_shard_id(2)


@pytest.mark.parametrize("padding_size", [0, 3])
def test_merged_checkpoint_bias_keeps_output_padding_zero(padding_size):
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4], padding_size=padding_size)
    weight = torch.arange(8 * HIDDEN, dtype=layer.weight.dtype).reshape(8, HIDDEN)
    bias = torch.arange(8, dtype=layer.bias.dtype)
    with torch.no_grad():
        layer.weight.fill_(float("nan"))
        layer.bias.fill_(float("nan"))

    load(layer, ("weight", weight), ("bias", bias))

    torch.testing.assert_close(layer.weight[:8], weight, rtol=0, atol=0)
    torch.testing.assert_close(layer.bias[:8], bias, rtol=0, atol=0)
    assert not layer.weight[8:].any()
    assert not layer.bias[8:].any()
    assert layer.pop_missing_shards() == []


def test_minimax_m3_qkv_with_indexer_loads_all_shards():
    layer = MinimaxM3QKVParallelLinearWithIndexer(
        HIDDEN,
        HEAD,
        total_num_heads=2,
        total_num_kv_heads=1,
        total_num_index_heads=1,
        index_head_size=HEAD,
    )
    index_q = ("weight", shard((HEAD, HIDDEN), "index_q"))
    index_k = ("weight", shard((HEAD, HIDDEN), "index_k"))
    load(layer, Q, K, V, index_q, index_k)
    assert layer.pop_missing_shards() == []


def test_loader_lists_missing_shards_as_weights_not_loaded():
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.qkv_proj = make_qkv()
    loaded = {f"layer.qkv_proj.{name}" for name in load(model.layer.qkv_proj, Q)}

    loader = DefaultModelLoader(LoadConfig())
    with pytest.raises(ValueError, match="not initialized from checkpoint") as exc:
        loader.track_weights_loading(model, loaded)
    assert "'layer.qkv_proj.weight.k'" in str(exc.value)
    assert "'layer.qkv_proj.weight.v'" in str(exc.value)


@pytest.mark.parametrize("defer_processing", [False, True])
@pytest.mark.parametrize("padding_size", [0, 3])
def test_layerwise_reload_rejects_missing_fused_shard_and_recovers(
    defer_processing: bool, padding_size: int
):
    """Regression test for #77960: layerwise reload must reject a partially
    loaded MergedColumnParallelLinear / QKVParallelLinear instead of zeroing or
    corrupting the missing slice, restore saved kernel tensors, and allow a
    subsequent complete reload to succeed."""
    from types import SimpleNamespace

    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    model = nn.Module()
    model.gate_up_proj = MergedColumnParallelLinear(
        HIDDEN, [4, 4], bias=False, padding_size=padding_size
    )
    model.qkv_proj = make_qkv()

    gate0 = torch.full((4, HIDDEN), 2.0)
    up0 = torch.full((4, HIDDEN), 3.0)
    model.gate_up_proj.weight.weight_loader(model.gate_up_proj.weight, gate0, 0)
    model.gate_up_proj.weight.weight_loader(model.gate_up_proj.weight, up0, 1)
    load(model.qkv_proj, Q, K, V)
    # Intentionally do NOT call pop_missing_shards() here to verify
    # initialize_layerwise_reload clears cold-start shard records.

    orig_ptr = model.gate_up_proj.weight.data_ptr()
    orig_snapshot = model.gate_up_proj.weight.detach().clone()
    cfg = SimpleNamespace(dtype=model.gate_up_proj.weight.dtype)

    record_metadata_for_reloading(model)
    initialize_layerwise_reload(model, defer_processing=defer_processing)

    # Supply only up_proj (shard 1), omitting gate_proj (shard 0), plus all of qkv.
    up1 = torch.full((4, HIDDEN), 7.0)
    model.gate_up_proj.weight.weight_loader(model.gate_up_proj.weight, up1, 1)
    load(model.qkv_proj, Q, K, V)

    with pytest.raises(ValueError, match=r"missing fused parameter shard.*weight\.0"):
        finalize_layerwise_reload(model, cfg)

    # Kernel tensor address and pre-reload gate_up_proj values remain intact.
    assert not model.gate_up_proj.weight.is_meta
    assert model.gate_up_proj.weight.data_ptr() == orig_ptr
    assert torch.equal(model.gate_up_proj.weight, orig_snapshot)

    # Subsequent complete reload succeeds cleanly.
    gate2 = torch.full((4, HIDDEN), 11.0)
    up2 = torch.full((4, HIDDEN), 13.0)
    initialize_layerwise_reload(model, defer_processing=defer_processing)
    model.gate_up_proj.weight.weight_loader(model.gate_up_proj.weight, gate2, 0)
    model.gate_up_proj.weight.weight_loader(model.gate_up_proj.weight, up2, 1)
    load(model.qkv_proj, Q, K, V)
    finalize_layerwise_reload(model, cfg)

    assert model.gate_up_proj.weight.data_ptr() == orig_ptr
    assert torch.equal(model.gate_up_proj.weight[:4], gate2)
    assert torch.equal(model.gate_up_proj.weight[4:8], up2)
    if padding_size:
        assert not model.gate_up_proj.weight[8:].any()


@pytest.mark.parametrize("padding_size", [0, 3])
def test_direct_reload_rejects_missing_fused_shard_and_recovers(padding_size: int):
    """Direct reload must also reject a fused parameter when one of its
    checkpoint shards is missing, and recover on a subsequent full reload."""
    from types import SimpleNamespace

    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        finish_direct_reload,
        track_loaded_params,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    class _FusedMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = MergedColumnParallelLinear(
                HIDDEN, [4, 4], bias=False, padding_size=padding_size
            )

        def load_weights(self, weights):
            loaded = set()
            for name, tensor in weights:
                shard_id = 0 if "gate_proj" in name else 1
                self.gate_up_proj.weight.weight_loader(
                    self.gate_up_proj.weight, tensor, shard_id
                )
                loaded.add("gate_up_proj.weight")
            return loaded

    cfg = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False,
        quantization=None,
        dtype=torch.float32,
    )
    dev = torch.device("cpu")
    model = _FusedMLP()
    track_loaded_params(model)
    gate0 = torch.full((4, HIDDEN), 2.0)
    up0 = torch.full((4, HIDDEN), 3.0)
    model.load_weights([("gate_proj.weight", gate0), ("up_proj.weight", up0)])
    process_weights_after_loading(model, cfg, dev)
    orig_ptr = model.gate_up_proj.weight.data_ptr()

    begin_direct_reload(model)
    up1 = torch.full((4, HIDDEN), 5.0)
    model.load_weights([("up_proj.weight", up1)])
    with pytest.raises(
        RuntimeError, match=r"fused parameter shard.*gate_up_proj\.weight\.0"
    ):
        finish_direct_reload(model, cfg, dev)

    # Full reload repairs the model at the original storage address.
    gate2 = torch.full((4, HIDDEN), 9.0)
    up2 = torch.full((4, HIDDEN), 11.0)
    begin_direct_reload(model)
    model.load_weights([("gate_proj.weight", gate2), ("up_proj.weight", up2)])
    finish_direct_reload(model, cfg, dev)
    assert model.gate_up_proj.weight.data_ptr() == orig_ptr
    assert torch.equal(model.gate_up_proj.weight[:4], gate2)
    assert torch.equal(model.gate_up_proj.weight[4:8], up2)
