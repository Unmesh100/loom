"""Shared pre-norm transformer layer and attention FLOP accounting."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from torch import Tensor, nn

from ..flops import FlopBatch, FlopCount
from .linear import linear_flops

if TYPE_CHECKING:
    from .context import TokenLayout
    from .gqa import Attention, Rotary


def attention_flops(
    batch: FlopBatch,
    *,
    width: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    input_grad: bool,
    window: int | None = None,
    projections: tuple[str, str, str, str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    output_grad: bool = False,
) -> FlopCount:
    """Q/K/V/O projections and the two contractions over visible causal pairs.

    `projections` names the Q, K, V and output LoRA targets. `output_grad`
    marks another adapted input to the output projection, such as a gate.
    """
    q_rank, k_rank, v_rank, o_rank = (
        batch.lora_rank("train_attn", name) for name in projections
    )
    q_width, kv_width = heads * head_dim, kv_heads * head_dim
    q = linear_flops(batch, width, q_width, rank=q_rank, input_grad=input_grad)
    k = linear_flops(batch, width, kv_width, rank=k_rank, input_grad=input_grad)
    v = linear_flops(batch, width, kv_width, rank=v_rank, input_grad=input_grad)
    q_grad, k_grad, v_grad = (bool(p.backward) for p in (q, k, v))
    grad = q_grad or k_grad or v_grad
    pairs = 0
    for n in batch.lengths:
        visible = n if window is None else min(n, window)
        pairs += visible * (visible + 1) // 2 + (n - visible) * visible
    # Each contraction over visible pairs costs one unit forward, as does
    # each input adjoint it needs. The scores need Q and K adjoints, the value
    # product V and the probabilities. Before the first adapted projection,
    # an adapter on only some of Q, K and V needs only some of them.
    unit = 2 * q_width * pairs
    adjoints = q_grad + k_grad + v_grad + (q_grad or k_grad)
    attention = FlopCount(forward=2 * unit, backward_activation=adjoints * unit)
    out = linear_flops(
        batch, q_width, width, rank=o_rank, input_grad=grad or output_grad
    )
    return q + k + v + attention + out


class PreNormLayer[M: nn.Module](nn.Module):
    def __init__(
        self, attention: Attention, mlp: M, norm: Callable[[], nn.Module]
    ) -> None:
        super().__init__()
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = norm()
        self.post_attention_layernorm = norm()

    def forward(self, x: Tensor, tables: Rotary, layout: TokenLayout) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), tables, layout)
        return x + self.mlp(self.post_attention_layernorm(x))
