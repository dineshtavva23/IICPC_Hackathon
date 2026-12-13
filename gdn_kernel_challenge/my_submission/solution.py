"""Our submission: the five Gated DeltaNet kernels (part 1) and the backbone (part 2).

Kernels live in gdn_opt/, one module per kernel family; the backbone is gdn_opt/backbone.py.
"""
from gdn_opt.conv import conv1d_decode as _conv1d_decode, conv1d_prefill as _conv1d_prefill
from gdn_opt.gdn_decode import gdn_decode as _gdn_decode
from gdn_opt.gdn_prefill import gdn_prefill as _gdn_prefill
from gdn_opt.rmsnorm import gated_rmsnorm as _gated_rmsnorm


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    return _conv1d_prefill(x, weight)


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    return _conv1d_decode(x, conv_state, weight)


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    return _gdn_prefill(qkv, a, b, A_log, dt_bias)


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (update in place) -> o [B,H,D] bf16."""
    return _gdn_decode(qkv, a, b, A_log, dt_bias, state)


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    return _gated_rmsnorm(x, z, weight, eps)


# ---------------------------------------------------------------------------------------------------------------
# Part 2: our backbone (gdn_opt/backbone.py): fused projections, fp16 tensor-core matmuls on pre-Ampere GPUs, our
# kernels in the five slots, and CUDA-graph decode steps.
from gdn_opt.backbone import Backbone  # noqa: E402,F401
