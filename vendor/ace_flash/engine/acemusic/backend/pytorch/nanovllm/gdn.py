"""Qwen3.5's GatedDeltaNet with an external, fixed-address state.

The released checkpoint alternates three linear-attention layers with one full-attention
layer. `transformers` implements the recurrence with ``causal_conv1d`` for the short
convolution and ``fla``'s chunked / recurrent gated delta rule for the state update; both
packages are installed here (``causal_conv1d 1.7.0``, ``fla 0.6.0``) and both were measured
to capture inside a HIP graph on gfx1200.

Two details matter for correctness against `lm_transformers.py`:

* the decay is ``-exp(A_log.float()) * softplus(a.float() + dt_bias)``, computed in float32
  from the bfloat16 parameters, exactly as Transformers does;
* the output norm is ``weight * rms(y) * silu(z)`` with ``weight`` initialised to one (not the
  ``1 + weight`` of the backbone's RMSNorm) and the gate evaluated in float32.

Without ``fla`` or ``causal_conv1d`` the layer runs on a Torch implementation of the same
formulas, which is what makes the backend start on a machine whose ROCm wheels lack them.

The decode step does not use ``fla`` at all: it runs ``_gdn_decode_kernel`` below, one
program per (head, value block), which reads the head's ``[key_dim, value_dim]`` float32
state, updates it in place and applies its gate in a single launch, followed by one
``_gated_norm_kernel`` launch for ``weight * rms(y) * silu(z)``. The Torch chain this
replaces cost about 2.7 ms of a 15 ms token on gfx1200, because a dozen eager operators
materialised the 1 MiB state of every visit several times over; the two kernels run in
about 0.45 ms, and remove ~750 nodes from the captured graph.
"""

import os
from importlib.util import find_spec

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Qwen35RMSNormGated, fuse

try:
    import triton
    import triton.language as tl
except ImportError:  # a build without Triton keeps the Torch recurrence
    triton = None

# Value columns per program in the fused decode recurrence. A head's state is
# ``[key_dim, value_dim]`` float32 and splitting the value axis is what puts more than one
# program per head on the card; eight measured fastest on gfx1200 (four is a shorter
# reduction but half the workgroups, sixteen doubles the registers per lane).
GDN_BV = int(os.environ.get("ACEMUSIC_NANOVLLM_GDN_BV", "8"))
GDN_WARPS = int(os.environ.get("ACEMUSIC_NANOVLLM_GDN_WARPS", "1"))
# The fused step is the default; ``ACEMUSIC_NANOVLLM_GDN_FUSED=0`` restores the Torch chain
# so the two can be compared on the same song.
GDN_FUSED = os.environ.get("ACEMUSIC_NANOVLLM_GDN_FUSED", "1") not in ("", "0")
# Transformers' ``softplus`` switches to the identity above this argument.
SOFTPLUS_THRESHOLD = 20.0


def _kernels():
    """The fused convolution and recurrence when their packages import, else None."""
    conv_fn = conv_update = chunk = recurrent = None
    if find_spec("causal_conv1d") is not None:
        try:
            from causal_conv1d import causal_conv1d_fn, causal_conv1d_update

            conv_fn, conv_update = causal_conv1d_fn, causal_conv1d_update
        except Exception:
            conv_fn = conv_update = None
    if find_spec("fla") is not None:
        try:
            from fla.ops.gated_delta_rule import (
                chunk_gated_delta_rule,
                fused_recurrent_gated_delta_rule,
            )

            chunk, recurrent = chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        except Exception:
            chunk = recurrent = None
    return conv_fn, conv_update, chunk, recurrent


_CONV_FN, _CONV_UPDATE, _CHUNK, _RECURRENT = _kernels()


def kernel_names():
    """What actually runs, for the worker's start-up log."""
    return {
        "conv": "causal_conv1d" if _CONV_FN is not None else "torch",
        "delta": "fla" if _CHUNK is not None else "torch",
        "step": "triton" if triton is not None and GDN_FUSED else "torch",
    }


def _torch_recurrent(query, key, value, g, beta, initial_state=None, output_final_state=False, **_):
    """The single-token gated delta rule, in float32, exactly as Transformers computes it.

    ``fla``'s ``fused_recurrent_gated_delta_rule`` runs the same recurrence in bfloat16 and
    was measured to disagree with Transformers' float32 step by cosine 0.9992 over 29
    tokens (Transformers itself reaches 0.99995). Because every one of the 24 linear-attention
    visits of a step consumes the previous state, that difference compounds across 32 visits
    and eventually changes the sampled token, so decode uses this implementation instead.

    The formulas are `torch_recurrent_gated_delta_rule` of
    ``transformers/models/qwen3_5/modeling_qwen3_5.py``, including its ``l2norm`` with the
    ``1e-6`` epsilon and its ``1 / sqrt(head_dim)`` query scaling.
    """
    dtype = query.dtype
    batch, length, k_heads, k_dim = key.shape
    v_heads, v_dim = value.shape[-2:]
    if k_heads != v_heads:
        query = query.repeat_interleave(v_heads // k_heads, dim=2)
        key = key.repeat_interleave(v_heads // k_heads, dim=2)
    query, key, value, beta, decay = (
        tensor.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for tensor in (query, key, value, beta, g)
    )
    query = query * torch.rsqrt((query * query).sum(-1, keepdim=True) + 1e-6)
    key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + 1e-6)
    query = query / (query.shape[-1] ** 0.5)

    state = (
        torch.zeros(batch, v_heads, k_dim, v_dim, dtype=torch.float32, device=key.device)
        if initial_state is None
        else initial_state.float()
    )
    out = torch.zeros_like(value)
    for index in range(length):
        q, k, v = query[:, :, index], key[:, :, index], value[:, :, index]
        state = state * decay[:, :, index].exp()[..., None, None]
        delta = (v - (state * k.unsqueeze(-1)).sum(dim=-2)) * beta[:, :, index].unsqueeze(-1)
        state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, index] = (state * q.unsqueeze(-1)).sum(dim=-2)
    out = out.transpose(1, 2).contiguous().to(dtype)
    return out, (state if output_final_state else None)


if triton is not None:

    @triton.jit
    def _gdn_decode_kernel(
        mixed_ptr,
        beta_ptr,
        a_ptr,
        out_ptr,
        state_ptr,
        A_log_ptr,
        dt_bias_ptr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        BV: tl.constexpr,
        EPS: tl.constexpr,
        QSCALE: tl.constexpr,
        THRESHOLD: tl.constexpr,
        INPUT_DTYPE: tl.constexpr,
        OUTPUT_DTYPE: tl.constexpr,
        ROUND_BETA: tl.constexpr,
    ):
        """One token of the gated delta rule, in float32, state updated in place.

        Program ``(head, block)`` owns a ``[KD, BV]`` slice of that head's recurrent state and
        touches no other program's columns, so the 1 MiB of float32 state a visit holds is
        read once and written once. Everything the rule needs is computed here in float32:
        the Q/K L2 norm with the ``1e-6`` epsilon, ``beta`` (rounded the way
        ``torch.sigmoid`` rounds a bfloat16 tensor, which is what the reference chain fed the
        rule) and ``decay = -exp(A_log) * softplus(a + dt_bias)``.
        """
        head = tl.program_id(0)
        block = tl.program_id(1)
        k_off = tl.arange(0, KD)
        v_off = block * BV + tl.arange(0, BV)

        q = tl.load(mixed_ptr + head * KD + k_off).to(tl.float32)
        k = tl.load(mixed_ptr + K_OFF + head * KD + k_off).to(tl.float32)
        v = tl.load(mixed_ptr + V_OFF + head * VD + v_off).to(tl.float32)

        # An IEEE square root and a divide, not the hardware reciprocal estimate: the delta
        # rule consumes this state 24 times per token, so a rounded rsqrt would compound.
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, axis=0) + EPS)) * QSCALE
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=0) + EPS))

        beta = 1.0 / (1.0 + tl.exp(-tl.load(beta_ptr + head).to(tl.float32)))
        if ROUND_BETA:
            beta = beta.to(INPUT_DTYPE).to(tl.float32)

        argument = tl.load(a_ptr + head).to(tl.float32) + tl.load(dt_bias_ptr + head).to(tl.float32)
        softplus = tl.where(argument > THRESHOLD, argument, tl.log(1.0 + tl.exp(tl.minimum(argument, THRESHOLD))))
        decay = tl.exp(-tl.exp(tl.load(A_log_ptr + head).to(tl.float32)) * softplus)

        tile = state_ptr + (head * KD + k_off)[:, None] * VD + v_off[None, :]
        state = tl.load(tile) * decay
        delta = (v - tl.sum(state * k[:, None], axis=0)) * beta
        state = state + k[:, None] * delta[None, :]
        tl.store(tile, state)
        tl.store(out_ptr + head * VD + v_off, tl.sum(state * q[:, None], axis=0).to(OUTPUT_DTYPE))

    @triton.jit
    def _gated_norm_kernel(
        y_ptr, z_ptr, weight_ptr, out_ptr, VD: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr, DTYPE: tl.constexpr
    ):
        """``weight * rms(y) * silu(z)`` for one head row, rounding as the reference does.

        ``F.rms_norm`` returns the layer dtype, so the normalised value is rounded before the
        gate multiplies it, and ``F.silu(z.float()).to(dtype)`` is rounded before the product
        — the two roundings of the unfused chain, in the same order.
        """
        head = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < VD
        base = head * VD
        y = tl.load(y_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(tl.where(mask, y * y, 0.0), axis=0) / VD
        weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (y * (1.0 / tl.sqrt(variance + EPS)) * weight).to(DTYPE).to(tl.float32)
        gate = tl.load(z_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        mixed = (gate * tl.sigmoid(gate)).to(DTYPE).to(tl.float32)
        tl.store(out_ptr + base + cols, (normed * mixed).to(DTYPE), mask=mask)


def fused_decode(mixed, beta, a, z, state, A_log, dt_bias, weight, eps, dtype):
    """One decode row of a GDN visit: the recurrence, then its gated norm, in two launches.

    ``mixed`` is the convolution output of this token, ``[conv_dim]``, holding
    ``[query | key | value]``; ``beta`` and ``a`` are the two scalar projections of the visit;
    ``z`` is the gate row, ``[heads, value_dim]``; ``state`` is this visit's float32
    recurrence, ``[1, heads, key_dim, value_dim]``, which the kernel updates in place.
    Returns the normalised output row, ``[heads * value_dim]``, in ``dtype``.
    """
    heads, value_dim = z.shape[-2], z.shape[-1]
    key_dim = state.shape[-2]
    bias_rows = heads * key_dim
    out = torch.empty((1, 1, heads, value_dim), dtype=dtype, device=z.device)
    _gdn_decode_kernel[(heads, triton.cdiv(value_dim, GDN_BV))](
        mixed,
        beta,
        a,
        out,
        state,
        A_log,
        dt_bias,
        KD=key_dim,
        VD=value_dim,
        K_OFF=bias_rows,
        V_OFF=2 * bias_rows,
        BV=GDN_BV,
        EPS=1e-6,
        QSCALE=float(key_dim) ** -0.5,
        THRESHOLD=SOFTPLUS_THRESHOLD,
        INPUT_DTYPE=tl.bfloat16 if dtype is torch.bfloat16 else tl.float16,
        OUTPUT_DTYPE=tl.bfloat16 if dtype is torch.bfloat16 else tl.float16,
        ROUND_BETA=True,
        num_warps=GDN_WARPS,
    )
    block = triton.next_power_of_2(value_dim)
    normed = torch.empty((heads * value_dim,), dtype=dtype, device=z.device)
    _gated_norm_kernel[(heads,)](
        out,
        z,
        weight,
        normed,
        VD=value_dim,
        BLOCK=block,
        EPS=eps,
        DTYPE=tl.bfloat16 if dtype is torch.bfloat16 else tl.float16,
        num_warps=max(1, block // 128),
    )
    return normed.view(1, 1, heads * value_dim)


class NativeGatedDeltaNet(nn.Module):
    """One linear-attention layer, with the checkpoint's parameter names."""

    def __init__(self, config, kernels=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.activation = config.hidden_act

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
            padding=self.conv_kernel_size - 1,
        )
        self.norm = Qwen35RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        if kernels is None:
            kernels = _CONV_FN, _CONV_UPDATE, _CHUNK, _RECURRENT
        self._conv_fn, self._conv_update, self._chunk, self._recurrent = kernels
        # The fused step assumes one key head per value head, which is what Qwen3.5 ships, a
        # key dimension ``tl.arange`` can cover, and a value dimension the block divides. Any
        # other shape takes the Torch chain instead of failing to compile.
        self.fused_step = (
            triton is not None
            and GDN_FUSED
            and self.num_k_heads == self.num_v_heads
            and self.head_v_dim % GDN_BV == 0
            and self.head_k_dim & (self.head_k_dim - 1) == 0
        )
        self.projected = None

    def combine(self):
        """Fold the four projections into one, for the reason in ``Qwen35MLP``.

        All four read the same normalized activation and are all needed before the recurrence
        runs, so one 8 224-row matrix replaces three called for their width and two for sixteen
        rows each — the narrowest pair could never fill the card on its own.
        """
        self.rows = [self.conv_dim, self.value_dim, self.num_v_heads, self.num_v_heads]
        self.projected = fuse((self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a))
        del self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a

    def forward(self, hidden, *, cache, slot, decode):
        """``hidden`` is ``[1, length, width]``; ``cache`` holds this visit's state."""
        length = hidden.shape[1]
        if self.projected is None:
            raw_mixed, raw_z = self.in_proj_qkv(hidden), self.in_proj_z(hidden)
            raw_beta, raw_a = self.in_proj_b(hidden), self.in_proj_a(hidden)
        else:
            raw_mixed, raw_z, raw_beta, raw_a = self.projected(hidden).split(self.rows, dim=-1)
        mixed = raw_mixed.transpose(1, 2)
        z = raw_z.reshape(1, length, -1, self.head_v_dim)

        conv_state = cache.conv_state(slot)
        rec_state = cache.rec_state(slot)
        if decode and length == 1 and self.fused_step:
            # The steady step: one launch for the convolution, one for the delta rule with its
            # gate, one for the gated norm. The gate's own arithmetic runs inside the kernel,
            # so ``beta`` and ``decay`` are never materialised.
            mixed = self._update_conv(mixed, conv_state)
            return self.out_proj(
                fused_decode(
                    mixed.reshape(mixed.shape[1]),
                    raw_beta.reshape(-1),
                    raw_a.reshape(-1),
                    z.reshape(self.num_v_heads, self.head_v_dim),
                    rec_state,
                    self.A_log,
                    self.dt_bias,
                    self.norm.weight,
                    self.norm.eps,
                    hidden.dtype,
                )
            )

        beta = raw_beta.sigmoid()
        a = raw_a
        # float32 decay, as Transformers computes it: a bf16 A_log would make the gate -inf.
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        if decode:
            # One token is the steady step; a verification block is several tokens deep and
            # needs the same depthwise window, so the convolution reads the state plus every
            # new column at once instead of one column at a time.
            mixed = self._update_conv(mixed, conv_state) if length == 1 else self._extend_conv(mixed, conv_state)
            # Always the float32 step for a single token: see ``_torch_recurrent`` for the
            # measurement that makes this the accurate choice over fla's fused kernel. That
            # kernel is a Python loop over the sequence, though, so a block of nine rows costs
            # nine times the launches. A block therefore takes the chunked rule the prefill
            # already uses, so a verified row and the same row in a prefill agree.
            rule = self._chunk if (length > 1 and self._chunk is not None) else _torch_recurrent
            core, last = rule(
                *self._split(mixed),
                g=g,
                beta=beta,
                initial_state=rec_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            conv_state.copy_(F.pad(mixed, (self.conv_kernel_size - 1, 0))[:, :, -(self.conv_kernel_size - 1) :])
            mixed = self._conv(mixed)
            rule = self._chunk if self._chunk is not None else _torch_recurrent
            core, last = rule(
                *self._split(mixed),
                g=g,
                beta=beta,
                initial_state=rec_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        if last is not None:
            rec_state.copy_(last)
        # The torch fallback computes in float32; the fused kernels already return the input
        # dtype. Either way the projection that follows expects the layer's dtype.
        core = core.to(hidden.dtype)

        core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(core.reshape(1, length, -1))

    def _split(self, mixed):
        query, key, value = mixed.transpose(1, 2).split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        return (
            query.reshape(1, -1, self.num_k_heads, self.head_k_dim),
            key.reshape(1, -1, self.num_k_heads, self.head_k_dim),
            value.reshape(1, -1, self.num_v_heads, self.head_v_dim),
        )

    def _conv(self, mixed):
        if self._conv_fn is not None:
            return self._conv_fn(mixed, self.conv1d.weight.squeeze(1), None, activation=self.activation)
        return F.silu(self.conv1d(mixed)[:, :, : mixed.shape[-1]])

    def _update_conv(self, mixed, conv_state):
        if self._conv_update is not None:
            return self._conv_update(mixed, conv_state, self.conv1d.weight.squeeze(1), None, self.activation)
        joined = torch.cat([conv_state, mixed], dim=-1).to(self.conv1d.weight.dtype)
        conv_state.copy_(joined[:, :, -conv_state.shape[-1] :])
        out = F.conv1d(joined, self.conv1d.weight, None, groups=self.conv_dim)
        return F.silu(out[:, :, -mixed.shape[-1] :])

    def _extend_conv(self, mixed, conv_state):
        """The same window over ``length`` new columns; the state becomes its last columns.

        ``causal_conv1d_update`` takes one column, so a verification block uses the grouped
        convolution directly: the state followed by the block is exactly the input the
        single-column kernel would have seen over those steps.
        """
        joined = torch.cat([conv_state, mixed], dim=-1).to(self.conv1d.weight.dtype)
        conv_state.copy_(joined[:, :, -conv_state.shape[-1] :])
        out = F.conv1d(joined, self.conv1d.weight, None, groups=self.conv_dim)
        return F.silu(out[:, :, -mixed.shape[-1] :])
