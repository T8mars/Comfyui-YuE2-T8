"""Backbone layers of the Flash loop, written to reproduce Transformers' Qwen3.5 arithmetic.

`transformers`' ``Qwen3_5RMSNorm`` stores a zero-centred weight (``1 + weight``), its
``Qwen3_5RMSNormGated`` stores a plain weight and multiplies by ``silu(gate)`` in float32,
and its rotary table applies to the first ``head_dim * partial_rotary_factor`` dimensions
with a half-split rotation. The formulas here follow ``modeling_qwen3_5.py`` line for line so
that this backend's logits can be compared with the portable Transformers runtime by cosine
similarity instead of by eye.
"""

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:  # the bfloat16 path does not need it
    triton = None


# Columns per program in the fused activation. One row of 6 144 values becomes six programs,
# so a decode step still fills the card instead of running one workgroup per layer.
SILU_BLOCK = 1024
# The widest normalised row the add+norm kernel handles in one program (hidden is 2 048).
NORM_BLOCK = 4096


if triton is not None:

    @triton.jit
    def _add_norm_kernel(
        residual_ptr,
        x_ptr,
        weight_ptr,
        total_ptr,
        normed_ptr,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        EPS: tl.constexpr,
        BETA: tl.constexpr,
        INPUT_DTYPE: tl.constexpr,
    ):
        """``total = residual + x`` (rounded to the layer dtype) and its RMSNorm, one row.

        The variance is taken from the *rounded* sum, which is what ``F.rms_norm`` receives
        when the add runs as a separate kernel, so the fused output is that same tensor.
        """
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < WIDTH
        base = row.to(tl.int64) * WIDTH
        total = tl.load(residual_ptr + base + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(
            x_ptr + base + cols, mask=mask, other=0.0
        ).to(tl.float32)
        total = total.to(INPUT_DTYPE)
        tl.store(total_ptr + base + cols, total, mask=mask)
        x = total.to(tl.float32)
        variance = tl.sum(tl.where(mask, x * x, 0.0), axis=0) / WIDTH
        inv = tl.rsqrt(variance + EPS)
        weight = (tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32) + BETA).to(INPUT_DTYPE).to(tl.float32)
        tl.store(normed_ptr + base + cols, (x * inv * weight).to(INPUT_DTYPE), mask=mask)

    @triton.jit
    def _silu_mul_kernel(
        gate_ptr, up_ptr, out_ptr, gate_stride, up_stride, out_stride, WIDTH: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < WIDTH
        gate = tl.load(gate_ptr + row * gate_stride + cols, mask=mask, other=0.0)
        up = tl.load(up_ptr + row * up_stride + cols, mask=mask, other=0.0)
        # Round the activation to the layer dtype before the product: that is the order the
        # two-kernel chain (silu, then mul) rounds in, so the fused result matches it.
        x = gate.to(tl.float32)
        value = (x * tl.sigmoid(x)).to(gate.dtype)
        product = value.to(tl.float32) * up.to(tl.float32)
        tl.store(out_ptr + row * out_stride + cols, product.to(out_ptr.dtype.element_ty), mask=mask)


class Qwen35RMSNorm(nn.Module):
    """Zero-centred RMSNorm: the weight is added to one, as Transformers' Qwen3.5 does.

    ``F.rms_norm`` runs this as one fused kernel and accumulates in float32 internally, so
    the arithmetic matches Transformers' explicit ``x.float()`` chain without paying for it:
    upcast, ``pow``, ``mean``, ``rsqrt`` and two multiplies were 28 % of a decode step's GPU
    time when they ran as separate kernels. ``add_norm`` additionally folds the residual add
    of the previous sublayer into the same launch.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        # The released weight is zero-centred. Adding one is one elementwise kernel over 2 048
        # values per token, which is nothing next to the norm itself.
        weight = (self.weight + 1.0).to(x.dtype)
        return F.rms_norm(x, (x.shape[-1],), weight, self.eps)

    def add_norm(self, residual, x):
        """``(residual + x, rms_norm(residual + x))`` in one launch for the decode row.

        The add rounds to the layer dtype before the norm reads it, which is the value the
        separate kernels produce; the variance is taken from those rounded values, as
        ``F.rms_norm`` does on a bfloat16 input. The fused reduction reproduces
        ``F.rms_norm``'s float32 result exactly for a single row — a decode step — which is
        the only shape that runs per token. A prefill keeps the two library kernels: there
        the reduction order of a long batch differs by one rounding step, and a prefill has
        no per-token launch cost to save.
        """
        width = x.shape[-1]
        rows = x.numel() // width if width else 0
        if (
            triton is None
            or residual.shape != x.shape
            or width > NORM_BLOCK
            or rows != 1
            or not residual.is_contiguous()
            or not x.is_contiguous()
        ):
            total = residual + x
            return total, self(total)
        total = torch.empty_like(x)
        normed = torch.empty_like(x)
        block = triton.next_power_of_2(width)
        _add_norm_kernel[(rows,)](
            residual,
            x,
            self.weight,
            total,
            normed,
            WIDTH=width,
            BLOCK=block,
            EPS=self.eps,
            BETA=1.0,
            INPUT_DTYPE=(tl.bfloat16 if x.dtype is torch.bfloat16 else tl.float16),
            num_warps=max(1, block // 256),
        )
        return total, normed


class Qwen35RMSNormGated(nn.Module):
    """The GatedDeltaNet output norm: ``weight * rms(x) * silu(gate)``.

    Same fused norm as the backbone's, then one multiply by the float32 sigmoid gate, which
    Transformers evaluates in float32 — the gate is small (2048 values per token) so keeping
    that upcast costs nothing.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden, gate):
        normed = F.rms_norm(hidden, (hidden.shape[-1],), self.weight.to(hidden.dtype), self.eps)
        return normed * F.silu(gate.float()).to(hidden.dtype)


class Qwen35MLP(nn.Module):
    """``down(silu(gate(x)) * up(x))`` of the released checkpoint."""

    def __init__(self, width, intermediate):
        super().__init__()
        self.intermediate = intermediate
        self.gate_proj = nn.Linear(width, intermediate, bias=False)
        self.up_proj = nn.Linear(width, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, width, bias=False)
        self.projected = None

    def combine(self):
        """Fold the gate and up halves into one projection.

        A decode step is bound by the weight bytes it streams, and every kernel pays a ramp
        before it fills the card. These two matrices read the same activation and feed the same
        multiply, so the step reads one 12 288-row matrix instead of two of 6 144: the same
        rows, in the same order, halved the kernel count. ``quant.py`` calls this before it
        packs anything, and a quantized checkpoint is fused the same way after loading.
        """
        self.projected = fuse([self.gate_proj, self.up_proj])
        del self.gate_proj, self.up_proj

    def forward(self, x):
        if self.projected is None:
            return self.down_proj(silu_mul(self.gate_proj(x), self.up_proj(x)))
        gate, up = self.projected(x).split(self.intermediate, dim=-1)
        return self.down_proj(silu_mul(gate, up))


def silu_mul(gate, up):
    """``silu(gate) * up`` in one launch, reading a merged projection's halves in place.

    ``gate`` and ``up`` are often views of one projection's output, so the kernel takes each
    row's stride instead of a contiguous copy; a prefill's ``[length, 2 * intermediate]``
    result is therefore read where it was written.
    """
    width = gate.shape[-1]
    if triton is None or width == 0 or gate.numel() != gate.shape[-2] * width or up.shape[-1] != width:
        return F.silu(gate) * up
    rows = gate.shape[-2]
    out = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    block = min(SILU_BLOCK, triton.next_power_of_2(width))
    _silu_mul_kernel[(rows, triton.cdiv(width, block))](
        gate, up, out, gate.stride(-2), up.stride(-2), out.stride(-2), WIDTH=width, BLOCK=block, num_warps=4
    )
    return out


def fuse(parts):
    """The projections that read one activation, concatenated along their output rows.

    ``quant.py`` packs the linear layers for the decode step, so ``combine`` meets either the
    bfloat16 matrices or the packed ones. Both concatenate the same rows in the same order,
    which is why the logits do not move; mixing the two storages is refused rather than
    silently dequantized.
    """
    parts = list(parts)
    if all(type(part) is nn.Linear for part in parts):
        return merged(torch.cat([part.weight for part in parts], dim=0))
    from .quant import merged_packed

    return merged_packed(parts)


def merged(weight):
    """A bias-free linear layer holding ``weight``, on its device and in its dtype."""
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return layer


class RotaryEmbedding(nn.Module):
    """The half of Qwen3.5's rotary table that the attention layers rotate.

    ``transformers`` builds ``dim // 2`` inverse frequencies, then concatenates the resulting
    cosines to fill ``dim`` columns. Storing the half table and rotating the two halves of the
    query separately is the same arithmetic with two 32-column tensors instead of one 64-column
    tensor, which is what ``apply`` below relies on.
    """

    def __init__(self, head_dim, rotary_dim, max_position, theta, dtype, device):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
        positions = torch.arange(max_position, dtype=torch.float32, device=device)
        angles = positions[:, None] * inv_freq[None, :]
        self.register_buffer("cos", angles.cos().to(dtype), persistent=False)
        self.register_buffer("sin", angles.sin().to(dtype), persistent=False)
        self.rotary_dim = rotary_dim

    def forward(self, positions):
        """``positions`` [batch, length] -> cos/sin [batch, length, rotary_dim // 2]."""
        return self.cos[positions], self.sin[positions]


def apply_rope(x, cos, sin):
    """Rotate the leading ``2 * cos.shape[-1]`` columns of ``[batch, heads, length, dim]``."""
    half = cos.shape[-1]
    x_rot, x_pass = x[..., :half], x[..., half : 2 * half]
    rotated = torch.cat((x_rot * cos - x_pass * sin, x_pass * cos + x_rot * sin), dim=-1)
    if x.shape[-1] > 2 * half:
        rotated = torch.cat((rotated, x[..., 2 * half :]), dim=-1)
    return rotated


if triton is not None:

    @triton.jit
    def _qk_norm_rope_gate_kernel(
        q_gate_ptr,
        k_ptr,
        q_out_ptr,
        k_out_ptr,
        gate_out_ptr,
        q_weight_ptr,
        k_weight_ptr,
        cos_ptr,
        sin_ptr,
        q_gate_stride_t,
        k_stride_t,
        cos_stride_t,
        sin_stride_t,
        num_q_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        rotary_dim: tl.constexpr,
        half_rotary: tl.constexpr,
        eps: tl.constexpr,
        norm_beta: tl.constexpr,
        INPUT_DTYPE: tl.constexpr,
        HEAD_BLOCK: tl.constexpr,
        ROT_HALF_BLOCK: tl.constexpr,
        HAS_PASS: tl.constexpr,
    ):
        """Q/K RMSNorm, partial half-split RoPE and the gate copy in one launch.

        One program per (token, head), modelled on vLLM's ``fused_qk_rmsnorm_rope_gate``:
        the query rows carry their gate next to each head's ``head_dim``, so the gate is a
        copy, and only the layer's ``rotary_dim`` leading columns rotate (Qwen3.5 rotates
        25 %). The rounding follows this runtime's unfused chain — normalise in float32,
        round to bf16, then rotate with one rounding per multiply — so the fused result is
        the value the three separate kernels produced.
        """
        token = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        is_k = head >= num_q_heads
        local_head = tl.where(is_k, head - num_q_heads, head)
        if is_k:
            in_base = k_ptr + token * k_stride_t + local_head * head_dim
            w_ptr = k_weight_ptr
            out_base = k_out_ptr + token * (num_kv_heads * head_dim) + local_head * head_dim
        else:
            in_base = q_gate_ptr + token * q_gate_stride_t + local_head * 2 * head_dim
            w_ptr = q_weight_ptr
            out_base = q_out_ptr + token * (num_q_heads * head_dim) + local_head * head_dim

        offs = tl.arange(0, HEAD_BLOCK)
        mask = offs < head_dim
        x = tl.load(in_base + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / head_dim
        inv = tl.rsqrt(var + eps)

        # The zero-centred weight is added in float32 and rounded to the layer dtype, which
        # is the value ``F.rms_norm`` is handed today.
        rot = tl.arange(0, ROT_HALF_BLOCK)
        rot_mask = rot < half_rotary
        w_rot1 = (
            (tl.load(w_ptr + rot, mask=rot_mask, other=0.0).to(tl.float32) + norm_beta).to(INPUT_DTYPE).to(tl.float32)
        )
        w_rot2 = (
            (tl.load(w_ptr + half_rotary + rot, mask=rot_mask, other=0.0).to(tl.float32) + norm_beta)
            .to(INPUT_DTYPE)
            .to(tl.float32)
        )

        if HAS_PASS:
            w = (tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + norm_beta).to(INPUT_DTYPE).to(tl.float32)
            x_pass = (x * inv * w).to(INPUT_DTYPE).to(tl.float32)
            pass_mask = mask & (offs >= rotary_dim)
            tl.store(out_base + offs, x_pass, mask=pass_mask)

        # Only the rotary half is normalised again on a narrower block, mirroring vLLM: the
        # reload is L1-resident.
        x1 = tl.load(in_base + rot, mask=rot_mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_base + half_rotary + rot, mask=rot_mask, other=0.0).to(tl.float32)
        x1 = (x1 * inv * w_rot1).to(INPUT_DTYPE).to(tl.float32)
        x2 = (x2 * inv * w_rot2).to(INPUT_DTYPE).to(tl.float32)
        cos = tl.load(cos_ptr + token * cos_stride_t + rot, mask=rot_mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + token * sin_stride_t + rot, mask=rot_mask, other=0.0).to(tl.float32)
        # One rounding per multiply, as the bf16 elementwise chain rounds.
        p1 = (x1 * cos).to(INPUT_DTYPE).to(tl.float32)
        p2 = (x2 * sin).to(INPUT_DTYPE).to(tl.float32)
        p3 = (x2 * cos).to(INPUT_DTYPE).to(tl.float32)
        p4 = (x1 * sin).to(INPUT_DTYPE).to(tl.float32)
        tl.store(out_base + rot, (p1 - p2).to(INPUT_DTYPE), mask=rot_mask)
        tl.store(out_base + half_rotary + rot, (p3 + p4).to(INPUT_DTYPE), mask=rot_mask)

        if not is_k:
            # The gate sits right after this head's query rows; copy it verbatim.
            gate_in = in_base + head_dim
            gate_out = gate_out_ptr + token * (num_q_heads * head_dim) + local_head * head_dim
            gate = tl.load(gate_in + offs, mask=mask, other=0.0)
            tl.store(gate_out + offs, gate, mask=mask)


def qk_norm_rope_gate(gated, key, q_norm, k_norm, cos, sin, *, heads, kv_heads, head_dim, rotary_dim):
    """The three Q/K kernels of one attention layer as one launch.

    ``gated`` is ``[batch, length, heads, 2 * head_dim]`` — per head ``[query | gate]`` — and
    may be a view of the merged q/k/v projection, so its row stride is passed explicitly.
    Returns ``(query, key, gate)`` shaped ``[batch, length, heads, head_dim]``,
    ``[batch, length, kv_heads, head_dim]`` and ``[batch, length, heads * head_dim]``.

    Falls back to the unfused chain when Triton is missing, so the arithmetic has one
    definition per path and a CPU run still works.
    """
    batch, length = gated.shape[0], gated.shape[1]
    if triton is None or gated.shape[-1] != heads * 2 * head_dim or key.shape[-1] != kv_heads * head_dim:
        query, gate = gated.view(batch, length, heads, 2 * head_dim).chunk(2, -1)
        gate = gate.reshape(batch, length, -1)
        query = apply_rope(q_norm(query).transpose(1, 2), cos, sin).transpose(1, 2)
        key = apply_rope(k_norm(key.view(batch, length, kv_heads, head_dim)).transpose(1, 2), cos, sin).transpose(1, 2)
        return query, key.view(batch, length, kv_heads, head_dim), gate

    tokens = batch * length
    dtype = gated.dtype
    table_cos = cos.reshape(-1, cos.shape[-1]).contiguous()
    table_sin = sin.reshape(-1, sin.shape[-1]).contiguous()
    half = table_cos.shape[-1]
    query = torch.empty((tokens, heads * head_dim), dtype=dtype, device=gated.device)
    keyed = torch.empty((tokens, kv_heads * head_dim), dtype=dtype, device=gated.device)
    gate = torch.empty((tokens, heads * head_dim), dtype=dtype, device=gated.device)
    _qk_norm_rope_gate_kernel[(tokens, heads + kv_heads)](
        gated,
        key,
        query,
        keyed,
        gate,
        q_norm.weight,
        k_norm.weight,
        table_cos,
        table_sin,
        gated.stride(1),
        key.stride(1),
        table_cos.stride(0),
        table_sin.stride(0),
        num_q_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        rotary_dim=2 * half,
        half_rotary=half,
        eps=q_norm.eps,
        norm_beta=1.0,
        INPUT_DTYPE=tl.bfloat16 if dtype is torch.bfloat16 else tl.float16,
        HEAD_BLOCK=triton.next_power_of_2(head_dim),
        ROT_HALF_BLOCK=triton.next_power_of_2(half),
        HAS_PASS=2 * half < head_dim,
        num_warps=max(1, triton.next_power_of_2(head_dim) // 64),
    )
    return (
        query.view(batch, length, heads, head_dim),
        keyed.view(batch, length, kv_heads, head_dim),
        gate.view(batch, length, heads * head_dim),
    )


def _cos_sin(cos, sin):
    """The table rows for the flattened token order, ``[tokens, half]`` each."""
    return (cos.reshape(-1, cos.shape[-1]).contiguous(), sin.reshape(-1, sin.shape[-1]).contiguous())


def default_rope_theta(config):
    rope = getattr(config, "rope_parameters", None) or {}
    return rope.get("rope_theta", 10_000_000.0)


def partial_rotary_factor(config):
    rope = getattr(config, "rope_parameters", None) or {}
    return rope.get("partial_rotary_factor", 1.0)


def rotary_dim(head_dim, config):
    return max(int(head_dim * partial_rotary_factor(config)) // 2 * 2, 2)


def head_dim_of(config):
    return getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads


__all__ = [
    "Qwen35RMSNorm",
    "Qwen35RMSNormGated",
    "Qwen35MLP",
    "RotaryEmbedding",
    "apply_rope",
    "default_rope_theta",
    "rotary_dim",
    "head_dim_of",
    "merged",
    "fuse",
    "qk_norm_rope_gate",
    "silu_mul",
]
