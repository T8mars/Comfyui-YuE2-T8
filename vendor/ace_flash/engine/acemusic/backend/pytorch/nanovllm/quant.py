"""Weight-only int8 or int4 for the decode step: fewer bytes to read, one Triton kernel.

A batch-one token step is a GEMV per projection, so it is bound by how many bytes of weight
the card must read. The released checkpoint is bfloat16 — 3.63 GiB for the 24 physical layers
plus 1.21 GiB more for the second core visit — and the decode step reads it at about 130 GB/s,
which is why a bf16 step costs 28 ms on this card. Storing each linear layer at 8 or 4 bits
cuts those bytes by 2x or 4x; the measured cost is in ``backend/README.md``.

Two sources of packed weights are supported, and both use the same kernels:

* a compressed-tensors checkpoint written by LLM Compressor (``pack-quantized``, W4A16 or
  W8A16), read through ``compressed_tensors``' own unpacker exactly as vLLM's WNA16 scheme
  does, then re-packed into the nibble order the decode kernel reads;
* the runtime packing of a bfloat16 checkpoint (``ACEMUSIC_NANOVLLM_BITS=4``/``8``), which
  remains for platforms and models that have no quantized checkpoint yet.

bitsandbytes is not used here. Its int8 path quantizes *activations* as well, packs them per
row, and then falls back to dequantizing the whole weight matrix for small batches, which is
three times the traffic of bfloat16 at batch one — the wrong trade for this loop. torchao's
int4 weight-only needs ``mslk``, which is Metal-only.

The prefill keeps the old arithmetic: a prefill has many rows to multiply, and dequantizing
into a scratch buffer is a rounding error next to the FFN cost, so it runs ``F.linear`` on
temporarily dequantized weights. Only the decode step — the one that runs per token for a
whole song — takes the packed kernel.

Four bits cost accuracy: near-tied logits can flip, and the looped core applies the same 16
layers twice per token, so an error compounds where a plain transformer's would not.
``src/tests/test_lm_nanovllm.py`` pins the cosine of a 60-token greedy run against the bf16 path.
"""

import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:  # a build without Triton keeps the bf16 weights
    triton = None

# Rows per program. 16 measured fastest on this card: 8 and 32 both read the same bytes but
# end the pass with a different number of programs per CU.
BLOCK_N = int(os.environ.get("ACEMUSIC_NANOVLLM_BLOCK", "16"))
# Columns per loop step. A whole open row per step lets a program read its slice of ``W``
# with no gap; 256 was 15 % slower.
CHUNK = int(os.environ.get("ACEMUSIC_NANOVLLM_CHUNK", "1024"))
# 8 warps per program: this is a pure memory stream, so more threads in flight is better.
WARPS = int(os.environ.get("ACEMUSIC_NANOVLLM_WARPS", "8"))
# Loop pipelining over the weight tiles, and a streaming hint on the loads: nothing reads a
# packed weight twice in a step, so keeping it out of the caches is free. Deeper pipelining
# measured inside the noise, so the shipped depth is one.
STAGES = int(os.environ.get("ACEMUSIC_NANOVLLM_STAGES", "1"))
STREAM = os.environ.get("ACEMUSIC_NANOVLLM_STREAM", "1") not in ("", "0")
# One scale per block of input columns, used by int4 only — int8 keeps one per row by
# default, which is already accurate, and a per-group scale would cost a gather on every loop
# step. At 4 bits the group has to stay small: 256 was unusable, 64 is the widest that held.
# A checkpoint brings its own group (LLM Compressor writes 128), which replaces this value.
GROUP_K = int(os.environ.get("ACEMUSIC_NANOVLLM_GROUP", "64"))
# Columns per loop step for a *grouped* int8 layer. Measured on gfx1200 over the real
# checkpoint: 1 024 columns (eight groups of 128) was faster than 256, 512 and 2 048. The
# product of the weight tile and the activation is materialized before the per-group
# reduction, and a 16 x 1024 float tile still fits.
GROUP_CHUNK = int(os.environ.get("ACEMUSIC_NANOVLLM_GROUP_CHUNK", "1024"))
# Prefill tiles for the fused dequantize-and-multiply. ``tl.dot`` needs at least 16 in each
# dimension, and both tiles are staged in the 64 KiB workgroup LDS, so CHUNK stays small.
# A prefill of one to a few hundred rows is what the DSpark verification block and the stage
# prefixes produce.
GEMM_CHUNK = int(os.environ.get("ACEMUSIC_NANOVLLM_GEMM_CHUNK", "128"))
# Above this many rows the dequantize-into-scratch path wins: rocBLAS then beats the fused
# kernel by more than the wasted dequantization costs. Measured on gfx1200 with the INT8
# checkpoint: the fused kernel was 2.7x faster at 8 rows, 5.3x at 64, 2.0x at 219 and even at
# 768, and 0.78x at 1 024.
GEMM_MAX_ROWS = int(os.environ.get("ACEMUSIC_NANOVLLM_GEMM_MAX_ROWS", "512"))
# The width a bfloat16 checkpoint is packed to unless ``--bits`` names another. Four bits is
# where a decode step gets the most out of the card: the step is bound by the weight bytes it
# reads, and the C++ language model starts at its 4-bit conversion for the same reason.
DEFAULT_BITS = 4


def gemm_tiles(rows):
    """Rows and output columns per program for ``rows`` activation rows."""
    if rows <= 16:
        return 16, 32
    if rows <= 256:
        return 32, 64
    return 64, 64


if triton is not None:

    @triton.jit
    def _gemm_int8(
        x_ptr,
        w_ptr,
        s_ptr,
        o_ptr,
        M,
        N,
        K: tl.constexpr,
        CHUNK: tl.constexpr,
        GROUP_K: tl.constexpr,
        GROUPED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """``[M, K] · Wᵀ`` for M rows, dequantizing the int8 tile into registers.

        The alternative unpacks the whole matrix into one shared scratch and calls
        ``F.linear``; this reads each weight byte once and never writes it back, so it is the
        same arithmetic with half the traffic. ``CHUNK`` columns are reduced per step because
        a group's scale has to be applied before the columns are summed.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        groups = K // GROUP_K
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start in tl.range(0, K, CHUNK):
            cols = start + tl.arange(0, CHUNK)
            a = tl.load(x_ptr + offs_m[:, None] * K + cols[None, :], mask=offs_m[:, None] < M, other=0.0)
            w = tl.load(w_ptr + offs_n[:, None] * K + cols[None, :], mask=offs_n[:, None] < N, other=0).to(tl.float32)
            if GROUPED:
                scale = tl.load(s_ptr + offs_n[:, None] * groups + (cols // GROUP_K)[None, :])
                w *= scale
            else:
                w *= tl.load(s_ptr + offs_n, mask=offs_n < N, other=1.0)[:, None]
            acc += tl.dot(a, tl.trans(w).to(a.dtype), out_dtype=tl.float32)
        tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    @triton.jit
    def _gemm_int4(
        x_ptr,
        w_ptr,
        s_ptr,
        o_ptr,
        z_ptr,
        M,
        N,
        K: tl.constexpr,
        CHUNK: tl.constexpr,
        GROUP_K: tl.constexpr,
        HAS_ZP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """The four-bit counterpart, reading the group's bytes as one contiguous run.

        Inside a group the stored bytes pair column ``j`` with column ``j + GROUP_K / 2``, so
        the weight tile is rebuilt in that paired order and the activation tile is permuted
        in registers to match: the dot reduces over exactly the same products, and both
        loads stay contiguous.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        groups = K // GROUP_K
        per_chunk: tl.constexpr = CHUNK // GROUP_K
        half: tl.constexpr = GROUP_K // 2
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start in tl.range(0, K, CHUNK):
            cols = start + tl.arange(0, CHUNK)
            a = tl.load(x_ptr + offs_m[:, None] * K + cols[None, :], mask=offs_m[:, None] < M, other=0.0)
            # Natural column order -> the stored paired order: (2, half) transposed to
            # (half, 2) inside every group, which reads [0, half, 1, half+1, ...].
            a = tl.reshape(a, (BLOCK_M, per_chunk, 2, half))
            a = tl.permute(a, (0, 1, 3, 2))
            a = tl.reshape(a, (BLOCK_M, CHUNK))

            pieces = tl.arange(0, CHUNK // 2)
            packed = tl.load(
                w_ptr + offs_n[:, None] * (K // 2) + start // 2 + pieces[None, :], mask=offs_n[:, None] < N, other=0
            )
            # Byte ``b`` of group ``g`` pairs column ``b`` with column ``b + half``, so one
            # scale and one zero point serve the byte: gather them per byte, not per column.
            group = start // GROUP_K + pieces // half
            scale = tl.load(s_ptr + offs_n[:, None] * groups + group[None, :]).to(tl.float32)
            low = ((packed & 0x0F).to(tl.float32) - 8.0) * scale
            high = ((packed >> 4).to(tl.float32) - 8.0) * scale
            if HAS_ZP:
                zero = tl.load(z_ptr + offs_n[:, None] * groups + group[None, :]).to(tl.float32)
                low -= zero * scale
                high -= zero * scale
            wide = tl.interleave(low, high)  # [BLOCK_N, CHUNK], paired order
            acc += tl.dot(a, tl.trans(wide).to(a.dtype), out_dtype=tl.float32)
        tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    @triton.jit
    def _gemv_int8(
        x_ptr,
        w_ptr,
        s_ptr,
        o_ptr,
        K: tl.constexpr,
        CHUNK: tl.constexpr,
        GROUP_K: tl.constexpr,
        GROUPED: tl.constexpr,
        BLOCK_N: tl.constexpr,
        STREAM: tl.constexpr,
        PIPE: tl.constexpr,
    ):
        """One bf16 row times int8 ``W``: one scale per row, or one per group.

        A pack-quantized checkpoint keeps the granularity it was written with (LLM
        Compressor's W8A16 is per group), so a grouped layer reduces each scale group of the
        chunk separately and applies its own scale, as vLLM's W8A16 Triton kernel does. The
        ungrouped branch is the original per-row kernel and its generated code is unchanged.
        """
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        per_chunk: tl.constexpr = CHUNK // GROUP_K
        groups = K // GROUP_K
        for start in tl.range(0, K, CHUNK, num_stages=PIPE):
            cols = start + tl.arange(0, CHUNK)
            # Row-major tiles: W is contiguous along K, so neighbouring lanes read neighbours.
            w = tl.load(w_ptr + rows[:, None] * K + cols[None, :], cache_modifier=".cg" if STREAM else "").to(
                tl.float32
            )
            x = tl.load(x_ptr + cols).to(tl.float32)
            if GROUPED:
                parts = tl.reshape(w * x[None, :], (BLOCK_N, per_chunk, GROUP_K))
                partial = tl.sum(parts, axis=2)
                scale = tl.load(s_ptr + rows[:, None] * groups + (start // GROUP_K + tl.arange(0, per_chunk))[None, :])
                acc += tl.sum(partial * scale, axis=1)
            else:
                acc += tl.sum(w * x[None, :], axis=1)
        if not GROUPED:
            acc = acc * tl.load(s_ptr + rows)
        tl.store(o_ptr + rows, acc.to(o_ptr.dtype.element_ty))

    @triton.jit
    def _gemv_int4(
        x_ptr,
        w_ptr,
        s_ptr,
        o_ptr,
        z_ptr,
        K: tl.constexpr,
        ROWS: tl.constexpr,
        CHUNK: tl.constexpr,
        GROUP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        STREAM: tl.constexpr,
        HAS_ZP: tl.constexpr,
        PIPE: tl.constexpr,
    ):
        """Two columns per byte, zero point 8, so the stored nibble is ``value + 8``.

        One group of ``GROUP_K`` columns occupies ``GROUP_K / 2`` bytes: the low nibbles hold
        its first half, the high nibbles its second half, so a chunk of the row is one
        contiguous read and the matching activation is two contiguous halves per group. The
        chunk is reduced group by group because the scale belongs to the group, which is why
        a chunk can be eight times the group here: 32-byte row segments, one per group, left
        the memory system with nothing to coalesce.

        ``HAS_ZP`` reads the checkpoint's asymmetric zero point; symmetric checkpoints — the
        W4A16 preset LLM Compressor writes — skip the load and the subtraction entirely.
        """
        rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        per_chunk: tl.constexpr = CHUNK // GROUP_K
        half: tl.constexpr = GROUP_K // 2
        groups = K // GROUP_K
        for start in tl.range(0, K, CHUNK, num_stages=PIPE):
            cols = tl.arange(0, CHUNK // 2)
            packed = tl.load(
                w_ptr + rows[:, None] * (K // 2) + start // 2 + cols[None, :], cache_modifier=".cg" if STREAM else ""
            )
            low = (packed & 0x0F).to(tl.float32)
            high = (packed >> 4).to(tl.float32)
            # Byte ``b`` of group ``j`` pairs column ``b`` with column ``b + GROUP_K / 2``.
            first = start + (cols // half) * GROUP_K + cols % half
            if HAS_ZP:
                # One zero point per (row, group): load it like the scale and broadcast it
                # over the group's bytes, instead of gathering it per column.
                zero = tl.load(z_ptr + rows[:, None] * groups + (start // GROUP_K + tl.arange(0, per_chunk))[None, :])
                zero = tl.reshape(
                    tl.broadcast_to(zero[:, :, None], (BLOCK_N, per_chunk, half)), (BLOCK_N, CHUNK // 2)
                ).to(tl.float32)
                low -= 8.0 + zero
                high -= 8.0 + zero
            else:
                low -= 8.0
                high -= 8.0
            x_low = tl.load(x_ptr + first).to(tl.float32)
            x_high = tl.load(x_ptr + first + half).to(tl.float32)
            parts = tl.reshape(low * x_low[None, :] + high * x_high[None, :], (BLOCK_N, per_chunk, half))
            partial = tl.sum(parts, axis=2)
            scale = tl.load(s_ptr + rows[:, None] * groups + (start // GROUP_K + tl.arange(0, per_chunk))[None, :])
            acc += tl.sum(partial * scale, axis=1)
        tl.store(o_ptr + rows, acc.to(o_ptr.dtype.element_ty))

    @triton.jit
    def _gemm_int8_a8(
        x_ptr,
        xs_ptr,
        w_ptr,
        s_ptr,
        o_ptr,
        M,
        N,
        K: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """``[M, K] · Wᵀ`` with both operands int8: the W8A8 deployment format.

        The activation arrives already quantized per token and the weight is the checkpoint's
        own int8, so the product is a plain integer matrix multiply with an int32 accumulator;
        the two scales are applied once, after the reduction, which is what makes quantizing
        the activation worth doing at all.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for start in tl.range(0, K, CHUNK):
            cols = start + tl.arange(0, CHUNK)
            a = tl.load(x_ptr + offs_m[:, None] * K + cols[None, :], mask=offs_m[:, None] < M, other=0)
            w = tl.load(w_ptr + offs_n[:, None] * K + cols[None, :], mask=offs_n[:, None] < N, other=0)
            acc += tl.dot(a, tl.trans(w), out_dtype=tl.int32)
        xs = tl.load(xs_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
        ws = tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        out = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@dataclass
class PackedSpec:
    """One projection of a compressed-tensors checkpoint, exactly as the file stores it."""

    name: str
    shape: tuple
    bits: int
    group: int
    scale: torch.Tensor
    qweight: torch.Tensor
    zero_point: torch.Tensor | None = None
    activations: str | None = None  # "int8" for W8A8; None for weight-only
    input_scale: torch.Tensor | None = None


def unpack_words(words, bits, shape, packed_dim=1):
    """A pack-quantized int32 bit-stream back to one int8 per weight.

    ``compressed_tensors`` owns this layout (dense, low bits first, with the unsigned offset
    of the bit width applied), and vLLM loads its WNA16 checkpoints through the same helper.
    Reimplementing it here would be a second definition of the format that could drift.
    """
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    return unpack_from_int32(words, bits, torch.Size(shape), packed_dim=packed_dim)


class _PackedLinear(nn.Module):
    """Shared body: packed weights for the decode row, a dequantized scratch for a prefill."""

    bits = 0
    # Up to this many rows the fused kernel multiplies during the dequantization.
    gemm_max_rows = GEMM_MAX_ROWS
    _scratch = {}

    def __init__(self, weight=None, *, packed=None, merged=None):
        super().__init__()
        if merged is not None:
            self._fuse(merged)
        elif packed is not None:
            self.out_features, self.in_features = packed.shape
            self.group_size = packed.group
            self.groups = self.in_features // self.group_size
            self.out_dtype = (
                packed.scale.dtype if packed.scale.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            )
            self.adopt(packed)
        else:
            self.in_features, self.out_features = weight.shape[1], weight.shape[0]
            self.group_size = GROUP_K
            self.out_dtype = weight.dtype
            self.narrow(weight)
        self.register_buffer(
            "row", torch.empty(self.out_features, dtype=self.out_dtype, device=self.qweight.device), persistent=False
        )

    def narrow(self, weight):
        """Runtime packing: per-group scales from each block's largest magnitude, then pack.

        ``block`` is float32 for the scale search and stays local: keeping it on the module
        would hold a float32 copy of every weight — 5.0 GiB for this checkpoint — which is
        more than the four-bit weights it replaces, so a 4-bit model would use *more* device
        memory than an 8-bit one.
        """
        self.groups = self.in_features // self.group_size
        block = weight.float().view(self.out_features, self.groups, self.group_size)
        self.register_buffer("scale", self._scales(block), persistent=False)
        self.register_buffer("qweight", self._pack(block), persistent=False)
        del block
        self.zero = None

    def adopt(self, spec):
        """Take the checkpoint's integers as written: unpack, then re-pack only the nibbles."""
        with torch.no_grad():
            values = unpack_words(spec.qweight, spec.bits, spec.shape)
            low, high = -(2 ** (spec.bits - 1)), 2 ** (spec.bits - 1) - 1
            if int(values.min()) < low or int(values.max()) > high:
                raise ValueError(f"{spec.name}: the checkpoint's integers exceed {spec.bits} bits")
            self.register_buffer(
                "scale", spec.scale.reshape(self.out_features, self.groups).contiguous(), persistent=False
            )
            self.register_buffer("qweight", self._reorder(values), persistent=False)
            if spec.zero_point is None:
                self.zero = None
            else:
                self.register_buffer(
                    "zero", spec.zero_point.reshape(self.out_features, self.groups).contiguous(), persistent=False
                )

    def _fuse(self, parts):
        """Concatenate projections that read one activation, keeping one kernel for the step."""
        first = parts[0]
        for other in parts[1:]:
            if type(other) is not type(first):
                raise ValueError("projections of different widths cannot share one kernel")
            if (other.in_features, other.group_size, other.groups) != (
                first.in_features,
                first.group_size,
                first.groups,
            ):
                raise ValueError("projections that share an activation were quantized differently")
        self.in_features = first.in_features
        self.out_features = sum(part.out_features for part in parts)
        self.group_size = first.group_size
        self.groups = first.groups
        self.out_dtype = first.out_dtype
        # Every part reads the same activation, so a static W8A8 input scale is shared.
        self.input_scale = getattr(first, "input_scale", None)
        self.register_buffer("scale", torch.cat([part.scale for part in parts]).contiguous(), persistent=False)
        self.register_buffer("qweight", torch.cat([part.qweight for part in parts]).contiguous(), persistent=False)
        if any(part.zero is not None for part in parts):
            if not all(part.zero is not None for part in parts):
                raise ValueError("projections that share an activation were quantized differently")
            self.register_buffer("zero", torch.cat([part.zero for part in parts]).contiguous(), persistent=False)
        else:
            self.zero = None

    def _reorder(self, values):
        """The checkpoint's values in this kernel's byte order; int8 needs no change."""
        return values.contiguous()

    def _scales(self, block):
        raise NotImplementedError

    def _pack(self, block):
        raise NotImplementedError

    def _unpack(self, buffer):
        raise NotImplementedError

    @classmethod
    def _buffer(cls, module):
        """One dequantization scratch per device and dtype, reused by every layer in turn."""
        key = (str(module.qweight.device), module.out_dtype)
        buffer = cls._scratch.get(key)
        shape = (module.out_features, module.in_features)
        if buffer is None or buffer.shape[0] < shape[0] or buffer.shape[1] < shape[1]:
            buffer = torch.empty(shape, dtype=module.out_dtype, device=module.qweight.device)
            cls._scratch[key] = buffer
        return buffer

    def forward(self, x):
        if x.numel() == x.shape[-1]:  # a single row is the decode step
            out = self.kernel(x.reshape(-1), self.qweight, self.scale, self.row)
            return out.reshape(*x.shape[:-1], self.out_features)
        rows = x.numel() // self.in_features
        if triton is not None and rows <= self.gemm_max_rows and x.is_contiguous():
            out = torch.empty((rows, self.out_features), dtype=self.out_dtype, device=x.device)
            if self.kernel_gemm(x, out, rows):
                return out.view(*x.shape[:-1], self.out_features)
        buffer = self._buffer(self)[: self.out_features, : self.in_features]
        self._unpack(buffer)
        return F.linear(x, buffer)

    def kernel_gemm(self, x, out, rows):
        """Fused dequantize-and-multiply for ``rows > 1``; ``False`` to use the scratch."""
        return False


class Int8Linear(_PackedLinear):
    bits = 8

    def narrow(self, weight):
        # One scale per row: groups would add a per-group gather and int8 does not need them.
        self.groups, self.group_size = 1, self.in_features
        block = weight.float().reshape(self.out_features, 1, self.in_features)
        scale = block.abs().amax(dim=(1, 2)).clamp_min(1e-8) / 127.0
        self.register_buffer("scale", scale, persistent=False)
        with torch.no_grad():
            self.register_buffer(
                "qweight",
                torch.round(block / scale[:, None, None])
                .clamp_(-127, 127)
                .to(torch.int8)
                .reshape(self.out_features, self.in_features)
                .contiguous(),
                persistent=False,
            )
        self.zero = None

    def _unpack(self, buffer):
        with torch.no_grad():
            buffer.copy_(self.qweight)  # int8 casts into the float scratch in place
            if self.groups == 1:
                buffer.mul_(self.scale[:, None].to(buffer.dtype))
            else:
                buffer.view(self.out_features, self.groups, self.group_size).mul_(
                    self.scale[:, :, None].to(buffer.dtype)
                )

    def kernel(self, x, weight, scale, out):
        grouped = self.groups > 1
        chunk = max(self.group_size, GROUP_CHUNK) if grouped else CHUNK
        _gemv_int8[(self.out_features // BLOCK_N,)](
            x,
            weight,
            scale,
            out,
            K=self.in_features,
            CHUNK=chunk,
            GROUP_K=self.group_size if grouped else chunk,
            GROUPED=grouped,
            BLOCK_N=BLOCK_N,
            STREAM=STREAM,
            PIPE=STAGES,
            num_warps=WARPS,
        )
        return out

    def kernel_gemm(self, x, out, rows):
        grouped = self.groups > 1
        chunk = min(GEMM_CHUNK, self.in_features)
        block_m, block_n = gemm_tiles(rows)
        _gemm_int8[(triton.cdiv(rows, block_m), triton.cdiv(self.out_features, block_n))](
            x,
            self.qweight,
            self.scale,
            out,
            rows,
            self.out_features,
            K=self.in_features,
            CHUNK=chunk,
            GROUP_K=self.group_size if grouped else chunk,
            GROUPED=grouped,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=1,
        )
        return True


class Int4Linear(_PackedLinear):
    bits = 4

    def _scales(self, block):
        # ``[rows, groups]``: a program reads one scale per group of the chunk it holds.
        return block.abs().amax(dim=2).clamp_min(1e-8) / 7.0

    def _pack(self, block):
        with torch.no_grad():
            # Round to -8..7 and store as nibble + 8. Inside a group the low nibbles carry its
            # first half of columns and the high nibbles its second half, which keeps a chunk
            # of the row contiguous instead of alternating between even and odd columns.
            code = torch.round(block / self.scale[:, :, None]).clamp_(-8, 7).to(torch.int16) + 8
            half = self.group_size // 2
            return (
                (code[:, :, :half] | (code[:, :, half:] << 4))
                .to(torch.uint8)
                .reshape(self.out_features, self.in_features // 2)
                .contiguous()
            )

    def _reorder(self, values):
        """Re-pack the checkpoint's nibbles so a group is one contiguous read.

        compressed-tensors stores consecutive columns in consecutive nibbles. The decode
        kernel reads a whole group as one run of bytes, so it wants the group's first half in
        the low nibbles and its second half in the high nibbles. The integers are untouched;
        only their position inside the byte changes, so both orders dequantize identically.
        """
        half = self.group_size // 2
        code = (values.to(torch.int16) + 8).to(torch.uint8)
        view = code.view(self.out_features, self.groups, self.group_size)
        packed = view[:, :, :half] | (view[:, :, half:] << 4)
        return packed.reshape(self.out_features, self.in_features // 2).contiguous()

    def _unpack(self, buffer):
        with torch.no_grad():
            half = self.group_size // 2
            packed = self.qweight.view(self.out_features, self.groups, half)
            view = buffer.view(self.out_features, self.groups, self.group_size)
            view[:, :, :half] = (packed & 0x0F).to(buffer.dtype) - 8.0
            view[:, :, half:] = (packed >> 4).to(buffer.dtype) - 8.0
            if self.zero is not None:
                view.sub_(self.zero[:, :, None].to(buffer.dtype))
            view.mul_(self.scale[:, :, None].to(buffer.dtype))

    def kernel(self, x, weight, scale, out):
        _gemv_int4[(self.out_features // BLOCK_N,)](
            x,
            weight,
            scale,
            out,
            self.zero if self.zero is not None else scale,
            K=self.in_features,
            ROWS=self.out_features,
            CHUNK=CHUNK,
            GROUP_K=self.group_size,
            BLOCK_N=BLOCK_N,
            STREAM=STREAM,
            HAS_ZP=self.zero is not None,
            PIPE=STAGES,
            num_warps=WARPS,
        )
        return out

    def kernel_gemm(self, x, out, rows):
        chunk = min(GEMM_CHUNK, self.in_features)
        block_m, block_n = gemm_tiles(rows)
        _gemm_int4[(triton.cdiv(rows, block_m), triton.cdiv(self.out_features, block_n))](
            x,
            self.qweight,
            self.scale,
            out,
            self.zero if self.zero is not None else self.scale,
            rows,
            self.out_features,
            K=self.in_features,
            CHUNK=chunk,
            GROUP_K=self.group_size,
            HAS_ZP=self.zero is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=1,
        )
        return True


def quantize_rows(x, scale=None):
    """Symmetric int8 activations, one scale per row: ``(q, scale)``.

    ``-127..127`` is the range LLM Compressor's W8A8 uses. A static checkpoint brings its own
    scale; without one it is the row's largest magnitude, which is the dynamic per-token scheme.
    """
    if scale is None:
        scale = x.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
    q = torch.round(x.float() / scale.reshape(-1, 1)).clamp_(-127, 127).to(torch.int8)
    return q, scale.reshape(-1).float()


class Int8A8Linear(_PackedLinear):
    """INT8 weights *and* per-token INT8 activations: LLM Compressor's W8A8 format.

    The checkpoint already stores int8 weights, so nothing is unpacked. A one-row decode still
    uses the weight-only GEMV: that step is bound by weight bytes, and quantizing a single row
    of activations would add a kernel without removing work. Several rows at once take the
    integer matrix path, where the int32 accumulator and the two end-of-reduction scales are
    what the extra quantization pays for.
    """

    bits = 8

    # The integer matrix multiply was still 26 % ahead of rocBLAS-on-the-scratch at 1 024 rows,
    # so it keeps going longer than the weight-only path does.
    gemm_max_rows = int(os.environ.get("ACEMUSIC_NANOVLLM_W8A8_MAX_ROWS", "2048"))

    def adopt(self, spec):
        with torch.no_grad():
            if spec.qweight.dtype is not torch.int8:
                raise ValueError(f"{spec.name}: a W8A8 checkpoint's weight must be int8, not {spec.qweight.dtype}")
            self.register_buffer("qweight", spec.qweight.contiguous(), persistent=False)
            self.register_buffer("scale", spec.scale.reshape(self.out_features).float().contiguous(), persistent=False)
            if spec.input_scale is not None:
                self.register_buffer("input_scale", spec.input_scale.float().reshape(1).contiguous(), persistent=False)
            else:
                self.input_scale = None
        self.zero = None

    def narrow(self, weight):
        raise NotImplementedError("W8A8 layers come from a checkpoint, not from bfloat16")

    def _scales(self, block):
        raise NotImplementedError

    def _pack(self, block):
        raise NotImplementedError

    def _unpack(self, buffer):
        with torch.no_grad():
            buffer.copy_(self.qweight)
            buffer.mul_(self.scale[:, None].to(buffer.dtype))

    def kernel(self, x, weight, scale, out):
        _gemv_int8[(self.out_features // BLOCK_N,)](
            x,
            weight,
            self.scale,
            out,
            K=self.in_features,
            CHUNK=CHUNK,
            GROUP_K=CHUNK,
            GROUPED=False,
            BLOCK_N=BLOCK_N,
            STREAM=STREAM,
            PIPE=STAGES,
            num_warps=WARPS,
        )
        return out

    def kernel_gemm(self, x, out, rows):
        q, xs = quantize_rows(x, self.input_scale)
        chunk = min(GEMM_CHUNK, self.in_features)
        block_m, block_n = gemm_tiles(rows)
        _gemm_int8_a8[(triton.cdiv(rows, block_m), triton.cdiv(self.out_features, block_n))](
            q,
            xs,
            self.qweight,
            self.scale,
            out,
            rows,
            self.out_features,
            K=self.in_features,
            CHUNK=chunk,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=1,
        )
        return True

    def forward(self, x):
        # A single row keeps the bfloat16 activation and the weight-only kernel.
        if x.numel() == x.shape[-1]:
            out = self.kernel(x.reshape(-1), self.qweight, self.scale, self.row)
            return out.reshape(*x.shape[:-1], self.out_features)
        rows = x.numel() // self.in_features
        if triton is not None and rows <= self.gemm_max_rows and x.is_contiguous():
            out = torch.empty((rows, self.out_features), dtype=self.out_dtype, device=x.device)
            if self.kernel_gemm(x, out, rows):
                return out.view(*x.shape[:-1], self.out_features)
        buffer = self._buffer(self)[: self.out_features, : self.in_features]
        self._unpack(buffer)
        return F.linear(x, buffer)


def merged_packed(parts):
    """The packed counterpart of ``layers.merged``: one layer holding every part's rows."""
    parts = list(parts)
    if len(parts) == 1:
        return parts[0]
    return type(parts[0])(merged=parts)


def eligible(module):
    """Only shapes the kernel's blocks divide, as ``encoder_quant`` checks there."""
    return (
        isinstance(module, nn.Linear)
        and module.bias is None
        and module.in_features % CHUNK == 0
        and module.in_features % GROUP_K == 0
        and module.out_features % BLOCK_N == 0
    )


def quantize(model, bits):
    """Merge the projections that share an activation, then pack every eligible linear.

    Merging first is what makes the decode step cheaper than the sum of its projections: see
    ``Qwen35MLP.combine``. It is arithmetic on the same rows in the same order, so the logits
    do not move. Returns how many layers were packed.
    """
    kind = {8: Int8Linear, 4: Int4Linear}.get(bits)
    if kind is None or triton is None:
        return 0
    for module in list(model.modules()):
        if hasattr(module, "combine"):
            module.combine()
    replaced = 0
    for name, module in list(model.named_modules()):
        if not eligible(module):
            continue
        parent, _, leaf = name.rpartition(".")
        weight = module.weight.detach()
        model.get_submodule(parent).register_module(leaf, kind(weight).to(weight.device))
        del module
        replaced += 1
    return replaced


def checkpoint_scheme(config):
    """The quantization scheme an LLM Compressor checkpoint was written with, or ``None``.

    Two deployment formats of ``compressed-tensors`` are understood, and everything else is
    refused by name instead of being dequantized behind the user's back:

    * ``pack-quantized`` weight-only INT4/INT8 — W4A16 and W8A16;
    * ``int-quantized`` INT8 weights with INT8 activations — W8A8, whose activation is either
      per token and dynamic or per tensor and static.

    Keeping the format explicit is what stops "the checkpoint says W8A8" from silently becoming
    "the runtime ran the weights without their activation quantization".
    """
    quant = config.get("quantization_config")
    if not quant:
        return None
    method = quant.get("quant_method")
    if method != "compressed-tensors":
        raise ValueError(
            f"unsupported quantization method {method!r}: this runtime reads compressed-tensors checkpoints"
        )
    groups = quant.get("config_groups") or {}
    if not groups:
        raise ValueError("the checkpoint's compressed-tensors config has no config_groups")
    found = set()
    for name, group in groups.items():
        weights = group.get("weights") or {}
        activations = group.get("input_activations")
        fmt = group.get("format") or quant.get("format")
        if weights.get("type") != "int" or weights.get("dynamic"):
            raise ValueError(f"{name}: only static integer weights are supported")
        bits = int(weights.get("num_bits", 0))
        strategy = weights.get("strategy")
        if strategy not in ("group", "channel"):
            raise ValueError(f"{name}: weight strategy {strategy!r} is not supported")
        size = weights.get("group_size") if strategy == "group" else None
        if strategy == "group" and not size:
            raise ValueError(f"{name}: group strategy without a group size")
        symmetric = bool(weights.get("symmetric", True))
        if activations is None:
            if fmt != "pack-quantized":
                raise ValueError(
                    f"{name}: format {fmt!r} is not supported; export weight-only "
                    f"schemes with CompressionFormat.pack_quantized (W4A16/W8A16)"
                )
            if bits not in (4, 8):
                raise ValueError(f"{name}: {bits}-bit weights are not supported; W4A16 or W8A16")
            found.add((bits, size, symmetric, None))
            continue
        if fmt != "int-quantized":
            raise ValueError(
                f"{name}: format {fmt!r} is not supported; export W8A8 with "
                f"CompressionFormat.int_quantized, or FP8 is not supported yet"
            )
        if bits != 8:
            raise ValueError(f"{name}: quantized activations need 8-bit weights, got {bits}")
        if activations.get("type") != "int" or int(activations.get("num_bits", 0)) != 8:
            raise ValueError(f"{name}: only INT8 activation quantization is supported")
        if activations.get("strategy") not in ("token", "tensor"):
            raise ValueError(
                f"{name}: activation strategy {activations.get('strategy')!r} is "
                f"not supported; W8A8 quantizes per token or per tensor"
            )
        if not activations.get("symmetric", True):
            raise ValueError(f"{name}: asymmetric activations are not supported")
        found.add((bits, size, symmetric, "int8"))
    if len(found) != 1:
        raise ValueError(f"the checkpoint mixes quantization schemes: {sorted(found)}")
    bits, group, symmetric, activations = found.pop()
    return {"bits": bits, "group": group, "symmetric": symmetric, "activations": activations}


def dequantized(spec):
    """A checkpoint's integers as a bfloat16 ``nn.Linear``, for machines without Triton.

    The rounding order is the same one ``_PackedLinear._unpack`` uses — integers to the layer
    dtype, subtract the zero point, multiply by the scale — so this is the packed path's own
    arithmetic, not a second quantization.
    """
    dtype = spec.scale.dtype if spec.scale.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    if spec.activations == "int8":
        weight = spec.qweight.to(dtype) * spec.scale.to(dtype).reshape(-1, 1)
        layer = nn.Linear(spec.shape[1], spec.shape[0], bias=False, dtype=dtype)
        with torch.no_grad():
            layer.weight.copy_(weight)
        return layer
    groups = spec.shape[1] // spec.group
    values = unpack_words(spec.qweight, spec.bits, spec.shape).to(dtype)
    weight = values.reshape(spec.shape[0], groups, spec.group)
    if spec.zero_point is not None:
        weight = weight - spec.zero_point.to(dtype)[:, :, None]
    weight = weight * spec.scale.to(dtype).reshape(spec.shape[0], groups, 1)
    layer = nn.Linear(spec.shape[1], spec.shape[0], bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(weight.reshape(spec.shape))
    return layer


def adopt(model, tensors, scheme):
    """Install a checkpoint's quantized projections, then fold the projections sharing a row.

    ``tensors`` maps a module path of this model to the tensors the checkpoint stores for it.
    The integers are the checkpoint's own; only the byte order of the four-bit nibbles changes,
    so the arithmetic is the format's, not a second quantization. ``scheme`` is what
    ``checkpoint_scheme`` read from the same file. Returns how many layers were installed.
    """
    bits = scheme["bits"]
    activations = scheme.get("activations")
    installed = {}
    for name, group in tensors.items():
        module = model.get_submodule(name)
        if not isinstance(module, nn.Linear) or module.bias is not None:
            raise ValueError(f"{name}: the checkpoint quantized something that is not a bias-free linear layer")
        shape = (module.out_features, module.in_features)
        scale = group["weight_scale"]
        if activations == "int8":
            weight = group.get("weight")
            if weight is None or weight.dtype is not torch.int8:
                raise ValueError(
                    f"{name}: a W8A8 checkpoint stores int8 weights, not {None if weight is None else weight.dtype}"
                )
            if tuple(weight.shape) != shape:
                raise ValueError(f"{name}: weight is {tuple(weight.shape)}, the model {shape}")
            if scale.numel() != shape[0]:
                raise ValueError(f"{name}: weight_scale has {scale.numel()} values for {shape[0]} output rows")
            if shape[0] % BLOCK_N:
                raise ValueError(f"{name}: {shape[0]} output rows do not tile the kernel's {BLOCK_N}-row block")
            spec = PackedSpec(
                name=name,
                shape=shape,
                bits=8,
                group=shape[1],
                scale=scale.reshape(shape[0], 1),
                qweight=weight,
                activations="int8",
                input_scale=group.get("input_scale"),
            )
            installed[name] = Int8A8Linear(packed=spec) if triton is not None else dequantized(spec)
            continue
        words = group["weight_packed"]
        packed_shape = (shape[0], math.ceil(shape[1] * bits / 32))
        if tuple(words.shape) != packed_shape:
            raise ValueError(
                f"{name}: weight_packed is {tuple(words.shape)}, expected "
                f"{packed_shape} for {bits} bits over {shape[1]} columns"
            )
        if scale.ndim != 2 or scale.shape[0] != shape[0] or shape[1] % scale.shape[1]:
            raise ValueError(f"{name}: weight_scale {tuple(scale.shape)} does not match {shape[0]}x{shape[1]}")
        stored = group.get("weight_shape")
        if stored is not None:
            original = tuple(int(value) for value in stored.tolist())
            if original != shape:
                raise ValueError(f"{name}: the checkpoint stores {original}, the model {shape}")
        index = group.get("weight_g_idx")
        if index is not None and int((index != index.reshape(-1)[0]).sum()):
            raise ValueError(f"{name}: act-order (weight_g_idx) is not supported; export without it")
        group_size = shape[1] // scale.shape[1]
        chunk = CHUNK if bits == 4 else (max(group_size, GROUP_CHUNK) if scale.shape[1] > 1 else CHUNK)
        if shape[1] % chunk or chunk % group_size or shape[0] % BLOCK_N:
            raise ValueError(
                f"{name}: {shape[0]}x{shape[1]} with group {group_size} does not "
                f"tile this runtime's kernel (needs {chunk}-column tiles and "
                f"{BLOCK_N} output rows)"
            )
        zero = group.get("weight_zero_point")
        if zero is not None:
            zero = unpack_words(zero, bits, (shape[0], scale.shape[1]), packed_dim=0)
        spec = PackedSpec(
            name=name, shape=shape, bits=bits, group=group_size, scale=scale, qweight=words, zero_point=zero
        )
        installed[name] = (
            dequantized(spec) if triton is None else (Int4Linear if bits == 4 else Int8Linear)(packed=spec)
        )
    for name, layer in installed.items():
        parent, _, leaf = name.rpartition(".")
        (model.get_submodule(parent) if parent else model).register_module(leaf, layer)
    for module in list(model.modules()):
        if hasattr(module, "combine"):
            module.combine()
    # Fused projections are one kernel, so report the layers that actually run, not the
    # checkpoint's 186 tensors.
    return sum(1 for module in model.modules() if isinstance(module, _PackedLinear))


def requested_bits():
    """``ACEMUSIC_NANOVLLM_BITS``: 4 or 8 pack the linear layers, 16 leaves them alone.

    ``None`` — the variable is unset — means "as the checkpoint says, else the default": a
    standard W4A16/W8A16 checkpoint then runs without repeating its width on the command line,
    while a bfloat16 checkpoint takes ``DEFAULT_BITS``. An unparsable value keeps that default.
    """
    raw = os.environ.get("ACEMUSIC_NANOVLLM_BITS", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_BITS
    return value if value in (4, 8, 16) else DEFAULT_BITS
