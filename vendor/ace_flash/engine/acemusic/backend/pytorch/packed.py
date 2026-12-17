"""Grouped ACE W4A16/W8A16 projections, paged by ComfyUI as integer weights."""

from functools import lru_cache

import torch
from torch import nn


@lru_cache(maxsize=8)
def _kernels(device):
    suffix = "_for_cpu" if device.type == "cpu" else ""
    pack = getattr(torch, "_convert_weight_to_int4pack" + suffix, None)
    mm = getattr(torch, "_weight_int4pack_mm" + suffix, None)
    if device.type not in ("cpu", "cuda") or not pack or not mm:
        return None
    if device.type == "cuda" and (torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8):
        return None
    # Some builds expose the ATen schema without a kernel for this architecture.
    # Test both operations before discarding the checkpoint layout.
    try:
        codes = (torch.full((16, 128), 9, dtype=torch.int32) if device.type == "cpu" else
                 torch.full((16, 64), 0x99, device=device, dtype=torch.uint8))
        x = torch.ones((1, 128), dtype=torch.bfloat16, device=device)
        groups = torch.zeros((4, 16, 2), dtype=x.dtype, device=device)
        groups[..., 0] = 1
        if not (mm(x, pack(codes, 8), 32, groups) == 128).all().item():
            return None
    except torch.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError):
        return None
    return pack, mm


def _planes(raw, bits, scale, offset):
    # The checkpoint stores unsigned codes, low nibble first. TinyGEMM
    # computes (code - 8) * scale + zero. A signed INT8 value can be
    # represented exactly by two INT4 planes: 16*(hi-8) + (lo-8) + 8.
    if bits == 8:
        codes = torch.cat((raw >> 4, raw & 15), dim=1)
        zeros = torch.cat((torch.zeros_like(scale), 8 * scale), dim=1)
        scale = torch.cat((16 * scale, scale), dim=1)
    else:
        codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(1)
        zeros = -offset.to(scale.dtype) * scale
    return codes, torch.stack((scale.T, zeros.T), dim=-1).contiguous()


class PackedLinear(nn.Module):
    """Only the packed matrix is paged. Group metadata is a small registered buffer."""

    comfy_cast_weights = True
    comfy_force_forward = False
    _combined_linear = None
    bias = None

    def __init__(self, words, bits, scale, offset, device, ops=None):
        super().__init__()
        self.in_features = scale.shape[1] * 32
        self.out_features = scale.shape[0]
        self.bits = bits
        self.ops = ops
        self.weight_function = []
        self.bias_function = []
        self.kernel = "tiled"
        raw = words.contiguous().view(torch.uint8)
        kernels = _kernels(device)
        weight = raw
        metadata = torch.stack((scale, torch.zeros_like(scale) if offset is None else offset.to(scale.dtype)), -1)
        if kernels and self.in_features % 128 == 0 and self.out_features % 16 == 0:
            codes, groups = _planes(raw, bits, scale, offset)
            pack, mm = kernels
            try:
                # Repack one matrix at a time, before registration. No persistent CUDA allocations.
                if device.type == "cpu":
                    weight = pack(codes.int(), 8)
                else:
                    pairs = (codes[:, ::2] << 4) | codes[:, 1::2]
                    weight = pack(pairs.to(device), 8).cpu()
            except NotImplementedError:
                pass
            else:
                self.kernel = "int4pack" if bits == 4 else "int4pack_x2"
                self.mm = mm
                metadata = groups
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.register_buffer("groups", metadata)

    def _tiled(self, x, weight):
        # Portable path for older PyTorch, Metal and ROCm. Bound temporary
        # dequantization to a tile, never materialize the full checkpoint.
        result = []
        for start in range(0, self.out_features, 128):
            raw = weight[start:start + 128]
            if self.bits == 4:
                raw = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(1)
            scale, zero = self.groups[start:start + 128].to(x.device).unbind(-1)
            vals = raw.to(x.dtype).view(len(raw), -1, 32) - (1 << (self.bits - 1))
            vals = (vals - zero.unsqueeze(-1)) * scale.unsqueeze(-1)
            result.append(x @ vals.flatten(1).T)
        return torch.cat(result, -1)

    def _project(self, x, weight):
        if self.kernel == "tiled":
            return self._tiled(x, weight)
        matrix = x.reshape(-1, self.in_features).contiguous()
        if self.bits == 8:
            matrix = torch.cat((matrix, matrix), dim=-1)
        out = self.mm(matrix, weight, 32, self.groups.to(x.device))
        return out.reshape(*x.shape[:-1], self.out_features)

    def forward(self, x):
        if hasattr(self.ops, "run_every_op"):
            self.ops.run_every_op()
        if self.ops is None or not hasattr(self.ops, "uncast_bias_weight"):
            return self._project(x, self.weight.to(x.device))
        # Never let cast_bias_weight infer BF16 from x for an integer payload.
        weight, bias, state = self.ops.cast_bias_weight(
            self, dtype=self.weight.dtype, device=x.device, offloadable=True,
        )
        try:
            return self._project(x, weight)
        finally:
            self.ops.uncast_bias_weight(self, weight, bias, state)
