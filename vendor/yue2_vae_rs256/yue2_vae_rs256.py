"""The YuE2-VAE-RS 256 chain, decode only: U1 lifts YuE2's latents, D256 decodes them.

    YuE2 latents [B, 64, T] at 25 Hz -> U1 -> [B, 128, 2T] at 50 Hz -> D256 -> audio [B, 2, 1920*T], 48 kHz stereo

Adapted from Ruach Studio's VAE-RS/kit/yue2_vae_rs256.py (Apache-2.0, Ruach Studio and Viktor Zhuromskyy; see NOTICE and UPSTREAM.json).
Changed here: it imports the x3 loader vendored in yue2_vae_rs, reads only the two released files, refuses a halo shorter than the kit's,
and decode() is one whole pass. The networks and the tiling are the kit's. Float32 only.
"""
import torch
from torch import nn
import torch.nn.functional as F

from yue2_vae_rs import yue2_vae_rs as x3

__version__ = "1.0.0"

WIDE_DIM = 128          # channels of the wide latent, two of its frames for each YuE2 frame
EDGE_FRAMES = 4         # replicated YuE2 frames U1 is given at both ends of a song
HALO_FRAMES = 64        # YuE2 frames of context on each side of a D256 tile: the x3 body's 60 and 4 for the input convolution


class Res(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.n = nn.GroupNorm(8, channels)
        self.c1 = nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation)
        self.c2 = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        return x + self.c2(F.silu(self.c1(F.silu(self.n(x)))))


class U1(nn.Module):
    """The latent upscaler. Its group norms read the whole song, so it is never tiled."""

    def __init__(self, hidden=384):
        super().__init__()
        self.inp = nn.Conv1d(x3.LATENT_DIM, hidden, 3, padding=1)
        self.a = nn.Sequential(*[Res(hidden, d) for d in (1, 2, 4, 8, 1, 2)])
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(hidden, hidden, 5, padding=2))
        self.b = nn.Sequential(*[Res(hidden, d) for d in (1, 2, 4, 1)])
        self.out = nn.Conv1d(hidden, WIDE_DIM, 3, padding=1)
        self.skip = nn.Conv1d(x3.LATENT_DIM, WIDE_DIM, 1)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return self.skip(x.repeat_interleave(2, -1)) + self.out(self.b(self.up(self.a(self.inp(x)))))


class D256Decoder(x3.YuE2VAERSDecoder):
    """The x3 decoder's body behind a stride-2 input convolution that reads the wide latent."""

    def __init__(self):
        super().__init__(x3.CONFIGS["x3"])
        self.conv1 = nn.Conv1d(WIDE_DIM, x3.WIDTHS[0], 13, stride=2, padding=6)
        self.requires_grad_(False)
        self.eval()

    def _latent(self, latent):
        if latent.ndim != 3 or latent.shape[1] != WIDE_DIM or latent.shape[-1] < 2 or latent.shape[-1] % 2:
            raise ValueError(f"expected the wide latent [B, {WIDE_DIM}, 2T], got {tuple(latent.shape)}")
        if not torch.isfinite(latent).all():
            raise ValueError("the wide latent contains non-finite values")
        if self.conv1.weight.dtype != torch.float32:
            raise x3.DecoderError("the decoder's weights must stay float32")
        return latent


class Chain256(nn.Module):
    """U1 and D256 behind the decode API the pipeline calls on the other decoders."""

    def __init__(self, u1, d256):
        super().__init__()
        self.u1, self.d256 = u1, d256

    @torch.inference_mode()
    def upscale(self, latent):
        """YuE2 latents [B, 64, T] -> the wide latent [B, 128, 2T], the whole song in one pass."""
        latent = torch.as_tensor(latent)
        if latent.ndim != 3 or latent.shape[1] != x3.LATENT_DIM or latent.shape[-1] < 1:
            raise ValueError(f"expected YuE2 latents [B, {x3.LATENT_DIM}, T], got {tuple(latent.shape)}")
        if not torch.isfinite(latent).all():
            raise ValueError("the latents contain non-finite values")
        device = self.d256.decoder_device
        latent = F.pad(latent.to(device=device, dtype=torch.float32), (EDGE_FRAMES, EDGE_FRAMES), mode="replicate")
        with x3.exact_f32(device):
            return self.u1(latent)[..., 2 * EDGE_FRAMES:-2 * EDGE_FRAMES]

    def decode(self, latent):
        """The whole song in one pass. Memory grows with T; use decode_tiled for songs."""
        return self.d256.decode(self.upscale(latent))

    @torch.inference_mode()
    def decode_tiled(self, latent, core_frames=x3.KITCHEN_CORE, halo_frames=HALO_FRAMES, output_device="cpu", on_progress=None):
        """U1 over the whole song, then D256 in tiles of core_frames (YuE2 frames) with halo_frames of context on each side, the cores kept."""
        core, halo = int(core_frames), int(halo_frames)
        if core < 1:
            raise ValueError("core_frames must be a positive integer")
        if halo < HALO_FRAMES:
            raise ValueError(f"halo_frames must be at least {HALO_FRAMES} for the 256 chain")
        wide = self.upscale(latent)
        frames = wide.shape[-1] // 2
        audio = torch.empty((wide.shape[0], x3.AUDIO_CHANNELS, x3.HOP * frames), dtype=torch.float32, device=output_device)
        starts = [0] if frames <= core + 2 * halo else range(0, frames, core)
        for index, start in enumerate(starts):
            end = frames if len(starts) == 1 else min(start + core, frames)
            low, high = max(0, start - halo), min(frames, end + halo)
            tile = self.d256.decode(wide[..., 2 * low:2 * high])
            offset = (start - low) * x3.HOP
            audio[..., start * x3.HOP:end * x3.HOP].copy_(tile[..., offset:offset + (end - start) * x3.HOP].to(output_device))
            del tile
            if on_progress is not None:
                on_progress(index + 1, len(starts))
        return audio


def _read(path):
    from safetensors.torch import load_file
    tensors = load_file(str(path), device="cpu")
    wrong = next((f"{name} is {value.dtype}" for name, value in tensors.items() if value.dtype != torch.float32), None)
    if wrong:
        raise x3.DecoderError(f"{path}: {wrong}; the 256 chain is float32 only")
    return tensors


def load_chain(u1_path, d256_path, device="cpu"):
    """The two released files -> Chain256 on `device`, float32, eval, every tensor and shape checked."""
    u1, tensors = U1(), _read(u1_path)
    try:
        u1.load_state_dict(tensors, strict=True)
    except RuntimeError as exc:
        raise x3.DecoderError(f"{u1_path}: not the released U1 upscaler ({exc})") from exc
    # The weight norm is folded on the target device, as the x3 loader does.
    d256 = D256Decoder().to(device)
    x3._fill(d256, {name: value.to(device) for name, value in _read(d256_path).items()}, d256_path)
    return Chain256(u1.to(device), d256)
