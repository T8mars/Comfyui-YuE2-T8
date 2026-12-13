"""Inverse STFT overlap-add on the Apple GPU (4096-point Hann window, hop 480, centred)."""

from functools import lru_cache
import math

import mlx.core as mx


FFT_SIZE = 4096
HOP_SIZE = 480


@lru_cache(maxsize=1)
def _overlap_add_kernel():
    return mx.fast.metal_kernel(
        name="decoder_istft_overlap_add",
        input_names=["frames", "window"],
        output_names=["audio"],
        source="""
            uint index = thread_position_in_grid.x;
            if (index >= CHANNELS * SAMPLES) return;
            uint channel = index / SAMPLES;
            int sample = int(index % SAMPLES) + FFT_SIZE / 2;
            int first = max(0, (sample - FFT_SIZE + HOP_SIZE) / HOP_SIZE);
            int last = min(FRAMES - 1, sample / HOP_SIZE);
            float signal = 0.0f;
            float norm = 0.0f;
            for (int frame = first; frame <= last; ++frame) {
                int offset = sample - frame * HOP_SIZE;
                float w = window[offset];
                signal += frames[(channel * FRAMES + frame) * FFT_SIZE + offset] * w;
                norm += w * w;
            }
            audio[index] = signal / norm;
        """,
    )


@lru_cache(maxsize=1)
def _window():
    samples = mx.arange(FFT_SIZE, dtype=mx.float32, stream=mx.gpu)
    return 0.5 - 0.5 * mx.cos(samples * (2 * math.pi / FFT_SIZE), stream=mx.gpu)


def overlap_add(frames, samples):
    """Windowed overlap-add of IRFFT frames [channels, frames, FFT_SIZE] -> [channels, samples].

    Matches ``torch.istft(center=True)``: each sample is the window-weighted sum of the
    frames covering it divided by the summed squared window, and output sample 0 sits
    FFT_SIZE / 2 into the first frame.
    """
    channels, time, _ = frames.shape
    (audio,) = _overlap_add_kernel()(
        inputs=[frames, _window()],
        template=[
            ("CHANNELS", channels),
            ("SAMPLES", samples),
            ("FRAMES", time),
            ("FFT_SIZE", FFT_SIZE),
            ("HOP_SIZE", HOP_SIZE),
        ],
        grid=(channels * samples, 1, 1),
        threadgroup=(min(256, channels * samples), 1, 1),
        output_shapes=[(channels, samples)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )
    return audio
