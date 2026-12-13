"""Audio decoder on MLX: audio latents [frames, 128] at 25 Hz to stereo 48 kHz PCM.

Port of the trained spectral decoder: a 1-D bottleneck, one shared 2-D block, then per
channel (left, right) seven residual upsampling blocks and a 7x7 output convolution that
predicts the real and imaginary STFT parts (2048 bins, 4 spectrum frames per latent
frame), followed by the inverse STFT (4096-point Hann window, hop 480).

On M5-class GPUs the convolutions of the FP16 model run on the tensor matmul primitive
(``tensor_conv.py``), with the phase interleave, the shortcut and the Snake
activations applied inside the kernels; other devices and FP32 use MLX's convolution.

Tensors are ``[batch, time, frequency, channels]``. The default is FP16 with the spectrum
converted to FP32 before the inverse STFT; run with ``MLX_CONV_WINOGRAD=0`` (direct
convolution is both faster and closer to the reference on these shapes). Long inputs follow the reference
chunking: 128-frame chunks every 96 frames, the last chunk aligned to the end, and each
chunk contributes its samples away from the 16-frame overlap margins.
"""

import json
from pathlib import Path

import mlx.core as mx

from . import tensor_conv
from .istft import FFT_SIZE, overlap_add

# (time stride, frequency stride) of the seven upsampling blocks.
STRIDES = ((2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2))


def _phases(kernel, stride):
    """Split a transposed convolution along one axis into ordinary convolutions.

    A transposed convolution with ``kernel`` taps, stride ``s`` and padding
    ``(kernel - s) // 2`` writes ``s`` output positions per input position. Output
    phase ``r`` only ever meets the taps ``s * j + c`` (``c = (r + padding) % s``), so it
    is an ordinary convolution of the input with ``kernel / s`` taps. Computing the
    phases separately avoids convolving an input that is mostly inserted zeros.

    Returns, per group of phases that share the same padding, ``(taps, low, high)``:
    ``taps[r]`` lists the tap indices of phase ``r`` in correlation order.
    """
    padding, count = (kernel - stride) // 2, kernel // stride
    groups = {}
    for phase in range(stride):
        shift, first = divmod(phase + padding, stride)
        taps = [stride * (count - 1 - index) + first for index in range(count)]
        groups.setdefault((count - 1 - shift, shift), {})[phase] = taps
    return [(taps, low, high) for (low, high), taps in groups.items()]


def _snake_kernel():
    return mx.fast.metal_kernel(
        name="snake_per_frequency",
        input_names=["x", "alpha", "inverse_beta"],
        output_names=["y"],
        source="""
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint bin = (index / CHANNELS) % BINS;
            float value = x[index];
            float wave = sin(value * alpha[bin]);
            y[index] = fma(inverse_beta[bin] * wave, wave, value);
        """,
    )


def _interleave_kernel():
    return mx.fast.metal_kernel(
        name="interleave_frequency_phases",
        input_names=["low", "high", "shortcut"],
        output_names=["y"],
        source="""
            // Output [batch, time, frequency * STRIDE, channels]; the first half of the
            // phases of every input bin comes from `low`, the second half from `high`,
            // each stored as [.., frequency, phase, channel]. The shortcut (bias included)
            // is at the input resolution and is added to every phase.
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint channel = index % CHANNELS;
            uint position = index / CHANNELS;
            uint phase = position % STRIDE;
            uint cell = position / STRIDE;              // batch, time, input frequency
            uint group = STRIDE / 2;
            uint source = (cell * group + phase % group) * CHANNELS + channel;
            float value = phase < group ? low[source] : high[source];
            y[index] = value + shortcut[cell * CHANNELS + channel];
        """,
    )


class AceMusicFlashAudioDecoder:
    def __init__(self, assets, *, chunk_batch=1, dtype=mx.float16):
        assets = Path(assets)
        self.config = json.loads((assets / "config.json").read_text())
        self.weights = {
            name: value.astype(dtype) for name, value in mx.load(str(assets / "weights.safetensors")).items()
        }
        mx.eval(self.weights)  # compiled blocks capture these; evaluate once, not per traced shape
        self.dtype = dtype
        self.width = self.config["width"]
        self.samples_per_latent = self.config["samples_per_latent"]
        self.chunk, self.overlap = self.config["chunk_frames"], self.config["chunk_overlap"]
        self.chunk_batch = chunk_batch
        # On M5-class GPUs the convolutions run on the tensor matmul primitive (FP16 only).
        self.tensor = dtype == mx.float16 and tensor_conv.available()
        self.snake_kernel = _snake_kernel()
        self.interleave_kernel = _interleave_kernel()
        # Transposed convolutions as per-phase ordinary convolutions, built once.
        self.upsample = {
            name: self._phase_convolutions(f"{name}.transposed_conv.weight", stride)
            for name, stride in (
                ("pre_split_block", (1, 1)),
                *((f"decoder_stream.{i}", s) for i, s in enumerate(STRIDES)),
            )
        }
        self.conv1, self.merged, self.projection, self.next_block = {}, {}, {}, {}
        if self.tensor:
            strides = dict([("pre_split_block", (1, 1))] + [(f"decoder_stream.{i}", s) for i, s in enumerate(STRIDES)])
            names = list(strides)
            for index, (name, stride) in enumerate(strides.items()):
                # The 1x1 shortcut projection, with the transposed convolution's bias folded in.
                projection = self.weights.pop(f"{name}.projection.weight")
                self.projection[name] = tensor_conv.TensorConv(
                    [(projection[:, None, None, :], (0, 0))],
                    self.weights.pop(f"{name}.projection.bias") + self.weights.pop(f"{name}.transposed_conv.bias"),
                )
                # conv1 stores its result with the bias and the following Snake applied.
                self.conv1[name] = tensor_conv.TensorConv(
                    [(self.weights.pop(f"{name}.conv1.weight"), (1, 1))],
                    self.weights.pop(f"{name}.conv1.bias"),
                    snake=True,
                )
                groups = self.upsample.pop(name)
                if stride[0] == 1:
                    # All phases in one kernel, written interleaved with the shortcut added.
                    # It also returns the result after the next block's Snake, which that block starts with.
                    self.next_block[name] = names[index + 1] if index + 1 < len(names) else None
                    self.merged[name] = tensor_conv.TensorConv(
                        [(weight, low) for weight, low, *_ in groups],
                        shortcut=True,
                        snake_next=self.next_block[name] is not None,
                    )
                else:
                    self.upsample[name] = [
                        (tensor_conv.TensorConv([(weight, low)]), low, high, time_taps, frequency_taps)
                        for weight, low, high, time_taps, frequency_taps in groups
                    ]
            self.output = tensor_conv.NarrowTensorConv(
                self.weights.pop("output_conv.weight"), self.weights.pop("output_conv.bias"), (3, 3)
            )
            mx.eval(self.output.arrays())
            mx.eval(
                [layer.arrays() for layer in (*self.conv1.values(), *self.merged.values(), *self.projection.values())],
                [entry[0].arrays() for entries in self.upsample.values() for entry in entries],
            )
        else:
            mx.eval(self.upsample)
        mx.eval(self.weights)
        # Batched and full-precision runs keep the original lower-memory staged path.
        self.compile_blocks = (
            dtype == mx.float16
            and chunk_batch == 1
            and mx.metal.is_available()
            and mx.device_info().get("device_name") == "Apple M5 Max"
        )
        self.compiled_blocks = {}

    def _phase_convolutions(self, name, stride):
        """[(weight, low padding, high padding, time phases, frequency phases)] for one transposed convolution."""
        weight = self.weights.pop(name)  # (out, kernel_time, kernel_frequency, in)
        convolutions = []
        for time_taps, time_low, time_high in _phases(weight.shape[1], stride[0]):
            for frequency_taps, frequency_low, frequency_high in _phases(weight.shape[2], stride[1]):
                kernels = [
                    weight[:, mx.array(time_taps[t])][:, :, mx.array(frequency_taps[f])]
                    for t in time_taps
                    for f in frequency_taps
                ]
                convolutions.append(
                    (
                        mx.concatenate(kernels, axis=0),
                        (time_low, frequency_low),
                        (time_high, frequency_high),
                        list(time_taps),
                        list(frequency_taps),
                    )
                )
        return convolutions

    def _snake(self, x, name):
        """Snake activation; the factors are per channel (1-D) or per frequency bin (2-D)."""
        alpha, inverse_beta = self.weights[f"{name}.alpha"], self.weights[f"{name}.inverse_beta"]
        if x.ndim == 3:
            return x + inverse_beta * mx.square(mx.sin(x * alpha))
        # One pass with no intermediate tensors; the feature maps here are the largest in the model.
        (y,) = self.snake_kernel(
            inputs=[x, alpha, inverse_beta],
            template=[("SIZE", x.size), ("CHANNELS", x.shape[-1]), ("BINS", x.shape[-2])],
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )
        return y

    def _tensor_block(self, x, activated, name, stride):
        """The residual block on the tensor kernels; same result as ``_block``.

        ``activated`` is ``x`` after this block's Snake when the previous block already
        computed it. Returns the output and, when available, the output after the next
        block's Snake.
        """
        batch, time, frequency, _ = x.shape
        alpha, inverse_beta = self.weights[f"{name}.act.alpha"], self.weights[f"{name}.act.inverse_beta"]
        shortcut = self.projection[name](x)
        if activated is None:
            activated = self._snake(x, f"{name}.act")
        x = self.conv1[name](activated, alpha=alpha, inverse_beta=inverse_beta)
        channels = shortcut.shape[-1]
        if name in self.merged:
            # [.., frequency, phase * channels] is the interleaved [.., frequency * stride, channels].
            shape = (batch, time, frequency * stride[1], channels)
            following = self.next_block[name]
            if following is None:
                return self.merged[name](x, shortcut=shortcut).reshape(shape), None
            y, z = self.merged[name](
                x,
                shortcut=shortcut,
                next_alpha=self.weights[f"{following}.act.alpha"],
                next_inverse_beta=self.weights[f"{following}.act.inverse_beta"],
            )
            return y.reshape(shape), z.reshape(shape)
        phases = {}
        for layer, _, _, time_phases, frequency_phases in self.upsample[name]:
            y = layer(x).reshape(batch, time, frequency, len(time_phases), len(frequency_phases), channels)
            for t, time_phase in enumerate(time_phases):
                for f, frequency_phase in enumerate(frequency_phases):
                    phases[time_phase, frequency_phase] = y[:, :, :, t, f]
        rows = [mx.stack([phases[t, f] for f in range(stride[1])], axis=3) for t in range(stride[0])]
        x = mx.stack(rows, axis=2) + shortcut[:, :, None, :, None]
        return x.reshape(batch, time * stride[0], frequency * stride[1], channels), None

    def _linear(self, x, name):
        return x @ self.weights[f"{name}.weight"].T + self.weights[f"{name}.bias"]

    def _block(self, x, name, stride, *, staged=False):
        """Residual upsampling block: output [batch, time * stride[0], frequency * stride[1], channels]."""
        batch, time, frequency, _ = x.shape
        # A 1x1 projection commutes with nearest upsampling, so project at the input resolution.
        shortcut = self._linear(x, f"{name}.projection") + self.weights[f"{name}.transposed_conv.bias"]
        x = self._snake(x, f"{name}.act")
        if staged:
            mx.eval(shortcut, x)
        x = mx.conv2d(x, self.weights[f"{name}.conv1.weight"], padding=1) + self.weights[f"{name}.conv1.bias"]
        if staged:
            mx.eval(x)
        x = self._snake(x, f"{name}.act")
        if staged:
            mx.eval(x)
        channels = x.shape[-1]
        convolutions = self.upsample[name]
        if stride[0] == 1 and stride[1] > 1:
            # The large maps: two phase groups along frequency, written out in one pass.
            (low_weight, low_from, low_to, _, _), (high_weight, high_from, high_to, _, _) = convolutions
            low = mx.conv_general(x, low_weight, padding=(list(low_from), list(low_to)))
            high = mx.conv_general(x, high_weight, padding=(list(high_from), list(high_to)))
            if staged:
                mx.eval(low, high)
            del x
            shape = (batch, time, frequency * stride[1], channels)
            (y,) = self.interleave_kernel(
                inputs=[low, high, shortcut],
                template=[
                    ("SIZE", batch * time * frequency * stride[1] * channels),
                    ("CHANNELS", channels),
                    ("STRIDE", stride[1]),
                ],
                grid=(batch * time * frequency * stride[1] * channels, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[shape],
                output_dtypes=[low.dtype],
            )
            if staged:
                mx.eval(y)
            return y
        phases = {}
        for weight, low, high, time_phases, frequency_phases in convolutions:
            y = mx.conv_general(x, weight, padding=(list(low), list(high)))
            y = y.reshape(batch, time, frequency, len(time_phases), len(frequency_phases), channels)
            for t, time_phase in enumerate(time_phases):
                for f, frequency_phase in enumerate(frequency_phases):
                    phases[time_phase, frequency_phase] = y[:, :, :, t, f]
        rows = [mx.stack([phases[t, f] for f in range(stride[1])], axis=3) for t in range(stride[0])]
        x = mx.stack(rows, axis=2) + shortcut[:, :, None, :, None]
        return x.reshape(batch, time * stride[0], frequency * stride[1], channels)

    def _run_block(self, x, name, stride, fixed_chunk):
        """Compile each fixed-weight block once and release its intermediates at its boundary."""
        if not self.compile_blocks or not fixed_chunk:
            return self._block(x, name, stride, staged=True)
        if name not in self.compiled_blocks:
            self.compiled_blocks[name] = mx.compile(lambda value: self._block(value, name, stride))
        output = self.compiled_blocks[name](x)
        mx.eval(output)
        return output

    def _spectrum(self, latent):
        """[batch, frames, 128] -> real/imaginary spectrum [batch * 2, 4 * frames, 2048, 2] (left rows first)."""
        batch, frames, _ = latent.shape
        name = "bottleneck_block"
        x = self._linear(self._snake(latent, f"{name}.act"), f"{name}.conv1")
        x = self._linear(self._snake(x, f"{name}.act2"), f"{name}.conv2") + self._linear(latent, f"{name}.shortcut")
        # Channels are stored as (8 * width) groups of 8 frequency bins.
        x = x.reshape(batch, frames, 8 * self.width, 8).transpose(0, 1, 3, 2)
        if self.tensor:
            return self._tensor_spectrum(x)
        x = self._run_block(x, "pre_split_block", (1, 1), frames == self.chunk)
        # The two halves of the channels are the left and right streams; they share every later weight.
        x = mx.concatenate(mx.split(x, 2, axis=-1), axis=0)
        for index, stride in enumerate(STRIDES):
            x = self._run_block(x, f"decoder_stream.{index}", stride, frames == self.chunk)
        return mx.conv2d(x, self.weights["output_conv.weight"], padding=3) + self.weights["output_conv.bias"]

    def _tensor_spectrum(self, x):
        """The blocks and the output convolution on the tensor kernels."""
        x, activated = self._tensor_block(x, None, "pre_split_block", (1, 1))
        mx.eval(x, activated)
        # The two halves of the channels are the left and right streams; they share every later weight.
        x, activated = (mx.concatenate(mx.split(value, 2, axis=-1), axis=0) for value in (x, activated))
        for index, stride in enumerate(STRIDES):
            x, activated = self._tensor_block(x, activated, f"decoder_stream.{index}", stride)
            # Evaluate at each block boundary so that its intermediates are released.
            mx.eval(x) if activated is None else mx.eval(x, activated)
        return self.output(x)

    def _decode_chunks(self, chunks):
        """[n, frames, 128] -> [n, 2, frames * samples_per_latent]."""
        count, frames, _ = chunks.shape
        spectrum = self._spectrum(chunks.astype(self.dtype)).astype(mx.float32)
        # Complex bins last, plus the zero Nyquist bin the model does not predict.
        bins = mx.pad(spectrum[..., 0] + 1j * spectrum[..., 1], [(0, 0), (0, 0), (0, 1)])
        signal = mx.fft.irfft(bins, n=FFT_SIZE, stream=mx.gpu)
        audio = overlap_add(signal, frames * self.samples_per_latent)
        return audio.reshape(2, count, -1).swapaxes(0, 1)

    def iter_pcm(self, latent, *, start_sample=0):
        """Yield contiguous stereo PCM pieces from an offset on the original chunk grid."""
        latent = latent.astype(mx.float32)
        total, spl = latent.shape[0], self.samples_per_latent
        if not 0 <= start_sample <= total * spl:
            raise ValueError("start_sample outside latent window")
        if start_sample == total * spl:
            return
        hop = self.chunk - self.overlap
        starts = list(range(0, total - self.chunk + 1, hop))
        if not starts or starts[-1] + self.chunk != total:
            starts.append(max(0, total - self.chunk))
        margin = (self.overlap // 2) * spl
        position = start_sample
        for first in range(0, len(starts), self.chunk_batch):
            group = starts[first : first + self.chunk_batch]
            last_group = first + len(group) == len(starts)
            # PCM up to the stream's committed position will never be played again.
            group_end = min(total, group[-1] + self.chunk) * spl
            if not last_group:
                group_end -= margin
            if group_end <= position:
                continue
            audio = self._decode_chunks(mx.stack([latent[start : start + self.chunk] for start in group]))
            for offset, start in enumerate(group):
                index = first + offset
                end = audio.shape[-1] - (margin if index < len(starts) - 1 else 0)
                absolute_end = start * spl + end
                if absolute_end <= position:
                    continue
                # The end-aligned last chunk may overlap more than the regular margins.
                piece = audio[offset, :, position - start * spl : end].T
                mx.eval(piece)
                yield piece
                position = absolute_end

    def decode(self, latent, *, start_sample=0):
        """Return all requested float32 stereo samples in one array."""
        pieces = list(self.iter_pcm(latent, start_sample=start_sample))
        return mx.concatenate(pieces, axis=0) if pieces else mx.zeros((0, 2), dtype=mx.float32)
