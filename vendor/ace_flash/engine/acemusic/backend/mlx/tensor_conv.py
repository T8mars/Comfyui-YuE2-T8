"""Stride-1 2-D convolution on the Apple GPU tensor matmul primitive (M5 and later).

MLX's matmul uses the Metal 4 tensor primitive on these GPUs; its convolution kernels do
not, and run at about a quarter of the matmul rate. This kernel computes the convolution
as the implicit GEMM ``[positions, taps * channels] @ [taps * channels, out]`` on that
primitive. Each simdgroup (32 threads) owns a 32x32 output tile and reads the rows of the
left matrix straight from the input: for one kernel tap, consecutive channels of an output
position are consecutive values in memory, so there is no unfold buffer and no padded
copy (taps that fall outside the image read a row of zeros).

The output channels may come in groups that use different padding along the width: the
phases of a transposed convolution, which are then written already interleaved. What
follows the convolution in the decoder is applied before the result is stored: the bias,
the block's shortcut, and the Snake activation.

FP16 inputs and weights, FP32 accumulation.
"""

import platform

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// One 16x16 times 16x32 multiply-accumulate; every thread holds 8 values of each 16x16 fragment.
inline void tensor_mma(thread float* c0, thread float* c1, const thread half* a, const thread half* b0, const thread half* b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        ta[i] = a[i];
        tb[i] = b0[i]; tb[8 + i] = b1[i];
        tc[i] = c0[i]; tc[8 + i] = c1[i];
    }
    op.run(ta, tb, tc);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
}
"""

# The small fixed loops must be unrolled: left as loops they halve the kernel's speed.
_UNROLL = "#pragma clang loop unroll(full)"

_SOURCE = """
    // Tile of this simdgroup: 32 output positions by 32 output channels. Pairs of
    // threadgroups along x share their output columns (the weights they read).
    const uint3 block = threadgroup_position_in_grid;
    const uint group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int block_row = (int(block.y) << 1) + (int(block.x) & 1);
    const int block_column = int(block.x) >> 1;
    const int row0 = block_row * 64 + 32 * int(group / 4);
    const int col0 = block_column * 128 + 32 * int(group % 4);
    if (row0 >= POSITIONS || col0 >= OUT) return;
    // Coordinates of this thread's values inside a 16x16 fragment: rows fm, fm + 8; columns fn .. fn + 3.
    const int quad = int(lane >> 2);
    const int fm = (quad & 4) | int((lane >> 1) & 3);
    const int fn = ((quad & 2) | int(lane & 1)) * 4;

    // This thread's four output positions and where each starts in the input.
    int position[4];
    int height[4];
    int column[4];
    const device half* origin[4];
    UNROLL
    for (int r = 0; r < 4; r++) {
        position[r] = row0 + (r >> 1) * 16 + fm + (r & 1) * 8;
        column[r] = position[r] & (WIDTH - 1);
        height[r] = (position[r] >> LOG_WIDTH) & (HEIGHT - 1);
        origin[r] = (const device half*)x + size_t(position[r]) * CHANNELS + fn;
    }
    // The output channels of one tile belong to one group; groups differ in their low padding along the width.
    const int low_width = col0 >= GROUP_OUT ? LOW_WIDTH_1 : LOW_WIDTH_0;

    float sum[2][2][8];
    UNROLL
    for (int m = 0; m < 2; m++)
    UNROLL
    for (int n = 0; n < 2; n++)
    UNROLL
    for (int i = 0; i < 8; i++) sum[m][n][i] = 0;

    for (int tap_height = 0; tap_height < KERNEL_HEIGHT; tap_height++)
    for (int tap_width = 0; tap_width < KERNEL_WIDTH; tap_width++) {
        const int tap = tap_height * KERNEL_WIDTH + tap_width;
        const int step_height = tap_height - LOW_HEIGHT;
        const int step_width = tap_width - low_width;
        const int shift = (step_height * WIDTH + step_width) * CHANNELS;
        // A tap outside the image reads zeros.
        const device half* row[4];
        UNROLL
        for (int r = 0; r < 4; r++) {
            const bool inside = uint(height[r] + step_height) < uint(HEIGHT) && uint(column[r] + step_width) < uint(WIDTH);
            row[r] = inside ? origin[r] + shift : (const device half*)zeros + fn;
        }
        const device half* weight = (const device half*)w + (size_t(tap) * CHANNELS + fm) * OUT + col0 + fn;
        for (int channel = 0; channel < CHANNELS; channel += 32) {
            half a[2][2][8];   // [position fragment][channel fragment]
            half b[2][2][8];   // [channel fragment][output fragment]
            UNROLL
            for (int m = 0; m < 2; m++)
            UNROLL
            for (int k = 0; k < 2; k++)
            UNROLL
            for (int i = 0; i < 2; i++) {
                const device half* source = row[m * 2 + i] + (channel + k * 16);
                UNROLL
                for (int j = 0; j < 4; j++) a[m][k][i * 4 + j] = source[j];
            }
            UNROLL
            for (int k = 0; k < 2; k++)
            UNROLL
            for (int n = 0; n < 2; n++)
            UNROLL
            for (int i = 0; i < 2; i++) {
                const device half* source = weight + ((channel + k * 16 + i * 8) * OUT + n * 16);
                UNROLL
                for (int j = 0; j < 4; j++) b[k][n][i * 4 + j] = source[j];
            }
            UNROLL
            for (int m = 0; m < 2; m++)
            UNROLL
            for (int k = 0; k < 2; k++)
                tensor_mma(sum[m][0], sum[m][1], a[m][k], b[k][0], b[k][1]);
        }
    }

    UNROLL
    for (int m = 0; m < 2; m++)
    UNROLL
    for (int n = 0; n < 2; n++)
    UNROLL
    for (int i = 0; i < 2; i++) {
        const int r = m * 2 + i;
        const int first = col0 + n * 16 + fn;
        const size_t at = size_t(position[r]) * OUT + first;
        UNROLL
        for (int j = 0; j < 4; j++) {
            float value = sum[m][n][i * 4 + j] + float(bias[first + j]);
            EPILOGUE
            y[at + j] = half(value);
        }
    }
"""

# The shortcut is at the input resolution, one value per position and output channel of a phase.
_ADD_SHORTCUT = (
    "value += float(shortcut[size_t(position[r]) * SHORTCUT_CHANNELS + ((first + j) & (SHORTCUT_CHANNELS - 1))]);"
)
# The same result with the next block's Snake applied, as a second output. In the interleaved
# layout the frequency bin of a value is its position's column times the phases, plus its phase.
_SNAKE_NEXT = """{
                const float stored = float(half(value));
                const int bin = column[r] * PHASES + ((first + j) / SHORTCUT_CHANNELS);
                const float wave = sin(stored * float(next_alpha[bin]));
                z[at + j] = half(fma(float(next_inverse_beta[bin]) * wave, wave, stored));
            }"""
# Snake with per-frequency factors, on the value as it would have been stored.
_SNAKE = """value = float(half(value));
            const float wave = sin(value * float(alpha[column[r]]));
            value = fma(float(inverse_beta[column[r]]) * wave, wave, value);"""


def available():
    """Same rule as MLX uses for its tensor matmul kernels: macOS 26.2 and an Apple GPU of
    generation 17 (M5) or later, 18 for the phone-class architecture."""
    architecture = mx.device_info().get("architecture", "")
    digits = "".join(character for character in architecture.partition("_g")[2] if character.isdigit())
    if not mx.metal.is_available() or digits == "":
        return False
    system = tuple(int(part) for part in platform.mac_ver()[0].split(".")[:2])
    return system >= (26, 2) and int(digits) >= (18 if architecture.endswith("p") else 17)


def _power_of_two(value):
    return value & (value - 1) == 0


def outputs_of(layer):
    return ("y", "z") if layer.snake_next else ("y",)


class TensorConv:
    """One convolution layer whose output keeps the input's height and width.

    ``groups`` is a list of ``(weight [out, kernel_h, kernel_w, in], (low_h, low_w))``: one
    entry for an ordinary convolution, two for the two padding groups of a transposed
    convolution along the width, whose output channels are concatenated. ``shortcut``
    and ``snake`` select what is applied to the result before it is stored; ``snake_next``
    adds a second output, the result after the next block's Snake.
    """

    def __init__(self, groups, bias=None, *, shortcut=False, snake=False, snake_next=False):
        weights = [weight for weight, _ in groups]
        self.group_out, self.kernel_h, self.kernel_w, self.channels = weights[0].shape
        self.out = self.group_out * len(groups)
        self.lows = [tuple(low) for _, low in groups]
        # [taps * in, out], the right matrix of the implicit GEMM; the only copy of the weight.
        self.weight = mx.contiguous(
            mx.concatenate([weight.transpose(1, 2, 3, 0).reshape(-1, self.group_out) for weight in weights], axis=1)
        )
        self.bias = bias if bias is not None else mx.zeros((self.out,), dtype=self.weight.dtype)
        self.zeros = mx.zeros((self.channels + 32,), dtype=self.weight.dtype)
        self.shortcut, self.snake, self.snake_next = shortcut, snake, snake_next
        self.kernels = {}

    def arrays(self):
        return [self.weight, self.bias, self.zeros]

    def _kernel(self, height, width, shortcut_channels):
        if (height, width) not in self.kernels:
            constants = dict(
                OUT=self.out,
                GROUP_OUT=self.group_out,
                CHANNELS=self.channels,
                KERNEL_HEIGHT=self.kernel_h,
                KERNEL_WIDTH=self.kernel_w,
                LOW_HEIGHT=self.lows[0][0],
                LOW_WIDTH_0=self.lows[0][1],
                LOW_WIDTH_1=self.lows[-1][1],
                WIDTH=width,
                LOG_WIDTH=width.bit_length() - 1,
                HEIGHT=height,
                SHORTCUT_CHANNELS=shortcut_channels,
                PHASES=self.out // shortcut_channels,
            )
            epilogue = (
                (_ADD_SHORTCUT if self.shortcut else "")
                + (_SNAKE if self.snake else "")
                + (_SNAKE_NEXT if self.snake_next else "")
            )
            source = _SOURCE.replace("EPILOGUE", epilogue).replace("UNROLL", _UNROLL)
            # Longest names first: LOG_WIDTH contains WIDTH.
            for name in sorted(constants, key=len, reverse=True):
                source = source.replace(name, str(constants[name]))
            inputs = (
                ["x", "w", "bias", "zeros"]
                + ["shortcut"] * self.shortcut
                + ["alpha", "inverse_beta"] * self.snake
                + ["next_alpha", "next_inverse_beta"] * self.snake_next
            )
            self.kernels[height, width] = mx.fast.metal_kernel(
                name=f"tensor_conv_{self.kernel_h}x{self.kernel_w}_{self.channels}_{self.out}_{height}_{width}"
                f"_{int(self.shortcut)}{int(self.snake)}{int(self.snake_next)}_{self.lows[0][1]}{self.lows[-1][1]}",
                input_names=inputs,
                output_names=["y", "z"] if self.snake_next else ["y"],
                header=_HEADER,
                source=source,
            )
        return self.kernels[height, width]

    def _plain(self, x, shortcut, alpha, inverse_beta, next_alpha, next_inverse_beta):
        """The same result from MLX's own operations, for sizes the kernel does not take."""
        parts = []
        for index, (low_h, low_w) in enumerate(self.lows):
            weight = self.weight[:, index * self.group_out : (index + 1) * self.group_out]
            weight = weight.reshape(self.kernel_h, self.kernel_w, self.channels, self.group_out).transpose(3, 0, 1, 2)
            high = [self.kernel_h - 1 - low_h, self.kernel_w - 1 - low_w]
            parts.append(mx.conv_general(x, weight, padding=([low_h, low_w], high)))
        y = mx.concatenate(parts, axis=-1) + self.bias
        if self.shortcut:
            y = y + mx.tile(shortcut, (1, 1, 1, self.out // shortcut.shape[-1]))
        if self.snake:
            y = y + inverse_beta[:, None] * mx.square(mx.sin(y * alpha[:, None]))
        if self.snake_next:
            batch, height, width, _ = y.shape
            bins = y.reshape(batch, height, next_alpha.shape[0], -1)
            z = bins + next_inverse_beta[:, None] * mx.square(mx.sin(bins * next_alpha[:, None]))
            return y, z.reshape(y.shape)
        return y

    def __call__(self, x, shortcut=None, alpha=None, inverse_beta=None, next_alpha=None, next_inverse_beta=None):
        """x [batch, height, width, in] -> [batch, height, width, out] (a pair with ``snake_next``)."""
        batch, height, width, _ = x.shape
        positions = batch * height * width
        if not (_power_of_two(height) and _power_of_two(width) and positions % 64 == 0):
            # The kernel locates a position with shifts and masks.
            return self._plain(x, shortcut, alpha, inverse_beta, next_alpha, next_inverse_beta)
        inputs = [x, self.weight, self.bias, self.zeros]
        if self.shortcut:
            inputs.append(shortcut)
        if self.snake:
            inputs += [alpha, inverse_beta]
        if self.snake_next:
            inputs += [next_alpha, next_inverse_beta]
        # Threadgroups of 256 threads cover 64 positions by 128 output channels.
        shape = (batch, height, width, self.out)
        outputs = self._kernel(height, width, shortcut.shape[-1] if self.shortcut else self.out)(
            inputs=inputs,
            template=[("POSITIONS", positions)],
            grid=(256 * 2 * -(-self.out // 128), -(-(positions // 64) // 2), 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape] * len(outputs_of(self)),
            output_dtypes=[x.dtype] * len(outputs_of(self)),
        )
        return tuple(outputs) if self.snake_next else outputs[0]


# A convolution with at most 16 output channels (the decoder's last layer). The GEMM is
# turned around so that the wide side of the primitive carries positions instead of
# output channels: [out, taps * channels] @ [taps * channels, positions]. A simdgroup owns
# 32 consecutive positions of one image row.
_NARROW_SOURCE = """
    const int row0 = (int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup)) * 32;
    if (row0 >= POSITIONS) return;
    const uint lane = thread_index_in_simdgroup;
    const int quad = int(lane >> 2);
    const int fm = (quad & 4) | int((lane >> 1) & 3);
    const int fn = ((quad & 2) | int(lane & 1)) * 4;
    const int column0 = row0 & (WIDTH - 1);
    const int height = (row0 >> LOG_WIDTH) & (HEIGHT - 1);

    float sum[2][8];
    UNROLL
    for (int f = 0; f < 2; f++)
    UNROLL
    for (int i = 0; i < 8; i++) sum[f][i] = 0;

    for (int tap_height = 0; tap_height < KERNEL_HEIGHT; tap_height++)
    for (int tap_width = 0; tap_width < KERNEL_WIDTH; tap_width++) {
        const int tap = tap_height * KERNEL_WIDTH + tap_width;
        const int step_height = tap_height - LOW_HEIGHT;
        const int step_width = tap_width - LOW_WIDTH;
        const bool inside_height = uint(height + step_height) < uint(HEIGHT);
        // This thread's eight positions; a tap outside the image reads zeros.
        const device half* source[8];
        UNROLL
        for (int f = 0; f < 2; f++)
        UNROLL
        for (int j = 0; j < 4; j++) {
            const int offset = f * 16 + fn + j;
            const bool inside = inside_height && uint(column0 + offset + step_width) < uint(WIDTH);
            const int from = row0 + offset + step_height * WIDTH + step_width;
            source[f * 4 + j] = inside ? (const device half*)x + size_t(from) * CHANNELS + fm : (const device half*)zeros;
        }
        for (int channel = 0; channel < CHANNELS; channel += 16) {
            half a[8];      // weights: rows are output channels, columns 16 input channels
            half b[2][8];   // inputs: rows are 16 input channels, columns positions
            UNROLL
            for (int i = 0; i < 2; i++) {
                const int out = fm + i * 8;
                UNROLL
                for (int j = 0; j < 4; j++)
                    a[i * 4 + j] = out < OUT ? w[(size_t(out) * TAPS + tap) * CHANNELS + channel + fn + j] : half(0);
            }
            UNROLL
            for (int f = 0; f < 2; f++)
            UNROLL
            for (int i = 0; i < 2; i++)
            UNROLL
            for (int j = 0; j < 4; j++) b[f][i * 4 + j] = source[f * 4 + j][channel + i * 8];
            tensor_mma(sum[0], sum[1], a, b[0], b[1]);
        }
    }

    UNROLL
    for (int f = 0; f < 2; f++)
    UNROLL
    for (int i = 0; i < 2; i++) {
        const int out = fm + i * 8;
        UNROLL
        for (int j = 0; j < 4; j++)
            if (out < OUT) y[size_t(row0 + f * 16 + fn + j) * OUT + out] = half(sum[f][i * 4 + j] + float(bias[out]));
    }
"""


class NarrowTensorConv:
    """A convolution with at most 16 output channels; ``weight`` is [out, kernel_h, kernel_w, in]."""

    def __init__(self, weight, bias, low):
        self.out, self.kernel_h, self.kernel_w, self.channels = weight.shape
        self.low = tuple(low)
        self.weight, self.bias = weight, bias
        self.zeros = mx.zeros((self.channels + 16,), dtype=weight.dtype)
        self.kernels = {}

    def arrays(self):
        return [self.weight, self.bias, self.zeros]

    def _kernel(self, height, width):
        if (height, width) not in self.kernels:
            constants = dict(
                OUT=self.out,
                CHANNELS=self.channels,
                TAPS=self.kernel_h * self.kernel_w,
                KERNEL_HEIGHT=self.kernel_h,
                KERNEL_WIDTH=self.kernel_w,
                LOW_HEIGHT=self.low[0],
                LOW_WIDTH=self.low[1],
                WIDTH=width,
                LOG_WIDTH=width.bit_length() - 1,
                HEIGHT=height,
            )
            source = _NARROW_SOURCE.replace("UNROLL", _UNROLL)
            for name in sorted(constants, key=len, reverse=True):
                source = source.replace(name, str(constants[name]))
            self.kernels[height, width] = mx.fast.metal_kernel(
                name=f"narrow_tensor_conv_{self.kernel_h}x{self.kernel_w}_{self.channels}_{self.out}_{height}_{width}",
                input_names=["x", "w", "bias", "zeros"],
                output_names=["y"],
                header=_HEADER,
                source=source,
            )
        return self.kernels[height, width]

    def __call__(self, x):
        """x [batch, height, width, in] -> [batch, height, width, out]."""
        batch, height, width, _ = x.shape
        positions = batch * height * width
        if not (_power_of_two(height) and _power_of_two(width) and width % 32 == 0):
            high = [self.kernel_h - 1 - self.low[0], self.kernel_w - 1 - self.low[1]]
            return mx.conv_general(x, self.weight, padding=(list(self.low), high)) + self.bias
        (y,) = self._kernel(height, width)(
            inputs=[x, self.weight, self.bias, self.zeros],
            template=[("POSITIONS", positions)],
            grid=(256 * -(-positions // 256), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(batch, height, width, self.out)],
            output_dtypes=[x.dtype],
        )
        return y
