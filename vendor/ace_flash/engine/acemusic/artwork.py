"""Song covers drawn from the song itself: its seed and a hash of its audio envelope.

The Rust service asks the model executor for a cover the first time a song needs one, unless the user
uploaded an image; the executor draws it here and writes a PNG.
"""

import struct
import zlib

import numpy as np

COVER_SIZE = 384


def _features(audio, rng):
    """What the cover takes from the audio: loudness over the song (96 values), a
    spectrogram (32 moments by 48 log-spaced bands) and the spectral brightness, all 0..1."""
    if not len(audio):
        return 0.3 + 0.5 * rng.random(96), rng.random((32, 48)) ** 2, float(rng.random())
    mono = np.asarray(audio, dtype=np.float32).mean(axis=1)
    envelope = np.array(
        [np.sqrt(np.mean(np.square(piece))) if len(piece) else 0.0 for piece in np.array_split(mono, 96)]
    )
    envelope = envelope / max(float(envelope.max()), 1e-9)
    edges = np.unique(np.geomspace(2, 2048, 49).astype(int))
    rows = []
    for moment in range(32):
        start = int((moment + 0.5) * len(mono) / 32)
        frame = mono[start : start + 4096]
        spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame)), 4096))
        rows.append([spectrum[low:high].mean() for low, high in zip(edges[:-1], edges[1:])])
    spectrogram = np.log1p(np.array(rows))
    spectrogram = spectrogram / max(float(spectrogram.max()), 1e-9)
    spectrogram = np.stack(
        [
            np.interp(np.linspace(0, spectrogram.shape[1] - 1, 48), np.arange(spectrogram.shape[1]), row)
            for row in spectrogram
        ]
    )
    weights = spectrogram.mean(axis=0)
    brightness = float((weights * np.arange(48)).sum() / max(float(weights.sum()), 1e-9) / 47)
    return envelope, spectrogram, brightness


# Hand-picked palettes, each dark to light with its accent near the light end. Random hues
# make poor covers; a small set of chosen palettes keeps the whole library looking related.
PALETTES = [
    "0b132b 1c2541 3a506b 5bc0be f6f1d1",
    "03071e 370617 d00000 f48c06 ffba08",
    "10002b 3c096c 7b2cbf c77dff ffd6ff",
    "001219 005f73 0a9396 ee9b00 f4f1de",
    "2b2d42 4a4e69 8d99ae ef233c edf2f4",
    "081c15 1b4332 40916c 95d5b2 fefae0",
    "000000 14213d 3a3a3a fca311 ffffff",
    "231942 5e548e 9f86c0 e0b1cb fff1e6",
    "0d1b2a 1b263b 415a77 ff6b6b e0e1dd",
    "240046 8338ec 3a86ff ff006e ffbe0b",
    "22223b 4a4e69 9a8c98 c9ada7 f2e9e4",
    "3d0c11 7a0f1e d80032 f78764 fffcf2",
    "011627 0b3954 2ec4b6 ff9f1c fdfffc",
    "1b1b1e 373f51 58a4b0 a9bcd0 f4f4f6",
    "14004d 2d00f7 bc00dd f20089 ffb600",
    "1a1a1a 2f3e46 52796f cad2c5 f8f4e3",
    "2a0a3c 5f0f40 9a031e fb8b24 fff3b0",
    "0a0908 22333b 5e503f c6ac8f f2f4f3",
]


def _palette(rng):
    """Five colours, dark to light, as floats; now and then turned around for a light cover."""
    colours = np.array(
        [
            [int(code[i : i + 2], 16) / 255 for i in (0, 2, 4)]
            for code in PALETTES[int(rng.integers(len(PALETTES)))].split()
        ]
    )
    return colours[::-1] if rng.random() < 0.2 else colours


def _flow(x, y, rng, scale=1.0, rounds=3):
    """A smooth turbulent field in about -1..1: sines whose coordinates are bent by earlier sines."""
    u, v = x * scale, y * scale
    for _ in range(rounds):
        first, second = rng.random(2) * 2 * np.pi
        u, v = (
            u + 0.55 * np.sin(1.9 * v + first) + 0.2 * np.sin(4.3 * v + second),
            v + 0.55 * np.sin(2.1 * u + second) + 0.2 * np.sin(3.7 * u + first),
        )
    return np.sin(1.3 * u + rng.random() * 6) * np.cos(1.1 * v + rng.random() * 6)


def _ground(x, y, rng, colours):
    """A mesh gradient: a few soft blobs of the three darker colours, the darkest covering
    most of the square, with the coordinates bent a little so the blobs are not round."""
    u = x + 0.18 * _flow(x, y, rng, 0.9, 2)
    v = y + 0.18 * _flow(y, x, rng, 0.9, 2)
    image = np.zeros(x.shape + (3,))
    total = np.zeros(x.shape)
    # (colour, how many blobs, their size): roughly 60 / 25 / 15 of the area.
    for colour, count, size in ((colours[0], 3, 1.1), (colours[1], 2, 0.75), (colours[2], 2, 0.5)):
        for _ in range(count):
            centre = rng.random(2) * 2.4 - 1.2
            weight = np.exp(-(np.square(u - centre[0]) + np.square(v - centre[1])) / (size * size))
            image += weight[..., None] * colour
            total += weight
    return image / total[..., None]


def _stroke(distance, width):
    """Coverage of a line of the given half-width, soft over about a pixel."""
    return np.clip((width - np.abs(distance)) / 0.006 + 0.5, 0.0, 1.0)


def _ridges(x, y, rng, colours, ground, envelope, spectrogram):
    """Stacked ridge lines, one per moment of the song, each the spectrum at that moment."""
    image = ground.copy()
    lines = int(rng.integers(9, 15))
    column = (x[0] + 1) / 2
    window = np.clip(1.25 - 2.3 * np.abs(column - 0.5), 0.0, 1.0) ** 2  # flat near the edges
    for line in range(lines):
        moment = spectrogram[int(line * 31 / (lines - 1))]
        profile = np.interp(column * 47, np.arange(48), np.convolve(moment, [0.2, 0.6, 0.2], mode="same"))
        curve = -0.5 + 1.25 * line / (lines - 1) - 0.5 * profile * window
        # Each ridge hides what is behind it.
        image = np.where((y > curve[None, :])[..., None], ground, image)
        ink = colours[3] + (colours[4] - colours[3]) * line / (lines - 1)
        image = image + _stroke(y - curve[None, :], 0.009)[..., None] * (ink - image)
    return image


def _sun(x, y, rng, colours, ground, envelope, spectrogram):
    """A disc lit from the accent to the lightest colour, its edge shaped by the loudness."""
    centre = np.array([(rng.random() - 0.5) * 0.3, (rng.random() - 0.5) * 0.3])
    kernel = np.exp(-np.square(np.arange(-8, 9) / 3.5))
    smooth = np.convolve(np.tile(envelope, 3), kernel / kernel.sum(), mode="same")[96:192]
    radius = np.hypot(x - centre[0], y - centre[1])
    around = (np.arctan2(y - centre[1], x - centre[0]) + np.pi) / (2 * np.pi) * 96
    edge = 0.38 + 0.10 * (np.interp(around, np.arange(96), smooth, period=96) - smooth.mean())
    lit = np.clip((y - centre[1] + 0.45) / 0.9, 0.0, 1.0)[..., None]
    disc = colours[4] + (colours[3] - colours[4]) * lit
    image = ground + np.clip((edge - radius) / 0.006 + 0.5, 0.0, 1.0)[..., None] * (disc - ground)
    for ripple in (1, 2):
        image = image + (_stroke(radius - edge - 0.11 * ripple, 0.004) / ripple)[..., None] * (colours[4] - image)
    return image


def _bars(x, y, rng, colours, ground, envelope, spectrogram):
    """The loudness of the song as a row of rounded bars, mirrored about the middle."""
    count = int(rng.integers(20, 44))
    heights = 0.06 + 0.62 * np.array([piece.mean() for piece in np.array_split(envelope, count)])
    position = (x + 0.86) / 1.72 * count
    slot = np.clip(np.floor(position), 0, count - 1).astype(int)
    across = (position - slot - 0.5) * 1.72 / count  # distance from the bar's axis
    half = 0.28 * 1.72 / count
    reach = heights[slot]
    # A bar is a segment of half-length ``reach`` with round ends.
    beyond = np.maximum(np.abs(y) - (reach - half), 0.0)
    inside = (np.hypot(across, beyond) < half) & (position >= 0) & (position < count)
    ink = colours[3] + (colours[4] - colours[3]) * np.clip(0.5 - y, 0.0, 1.0)[..., None]
    return np.where(inside[..., None], ink, ground)


def _arcs(x, y, rng, colours, ground, envelope, spectrogram):
    """Concentric arcs, low bands inside and high bands outside, each as long as its band is loud."""
    count = int(rng.integers(5, 9))
    bands = np.array([piece.mean() for piece in np.array_split(spectrogram.mean(axis=0), count)])
    bands = bands / max(float(bands.max()), 1e-9)
    radius = np.hypot(x, y)
    turn = (np.arctan2(y, x) / (2 * np.pi)) % 1.0
    image = ground.copy()
    for ring in range(count):
        start = rng.random()
        length = 0.2 + 0.72 * bands[ring]
        along = (turn - start) % 1.0
        mask = _stroke(radius - (0.16 + 0.68 * ring / (count - 1)), 0.022) * (along < length)
        ink = colours[4] if ring % 2 else colours[3]
        image = image + mask[..., None] * (ink - image)
    return image


STYLES = (_ridges, _sun, _bars, _arcs)


def cover_pixels(seed, audio, size=COVER_SIZE):
    """A cover, uint8 [size, size, 3], drawn from the song itself.

    One visual system for the whole library: a soft mesh gradient in a hand-picked
    palette, one clear figure taken from the audio in the palette's light colours, and
    film grain. The seed and a hash of the audio envelope choose the palette and the
    figure, so two takes with the same seed still differ.
    """
    plain = np.random.default_rng(abs(int(seed or 0)))
    envelope, spectrogram, _ = _features(audio, plain)
    envelope_hash = zlib.crc32((envelope * 255).astype(np.uint8).tobytes()) if len(audio) else 0
    rng = np.random.default_rng([abs(int(seed or 0)), envelope_hash])
    colours = _palette(rng)
    y, x = np.mgrid[-1 : 1 : size * 1j, -1 : 1 : size * 1j]
    ground = _ground(x, y, rng, colours)
    image = STYLES[int(rng.integers(len(STYLES)))](x, y, rng, colours, ground, envelope, spectrogram)
    image = image + rng.normal(0.0, 0.028, x.shape)[..., None]  # film grain
    return (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


def png(pixels):
    """Encode uint8 [height, width, 3] as a PNG file."""
    height, width, _ = pixels.shape
    rows = b"".join(b"\x00" + row.tobytes() for row in pixels)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")
