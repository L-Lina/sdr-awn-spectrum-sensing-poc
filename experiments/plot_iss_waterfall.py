import struct
import zlib
from pathlib import Path

import numpy as np

# =====================================================
# ISS 2026/11/08 Waterfall visualization
# Original IQ is read-only.
# =====================================================

SRC = Path(
    "data/real_rf/20261108/leo/"
    "iss_438.025MHz_25min_20261108.iq"
)

OUT = Path("results/iss_20261108_initial/waterfall")
OUT.mkdir(parents=True, exist_ok=True)

FS = 1_024_000
FC = 438_025_000

FFT_N = 8192
N_AVG = 32
STEP = 0.25

WIDTH = 1200
DB_MIN = -5
DB_MAX = 25

EVENTS = [
    (390, 570, "repeater_event"),
    (870, 1020, "aprs_event"),
]

VIEWS = [
    (437.70e6, 437.95e6, "wide"),
    (437.78e6, 437.85e6, "zoom"),
]

if not SRC.exists():
    raise FileNotFoundError(SRC)

raw = np.memmap(SRC, dtype=np.uint8, mode="r")

freqs = (
    np.fft.fftshift(np.fft.fftfreq(FFT_N, 1/FS))
    + FC
)

window = np.hanning(FFT_N).astype(np.float32)

search_mask = (
    (freqs >= 437.70e6) &
    (freqs <= 437.95e6)
)

noise_mask = search_mask.copy()

for center in (437_800_000, 437_825_000):
    noise_mask &= np.abs(freqs-center) > 20_000


def save_png(path, rgb):
    """Write RGB PNG using Python standard library."""
    h, w, _ = rgb.shape

    raw_data = b"".join(
        b"\x00" + rgb[y].tobytes()
        for y in range(h)
    )

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw_data, 6))
        + chunk(b"IEND", b"")
    )

    path.write_bytes(png)


def make_rgb(data):
    """Convert relative power into a heatmap."""
    v = np.clip(
        (data - DB_MIN) / (DB_MAX - DB_MIN),
        0, 1
    )

    palette = np.array([
        [8, 12, 35],
        [40, 30, 100],
        [110, 40, 130],
        [210, 75, 80],
        [250, 160, 55],
        [255, 245, 170],
    ], dtype=np.float32)

    pos = v * (len(palette)-1)
    idx = np.minimum(pos.astype(int), len(palette)-2)
    frac = (pos - idx)[..., None]

    rgb = (
        palette[idx] * (1-frac)
        + palette[idx+1] * frac
    )

    return np.clip(rgb, 0, 255).astype(np.uint8)


def resize_frequency(data, width):
    """Max pooling preserves narrow spectral peaks."""
    n = data.shape[1]

    if n >= width:
        edges = np.linspace(0, n, width+1, dtype=int)

        return np.stack([
            np.max(data[:, edges[k]:edges[k+1]], axis=1)
            for k in range(width)
        ], axis=1)

    idx = np.linspace(0, n-1, width).round().astype(int)
    return data[:, idx]


print("=== ISS WATERFALL ANALYSIS ===")
print("Source:", SRC)
print("Sample rate:", FS)
print("FFT resolution:", FS/FFT_N, "Hz")
print("Time resolution:", STEP, "seconds")
print("Color scale:", DB_MIN, "to", DB_MAX, "dB")
print()

for start_sec, end_sec, event in EVENTS:

    spectra = []

    times = np.arange(start_sec, end_sec, STEP)

    print(f"Processing {event}: {len(times)} frames")

    for k, sec in enumerate(times):

        start = int(sec * FS) * 2
        count = FFT_N * N_AVG * 2

        u = np.asarray(raw[start:start+count])

        if len(u) != count:
            raise ValueError("Incomplete IQ frame")

        i = (u[0::2].astype(np.float32)-127.5)/127.5
        q = (u[1::2].astype(np.float32)-127.5)/127.5

        x = (i + 1j*q).reshape(N_AVG, FFT_N)

        x -= x.mean(axis=1, keepdims=True)

        spec = np.fft.fftshift(
            np.fft.fft(x*window, axis=1),
            axes=1
        )

        power = np.mean(np.abs(spec)**2, axis=0)

        noise = max(
            float(np.median(power[noise_mask])),
            1e-20
        )

        db = 10*np.log10(
            np.maximum(power, 1e-20)/noise
        )

        spectra.append(db)

        if (k+1) % 100 == 0:
            print(
                f"  Progress: {k+1}/{len(times)}",
                flush=True
            )

    spectra = np.asarray(spectra)

    for f_low, f_high, view in VIEWS:

        mask = (
            (freqs >= f_low) &
            (freqs <= f_high)
        )

        data = spectra[:, mask]

        data = resize_frequency(data, WIDTH)

        rgb = make_rgb(data)

        filename = (
            f"{event}_waterfall_{view}.png"
        )

        dst = OUT / filename

        save_png(dst, rgb)

        print("Saved:", dst)
        print(
            f"  Frequency: {f_low/1e6:.3f}"
            f" - {f_high/1e6:.3f} MHz"
        )
        print("  Shape:", rgb.shape)

    print()

print("=== WATERFALL COMPLETE ===")
print("Original IQ unchanged.")
print("Output directory:", OUT)
