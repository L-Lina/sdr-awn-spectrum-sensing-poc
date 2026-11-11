"""
Real satellite-band RF capture (2026-11-08, 438.025 MHz LEO pass) -> formal
AWN inference pipeline.

WHAT THIS SCRIPT IS
-------------------
A standalone experiment entry point that feeds the 2026-11-08 real RTL-SDR
capture

    data/real_rf/20261108/leo/iss_438.025MHz_25min_20261108.iq

into the SAME formal sensing -> alignment -> normalize -> real-AWN chain every
other formal round in this repo uses:

    src/sensing/energy_detection.py : energy_detect / mask_to_regions /
                                      merge_close_regions / filter_by_min_length
    src/sensing/segmentation.py     : select_aligned_segments (max-energy)
    src/sensing/normalize.py        : apply_awn_preprocess / to_awn_input
    src/adapters/awn_adapter.py     : AWNModelAdapter (real checkpoint)

It NEVER calls dummy_awn_inference. The real backend is verified up front
(import, checkpoint load, status == "ok", input/output shape) and the run is
ABORTED rather than allowed to silently fall back; every per-segment row also
re-checks the backend/status reported by that individual inference call.

WHY IT IS NOT run_cfile_pipeline.py
-----------------------------------
experiments/run_cfile_pipeline.py loads a whole IQ file into RAM through
src/io/iq_file_source.py:load_iq_file (which also SHA256s the file via
Path.read_bytes()). This capture is 3,069,968,384 bytes / 1,534,984,192
complex samples -- loading or read_bytes()-ing it is not an option. This
script therefore:

  * np.memmap's the raw uint8 file read-only and slices only the byte range
    that the requested time segment needs (one 1-second chunk at a time plus
    a filter/resampler guard band), so peak RSS stays ~O(one chunk), not
    O(file);
  * SHA256s the file by STREAMING it in 4 MiB blocks (same approach as
    src/utils/pipeline.py:_sha256_file), never by reading it whole.

It also adds the three DSP stages a 438 MHz narrowband satellite capture
needs and which no existing entry point has, because none of the previous
real-RF rounds needed a frequency translation:

  1. unsigned-uint8 -> complex64 conversion at the EXACT convention
     src/io/iq_file_source.py already documents for RTL-SDR captures --
     DEFAULT_UINT8_CENTER (127.5) and DEFAULT_UINT8_SCALE (1/127.5) are
     IMPORTED from that module rather than re-typed here, so this script
     cannot drift from the formal loader's uint8 semantics. The scale is one
     fixed linear constant for the whole capture, so relative amplitude
     (burst-vs-noise-floor structure, absolute dB changes over the pass) is
     preserved exactly; nothing is per-chunk AGC'd or re-normalized at this
     stage. The capture is NOT pretended to be complex64 on disk.
  2. digital downconversion (DDC) of a candidate centre frequency to
     baseband, exp(-j*2*pi*df*n/fs_in) with df = candidate - capture centre,
     using ABSOLUTE sample index n (so the local-oscillator phase of a chunk
     does not depend on which chunk boundary it was read at), followed by a
     linear-phase FIR channel-select low-pass (scipy.signal.firwin, Hamming)
     at the configured passband. Every one of these parameters is recorded
     per row and in the manifest.
  3. 1.024 MS/s -> 1.000 MS/s polyphase resampling via
     scipy.signal.resample_poly(up=125, down=128) -- the exact rational
     ratio 1_000_000/1_024_000 = 125/128, asserted at startup, not an
     approximation. The AWN model, its checkpoint and its training data are
     untouched: the CAPTURE is brought to the rate the pipeline uses, never
     the reverse.

Filter and resampler edge transients are removed structurally rather than
tolerated: each chunk is read with a guard band of GUARD_SAMPLES_IN (a
multiple of 128, so it maps to a whole number of output samples) plus
numtaps//2 on each side, convolved in mode="valid", resampled, and then
trimmed back to exactly fs_out samples. Every emitted segment therefore
contains only fully-settled filter output.

NO GROUND TRUTH, NO ACCURACY
----------------------------
A real over-the-air capture has no modulation label. This script never
accepts, computes, derives or writes a true_label_mod, accuracy,
attack-success or any correctness metric -- only the model's own predicted
class, its softmax confidence and the full 11-class probability vector.
Frequencies are reported as CANDIDATES only; nothing here identifies a
satellite, a transmitter or a protocol.

OUT OF SCOPE THIS ROUND (deliberately not implemented): adversarial attacks,
Top-K defense, AWN retraining, any model-architecture change.

READ-ONLY GUARANTEES
--------------------
Opens the IQ capture with np.memmap(..., mode="r") and the checkpoint through
torch.load(); never writes outside --output-dir; refuses to start if
--output-dir already holds an awn_predictions.csv unless --overwrite is
given. Does not modify external/AWN, external/adversarial-rf, the checkpoint,
or any existing results/ directory.

USAGE
-----
    python experiments/run_iss_real_rf_awn.py \
        --output-dir results/meeting_20261110/iss_awn
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scipy.signal import firwin, fftconvolve, resample_poly  # noqa: E402

from src.adapters.awn_adapter import (  # noqa: E402
    AWNModelAdapter,
    _REAL_MODEL_SOURCE,
    _import_error as _awn_import_error,
    _real_AWN_cls,
)
from src.io.iq_file_source import (  # noqa: E402
    DEFAULT_UINT8_CENTER,
    DEFAULT_UINT8_SCALE,
)
from src.sensing.energy_detection import (  # noqa: E402
    energy_detect,
    filter_by_min_length,
    mask_to_regions,
    merge_close_regions,
)
from src.sensing.normalize import apply_awn_preprocess, to_awn_input  # noqa: E402
from src.sensing.radioml_source import RML2016_10A_CLASSES  # noqa: E402
from src.sensing.segmentation import select_aligned_segments  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Capture parameters -- the as-recorded facts of the 2026-11-08 session.
# ---------------------------------------------------------------------------
DEFAULT_IQ_PATH = "data/real_rf/20261108/leo/iss_438.025MHz_25min_20261108.iq"
CAPTURE_CENTER_HZ = 438_025_000.0
CAPTURE_SAMPLE_RATE = 1_024_000.0
CAPTURE_RECEIVER = "NESDR / RTL-SDR"
CAPTURE_GAIN_DB = 42.0
CAPTURE_IQ_FORMAT = "interleaved_uint8"
EXPECTED_COMPLEX_SAMPLES = 1_534_984_192
EXPECTED_FILE_BYTES = 3_069_968_384

# AWN input/rate contract.
AWN_SAMPLE_RATE = 1_000_000
AWN_SEG_LEN = 128
AWN_N_CLASSES = 11

# Candidate centre frequencies (CANDIDATES -- not confirmed emitters).
DRIFT_CANDIDATE_HZ = 437_805_125.0
BURST_CANDIDATE_HZ = 437_821_250.0

# Channel-select FIR / guard-band geometry.
DEFAULT_PASSBAND_HZ = 12_500.0   # total channel width; cutoff = passband/2
DEFAULT_FIR_NUMTAPS = 2049       # odd -> symmetric linear phase
GUARD_SAMPLES_IN = 2048          # multiple of 128 -> whole output samples

CLASS_NAMES: List[str] = [
    name for name, _idx in sorted(RML2016_10A_CLASSES.items(), key=lambda kv: kv[1])
]

PRED_FIELDS: List[str] = [
    # --- required core record ---
    "scenario",
    "elapsed_sec",
    "candidate_center_frequency_hz",
    "segment_start",
    "segment_end",
    "input_power",
    "predicted_modulation",
    "confidence",
    "inference_latency_ms",
    "awn_backend",
    "status",
    # --- provenance / identification ---
    "segment_id",
    "scenario_role",
    "selection_mode",
    "candidate_label",
    "segment_start_elapsed_sec",
    "segment_end_elapsed_sec",
    "segment_start_abs_sample_in",
    "input_sha256",
    # --- frequency-conversion parameters ---
    "capture_center_hz",
    "ddc_offset_hz",
    "passband_hz",
    "fir_numtaps",
    "sample_rate_in",
    "sample_rate_out",
    "resample_up",
    "resample_down",
    # --- sensing / alignment parameters and outcome ---
    "sensing_window",
    "threshold_factor",
    "noise_floor_mode",
    "external_noise_floor",
    "chunk_occupied_samples",
    "chunk_region_count_raw",
    "chunk_region_count_kept",
    "region_idx",
    "detected_region_start",
    "detected_region_end",
    "detected_region_len",
    "alignment_policy",
    "segment_hop",
    "candidate_count",
    "selected_window_power",
    "segment_power_rel_noise_floor_db",
    # --- AWN input handling + outputs ---
    "awn_preprocess",
    "awn_input_shape",
    "awn_logits_shape",
    "awn_status",
    "top2_modulation",
    "top2_confidence",
    "confidence_margin",
    "awn_preprocess_secondary",
    "predicted_modulation_secondary",
    "confidence_secondary",
    "inference_latency_ms_secondary",
] + [f"prob_{c}" for c in CLASS_NAMES]


@dataclass
class Scenario:
    name: str
    role: str                 # "background" | "candidate"
    t_start: float
    t_end: float
    candidate_hz: float
    candidate_label: str
    noise_floor_from: str     # scenario name whose background calibration to use
    description: str = ""

    # filled in at run time
    noise_floor: Optional[float] = field(default=None, init=False)
    floor_per_chunk: List[float] = field(default_factory=list, init=False)


def default_scenarios() -> List[Scenario]:
    return [
        Scenario(
            name="background_drift_candidate",
            role="background",
            t_start=60.0,
            t_end=120.0,
            candidate_hz=DRIFT_CANDIDATE_HZ,
            candidate_label="drift_candidate",
            noise_floor_from="background_drift_candidate",
            description=(
                "Background control, drift-candidate channel. Also the noise-floor "
                "calibration source for scenario 'drift_candidate'."
            ),
        ),
        Scenario(
            name="background_burst_candidate",
            role="background",
            t_start=60.0,
            t_end=120.0,
            candidate_hz=BURST_CANDIDATE_HZ,
            candidate_label="burst_candidate",
            noise_floor_from="background_burst_candidate",
            description=(
                "Background control, burst-candidate channel. Also the noise-floor "
                "calibration source for scenario 'burst_candidate'."
            ),
        ),
        Scenario(
            name="drift_candidate",
            role="candidate",
            t_start=430.0,
            t_end=530.0,
            candidate_hz=DRIFT_CANDIDATE_HZ,
            candidate_label="drift_candidate",
            noise_floor_from="background_drift_candidate",
            description="Drift candidate segment, 430-530 s.",
        ),
        Scenario(
            name="burst_candidate",
            role="candidate",
            t_start=930.0,
            t_end=970.0,
            candidate_hz=BURST_CANDIDATE_HZ,
            candidate_label="burst_candidate",
            noise_floor_from="background_burst_candidate",
            description="Burst candidate segment, 930-970 s.",
        ),
    ]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def softmax_np(logits_1d: np.ndarray) -> np.ndarray:
    z = logits_1d.astype(np.float64) - float(np.max(logits_1d))
    e = np.exp(z)
    return e / float(np.sum(e))


def sha256_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def sha256_file_streamed(path: Path, block: int = 1 << 22) -> str:
    """Streamed file hash -- never loads the 2.9 GB capture into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def _run(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=REPO_ROOT, text=True).strip()
        except Exception as exc:  # noqa: BLE001
            return f"<error: {exc}>"

    return {
        "git_commit": _run(["git", "rev-parse", "HEAD"]),
        "git_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_status_porcelain": _run(["git", "status", "--porcelain"]),
    }


def env_state(checkpoint_path: Path) -> dict:
    import scipy
    import torch

    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "device": "cpu",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "memory_measurement_method": (
            "resource.getrusage(RUSAGE_SELF).ru_maxrss (Linux, KB, process peak RSS)"
        ),
    }


# ---------------------------------------------------------------------------
# DSP front end
# ---------------------------------------------------------------------------
class ChannelFrontEnd:
    """memmap slice -> uint8->complex64 -> DDC -> FIR channel select ->
    polyphase resample to AWN_SAMPLE_RATE, with all edge transients trimmed.

    One instance per capture; the FIR taps are designed once and reused.
    """

    def __init__(
        self,
        iq_path: Path,
        fs_in: float,
        fc_hz: float,
        fs_out: int,
        passband_hz: float,
        numtaps: int,
    ) -> None:
        if numtaps % 2 == 0:
            raise ValueError(f"--fir-numtaps must be odd (symmetric FIR), got {numtaps}")
        if passband_hz <= 0 or passband_hz >= fs_in:
            raise ValueError(f"--passband-hz must satisfy 0 < passband < fs_in, got {passband_hz}")
        if GUARD_SAMPLES_IN % 128 != 0:
            raise AssertionError("GUARD_SAMPLES_IN must be a multiple of 128")

        ratio = Fraction(int(fs_out), int(fs_in)).limit_denominator()
        if ratio * int(fs_in) != int(fs_out):
            raise AssertionError(f"resample ratio {ratio} is not exact for {fs_in} -> {fs_out}")
        self.up = int(ratio.numerator)
        self.down = int(ratio.denominator)
        if (GUARD_SAMPLES_IN * self.up) % self.down != 0:
            raise AssertionError(
                f"guard band {GUARD_SAMPLES_IN} does not map to a whole number of output "
                f"samples for up/down = {self.up}/{self.down}"
            )
        self.guard_out = GUARD_SAMPLES_IN * self.up // self.down

        self.iq_path = iq_path
        self.fs_in = float(fs_in)
        self.fc_hz = float(fc_hz)
        self.fs_out = int(fs_out)
        self.passband_hz = float(passband_hz)
        self.numtaps = int(numtaps)
        self.cutoff_hz = self.passband_hz / 2.0

        file_bytes = iq_path.stat().st_size
        if file_bytes % 2 != 0:
            raise ValueError(
                f"{iq_path} has an odd byte count ({file_bytes}); interleaved uint8 I/Q "
                "requires an even number of bytes"
            )
        self.file_bytes = file_bytes
        self.total_complex_samples = file_bytes // 2
        self.raw = np.memmap(iq_path, dtype=np.uint8, mode="r")

        self.taps = firwin(
            self.numtaps, self.cutoff_hz, fs=self.fs_in, window="hamming"
        ).astype(np.float32)
        # Transition width of a Hamming-windowed FIR ~ 3.3 * fs / numtaps.
        self.transition_hz = 3.3 * self.fs_in / self.numtaps

        print(
            f"[frontend] capture={iq_path} bytes={file_bytes} complex_samples="
            f"{self.total_complex_samples}"
        )
        print(
            f"[frontend] fs_in={self.fs_in:.0f} fc={self.fc_hz:.0f} -> fs_out={self.fs_out} "
            f"(resample_poly up={self.up} down={self.down}, exact)"
        )
        print(
            f"[frontend] channel FIR: numtaps={self.numtaps} window=hamming "
            f"passband={self.passband_hz:.0f} Hz (cutoff={self.cutoff_hz:.0f} Hz, "
            f"~{self.transition_hz:.0f} Hz transition), guard_in={GUARD_SAMPLES_IN} "
            f"guard_out={self.guard_out}"
        )

    def describe(self) -> dict:
        return {
            "iq_path": str(self.iq_path),
            "file_size_bytes": self.file_bytes,
            "total_complex_samples": self.total_complex_samples,
            "iq_format": CAPTURE_IQ_FORMAT,
            "uint8_center": DEFAULT_UINT8_CENTER,
            "uint8_scale": DEFAULT_UINT8_SCALE,
            "uint8_scale_source": "src/io/iq_file_source.py:DEFAULT_UINT8_SCALE (imported)",
            "sample_rate_in_hz": self.fs_in,
            "capture_center_hz": self.fc_hz,
            "sample_rate_out_hz": self.fs_out,
            "resample_method": "scipy.signal.resample_poly (polyphase FIR)",
            "resample_up": self.up,
            "resample_down": self.down,
            "channel_filter": "scipy.signal.firwin, Hamming window, linear phase",
            "fir_numtaps": self.numtaps,
            "passband_hz": self.passband_hz,
            "fir_cutoff_hz": self.cutoff_hz,
            "fir_transition_width_hz_approx": self.transition_hz,
            "guard_samples_in": GUARD_SAMPLES_IN,
            "guard_samples_out": self.guard_out,
            "edge_handling": (
                "per-chunk guard band read on both sides, mode='valid' convolution, "
                "resample, then trim guard_out samples each side -> only fully-settled "
                "filter output is emitted"
            ),
        }

    def chunk(self, t_start: float, candidate_hz: float) -> Tuple[np.ndarray, dict]:
        """Returns (z: complex64[fs_out] at AWN_SAMPLE_RATE, meta)."""
        s0 = int(round(t_start * self.fs_in))
        s1 = s0 + int(round(self.fs_in))
        pad = GUARD_SAMPLES_IN + self.numtaps // 2
        a, b = s0 - pad, s1 + pad
        if a < 0 or b > self.total_complex_samples:
            raise ValueError(
                f"chunk at t={t_start}s needs absolute samples [{a}:{b}] which falls outside "
                f"the capture's [0:{self.total_complex_samples}] (guard band does not fit)"
            )

        # --- memmap slice: only this chunk's bytes are touched -------------
        byte_block = np.asarray(self.raw[2 * a : 2 * b], dtype=np.float32)

        # --- unsigned uint8 -> complex64, iq_file_source convention --------
        i_vals = (byte_block[0::2] - DEFAULT_UINT8_CENTER) * DEFAULT_UINT8_SCALE
        q_vals = (byte_block[1::2] - DEFAULT_UINT8_CENTER) * DEFAULT_UINT8_SCALE
        x = (i_vals + 1j * q_vals).astype(np.complex64)
        if not np.isfinite(x).all():
            raise ValueError(f"chunk at t={t_start}s decoded to non-finite IQ values")

        # --- digital downconversion (absolute-index LO phase) --------------
        ddc_offset_hz = float(candidate_hz - self.fc_hz)
        n_abs = np.arange(a, b, dtype=np.float64)
        lo = np.exp(-2j * np.pi * ddc_offset_hz * n_abs / self.fs_in).astype(np.complex64)
        x = x * lo

        # --- channel select, 'valid' so no zero-padded taps leak in --------
        y = fftconvolve(x, self.taps, mode="valid")
        expected_valid = (b - a) - self.numtaps + 1
        if y.size != expected_valid:
            raise AssertionError(f"valid-convolution length {y.size} != expected {expected_valid}")

        # --- 1.024 MS/s -> 1.000 MS/s polyphase resampling -----------------
        z = resample_poly(y, self.up, self.down).astype(np.complex64)
        z = z[self.guard_out : self.guard_out + self.fs_out]
        if z.size != self.fs_out:
            raise AssertionError(
                f"trimmed chunk length {z.size} != fs_out {self.fs_out} at t={t_start}s"
            )
        if not np.isfinite(z).all():
            raise ValueError(f"chunk at t={t_start}s produced non-finite samples after DSP")

        return z, {
            "ddc_offset_hz": ddc_offset_hz,
            "abs_sample_start_in": s0,
            "abs_sample_end_in": s1,
        }


def windowed_power_median(z: np.ndarray, window: int) -> float:
    """Median windowed power of `z`, computed with the SAME kernel
    energy_detect() smooths with (uniform length-`window` moving average of
    |x|^2), by FFT convolution for speed. Used only to CALIBRATE the external
    noise floor that is then handed to the real energy_detect(); it is not a
    substitute for the detector itself. Edge samples (first/last `window`),
    where the moving average is incomplete, are excluded."""
    power = np.abs(z) ** 2
    smoothed = fftconvolve(power, np.ones(window) / window, mode="same")
    interior = smoothed[window:-window]
    if interior.size == 0:
        raise ValueError(f"chunk of {z.size} samples too short for calibration window {window}")
    return float(np.median(interior))


# ---------------------------------------------------------------------------
# real-AWN verification
# ---------------------------------------------------------------------------
def verify_real_awn(adapter: AWNModelAdapter, checkpoint: Path) -> dict:
    """Hard gate: abort the run unless the REAL AWN backend is loaded and a
    probe inference returns the contracted shapes. Never degrades to
    dummy_awn_inference."""
    if _real_AWN_cls is None:
        raise RuntimeError(
            "Real AWN model class could not be imported from "
            f"{_REAL_MODEL_SOURCE} ({type(_awn_import_error).__name__}: {_awn_import_error}). "
            "This run requires the real backend -- refusing to fall back to "
            "dummy_awn_inference. Use an interpreter with torch installed."
        )
    if adapter.model is None or adapter.status != "ok":
        raise RuntimeError(
            f"AWNModelAdapter did not load the real checkpoint '{checkpoint}': "
            f"status={adapter.status!r} backend={adapter.backend_name!r} notes={adapter.notes!r}. "
            "Refusing to fall back to dummy_awn_inference."
        )
    if adapter.backend_name != _REAL_MODEL_SOURCE:
        raise RuntimeError(
            f"AWN backend is {adapter.backend_name!r}, expected {_REAL_MODEL_SOURCE!r}."
        )

    probe = np.zeros((2, 2, AWN_SEG_LEN), dtype=np.float32)
    probe[:, 0, :] = 1e-3
    logits, meta = adapter.infer(probe)
    if meta.get("awn_status") != "ok" or meta.get("awn_backend") != _REAL_MODEL_SOURCE:
        raise RuntimeError(f"probe inference did not use the real backend: {meta}")
    if tuple(probe.shape) != (2, 2, AWN_SEG_LEN):
        raise AssertionError(f"probe input shape {probe.shape} != [N, 2, {AWN_SEG_LEN}]")
    if tuple(logits.shape) != (2, AWN_N_CLASSES):
        raise RuntimeError(
            f"real AWN returned logits of shape {logits.shape}, expected [N, {AWN_N_CLASSES}]"
        )

    info = {
        "awn_backend": adapter.backend_name,
        "awn_status": adapter.status,
        "awn_notes": adapter.notes,
        "real_model_source": _REAL_MODEL_SOURCE,
        "probe_input_shape": list(probe.shape),
        "probe_logits_shape": list(logits.shape),
        "n_classes": AWN_N_CLASSES,
        "class_names_by_index": CLASS_NAMES,
        "fallback_allowed": False,
    }
    print(
        f"[awn-verify] OK backend={adapter.backend_name} status={adapter.status} "
        f"probe_input={tuple(probe.shape)} probe_logits={tuple(logits.shape)}"
    )
    return info


def secondary_preprocess(primary: str) -> str:
    """The AWN-input amplitude policy NOT chosen as primary. Both are run for
    every segment so the report never has to assert that the primary choice
    was the harmless one -- the other policy's prediction is right there in
    the same row."""
    return "legacy-unit-power" if primary == "radioml-native" else "radioml-native"


def build_awn_input(seg_1d: np.ndarray, policy: str) -> np.ndarray:
    segs = seg_1d[np.newaxis, :].astype(np.complex64)
    segs = apply_awn_preprocess(segs, policy=policy)
    return to_awn_input(segs, seg_len=AWN_SEG_LEN)


def infer_one(adapter: AWNModelAdapter, x: np.ndarray) -> Tuple[int, float, np.ndarray, dict, float]:
    t0 = time.perf_counter()
    logits, meta = adapter.infer(x)
    ms = (time.perf_counter() - t0) * 1000.0
    if meta.get("awn_status") != "ok" or meta.get("awn_backend") != _REAL_MODEL_SOURCE:
        raise RuntimeError(
            f"AWN inference fell back to a non-real backend mid-run: {meta}. Aborting rather "
            "than recording placeholder logits."
        )
    if tuple(logits.shape) != (1, AWN_N_CLASSES):
        raise RuntimeError(f"logits shape {logits.shape} != (1, {AWN_N_CLASSES})")
    probs = softmax_np(logits[0])
    pred = int(np.argmax(logits[0]))
    return pred, float(probs[pred]), probs, meta, ms


# ---------------------------------------------------------------------------
# per-chunk processing
# ---------------------------------------------------------------------------
def process_chunk(
    z: np.ndarray,
    scenario: Scenario,
    elapsed_sec: float,
    chunk_meta: dict,
    frontend: ChannelFrontEnd,
    adapter: AWNModelAdapter,
    args: argparse.Namespace,
    seg_counter: List[int],
) -> Tuple[List[dict], dict]:
    """Returns (prediction rows, chunk-level sensing record)."""
    noise_floor = scenario.noise_floor
    assert noise_floor is not None

    t0 = time.perf_counter()
    mask = energy_detect(
        z,
        window=args.sensing_window,
        threshold_factor=args.threshold_factor,
        noise_floor=noise_floor,
    )
    sensing_ms = (time.perf_counter() - t0) * 1000.0
    occupied = int(mask.sum())

    regions_raw = merge_close_regions(mask_to_regions(mask), args.merge_gap)
    kept: List[Tuple[int, int]] = []
    detection_status = "ok"
    detection_note = ""
    try:
        kept = filter_by_min_length(regions_raw, args.min_region_len)
    except RuntimeError as exc:
        detection_status = "no_occupied_region"
        detection_note = str(exc).split(".")[0]

    segments: np.ndarray = np.empty((0, AWN_SEG_LEN), dtype=np.complex64)
    sel_meta: List[dict] = []
    align_ms = 0.0
    if kept:
        t0 = time.perf_counter()
        segments, sel_meta = select_aligned_segments(
            z, kept, AWN_SEG_LEN, policy=args.alignment_policy, hop=args.segment_hop
        )
        align_ms = (time.perf_counter() - t0) * 1000.0

    chunk_record = {
        "scenario": scenario.name,
        "elapsed_sec": elapsed_sec,
        "candidate_center_frequency_hz": scenario.candidate_hz,
        "occupied_samples": occupied,
        "region_count_raw": len(regions_raw),
        "region_count_kept": len(kept),
        "segment_count_detected": int(segments.shape[0]),
        "detection_status": detection_status,
        "detection_note": detection_note,
        "chunk_mean_power": float(np.mean(np.abs(z) ** 2)),
        "chunk_power_rel_noise_floor_db": float(
            10.0 * math.log10(max(float(np.mean(np.abs(z) ** 2)), 1e-30) / noise_floor)
        ),
        "external_noise_floor": noise_floor,
        "sensing_ms": sensing_ms,
        "alignment_ms": align_ms,
    }

    def _row(
        seg: np.ndarray,
        selection_mode: str,
        seg_start: int,
        seg_end: int,
        m: Optional[dict],
    ) -> dict:
        seg_id = seg_counter[0]
        seg_counter[0] += 1

        x_primary = build_awn_input(seg, args.awn_preprocess)
        pred, conf, probs, meta, ms = infer_one(adapter, x_primary)
        order = np.argsort(probs)[::-1]

        secondary_policy = secondary_preprocess(args.awn_preprocess)
        x_secondary = build_awn_input(seg, secondary_policy)
        pred_s, conf_s, _probs_s, _meta_s, ms_s = infer_one(adapter, x_secondary)

        seg_power = float(np.mean(np.abs(seg) ** 2))
        row = {
            "scenario": scenario.name,
            "elapsed_sec": elapsed_sec,
            "candidate_center_frequency_hz": scenario.candidate_hz,
            "segment_start": int(seg_start),
            "segment_end": int(seg_end),
            "input_power": seg_power,
            "predicted_modulation": CLASS_NAMES[pred],
            "confidence": conf,
            "inference_latency_ms": ms,
            "awn_backend": meta["awn_backend"],
            "status": meta["awn_status"],
            "segment_id": seg_id,
            "scenario_role": scenario.role,
            "selection_mode": selection_mode,
            "candidate_label": scenario.candidate_label,
            "segment_start_elapsed_sec": elapsed_sec + seg_start / float(frontend.fs_out),
            "segment_end_elapsed_sec": elapsed_sec + seg_end / float(frontend.fs_out),
            "segment_start_abs_sample_in": int(
                chunk_meta["abs_sample_start_in"]
                + round(seg_start * frontend.fs_in / frontend.fs_out)
            ),
            "input_sha256": sha256_array(x_primary),
            "capture_center_hz": frontend.fc_hz,
            "ddc_offset_hz": chunk_meta["ddc_offset_hz"],
            "passband_hz": frontend.passband_hz,
            "fir_numtaps": frontend.numtaps,
            "sample_rate_in": frontend.fs_in,
            "sample_rate_out": frontend.fs_out,
            "resample_up": frontend.up,
            "resample_down": frontend.down,
            "sensing_window": args.sensing_window,
            "threshold_factor": args.threshold_factor,
            "noise_floor_mode": "external-background-calibrated",
            "external_noise_floor": noise_floor,
            "chunk_occupied_samples": occupied,
            "chunk_region_count_raw": len(regions_raw),
            "chunk_region_count_kept": len(kept),
            "region_idx": None if m is None else m["region_idx"],
            "detected_region_start": None if m is None else m["detected_region_start"],
            "detected_region_end": None if m is None else m["detected_region_end"],
            "detected_region_len": (
                None if m is None else m["detected_region_end"] - m["detected_region_start"]
            ),
            "alignment_policy": None if m is None else m["alignment_policy"],
            "segment_hop": None if m is None else m["segment_hop"],
            "candidate_count": None if m is None else m["candidate_count"],
            "selected_window_power": None if m is None else m["selected_window_power"],
            "segment_power_rel_noise_floor_db": float(
                10.0 * math.log10(max(seg_power, 1e-30) / noise_floor)
            ),
            "awn_preprocess": args.awn_preprocess,
            "awn_input_shape": str(list(x_primary.shape)),
            "awn_logits_shape": str([1, AWN_N_CLASSES]),
            "awn_status": meta["awn_status"],
            "top2_modulation": CLASS_NAMES[int(order[1])],
            "top2_confidence": float(probs[order[1]]),
            "confidence_margin": float(probs[order[0]] - probs[order[1]]),
            "awn_preprocess_secondary": secondary_policy,
            "predicted_modulation_secondary": CLASS_NAMES[pred_s],
            "confidence_secondary": conf_s,
            "inference_latency_ms_secondary": ms_s,
        }
        for ci, cname in enumerate(CLASS_NAMES):
            row[f"prob_{cname}"] = float(probs[ci])
        return row

    rows: List[dict] = []

    # (a) fixed-position reference sample -- taken at the SAME deterministic
    #     offset in every chunk regardless of detection, and labelled
    #     separately from energy-detected segments.
    if args.fixed_reference_segments > 0:
        n_fixed = args.fixed_reference_segments
        usable = frontend.fs_out - AWN_SEG_LEN
        for k in range(n_fixed):
            start = int(round((k + 0.5) * usable / n_fixed))
            rows.append(_row(z[start : start + AWN_SEG_LEN], "fixed_reference", start, start + AWN_SEG_LEN, None))

    # (b) energy-detected, max-energy-aligned segments
    for si in range(int(segments.shape[0])):
        m = sel_meta[si]
        rows.append(
            _row(
                segments[si],
                "energy_detected",
                m["selected_segment_start"],
                m["selected_segment_end"],
                m,
            )
        )

    return rows, chunk_record


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------
def _stats(vals: List[float]) -> dict:
    if not vals:
        return {"n": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None, "mean": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": float(a.min()),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "p75": float(np.percentile(a, 75)),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }


def build_scenario_summary(
    scenarios: List[Scenario],
    pred_rows: List[dict],
    chunk_records: List[dict],
) -> List[dict]:
    out: List[dict] = []
    for sc in scenarios:
        crs = [c for c in chunk_records if c["scenario"] == sc.name]
        prs = [r for r in pred_rows if r["scenario"] == sc.name]
        det = [r for r in prs if r["selection_mode"] == "energy_detected"]
        fix = [r for r in prs if r["selection_mode"] == "fixed_reference"]

        # Every (scenario, selection_mode) pair gets a row even when empty, so
        # "this scenario produced no energy-detected segment" is explicit in the
        # CSV rather than an absent row a reader has to notice.
        for label, subset in (("all", prs), ("energy_detected", det), ("fixed_reference", fix)):
            dist: Dict[str, int] = {}
            for r in subset:
                dist[r["predicted_modulation"]] = dist.get(r["predicted_modulation"], 0) + 1
            confs = [r["confidence"] for r in subset]
            lats = [r["inference_latency_ms"] for r in subset]
            pw = [r["segment_power_rel_noise_floor_db"] for r in subset]
            cs = _stats(confs)
            ls = _stats(lats)
            ps = _stats(pw)
            out.append(
                {
                    "scenario": sc.name,
                    "scenario_role": sc.role,
                    "selection_mode": label,
                    "candidate_label": sc.candidate_label,
                    "candidate_center_frequency_hz": sc.candidate_hz,
                    "t_start_sec": sc.t_start,
                    "t_end_sec": sc.t_end,
                    "chunks_processed": len(crs),
                    "chunks_with_detection": sum(1 for c in crs if c["region_count_kept"] > 0),
                    "chunks_without_detection": sum(1 for c in crs if c["region_count_kept"] == 0),
                    "regions_kept_total": sum(c["region_count_kept"] for c in crs),
                    "external_noise_floor": sc.noise_floor,
                    "awn_inference_count": len(subset),
                    "predicted_class_distribution": json.dumps(
                        dict(sorted(dist.items(), key=lambda kv: (-kv[1], kv[0])))
                    ),
                    "distinct_predicted_classes": len(dist),
                    "top_predicted_modulation": (
                        max(dist.items(), key=lambda kv: (kv[1], kv[0]))[0] if dist else None
                    ),
                    "top_predicted_share": (
                        max(dist.values()) / len(subset) if subset else None
                    ),
                    "confidence_min": cs["min"],
                    "confidence_p25": cs["p25"],
                    "confidence_median": cs["median"],
                    "confidence_p75": cs["p75"],
                    "confidence_max": cs["max"],
                    "confidence_mean": cs["mean"],
                    "latency_ms_median": ls["median"],
                    "latency_ms_mean": ls["mean"],
                    "latency_ms_max": ls["max"],
                    "segment_power_rel_floor_db_median": ps["median"],
                    "segment_power_rel_floor_db_max": ps["max"],
                    "awn_backend": (subset[0]["awn_backend"] if subset else None),
                    "status_values": json.dumps(sorted({r["status"] for r in subset})),
                    "true_label_mod": "unavailable (real capture, no ground truth)",
                    "accuracy": "not computed (no ground truth)",
                }
            )
    return out


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iq-path", default=DEFAULT_IQ_PATH)
    ap.add_argument("--capture-center-hz", type=float, default=CAPTURE_CENTER_HZ)
    ap.add_argument("--sample-rate-in", type=float, default=CAPTURE_SAMPLE_RATE)
    ap.add_argument("--sample-rate-out", type=int, default=AWN_SAMPLE_RATE)
    ap.add_argument("--passband-hz", type=float, default=DEFAULT_PASSBAND_HZ)
    ap.add_argument("--fir-numtaps", type=int, default=DEFAULT_FIR_NUMTAPS)

    ap.add_argument("--sensing-window", type=int, default=8192,
                    help="energy_detect smoothing window, in output samples. Decoupled from the "
                         "128-sample AWN segment length (src/utils/config.py:resolve_sensing_window_size).")
    ap.add_argument("--threshold-factor", type=float, default=1.5)
    ap.add_argument("--min-region-len", type=int, default=AWN_SEG_LEN)
    ap.add_argument("--merge-gap", type=int, default=0)
    ap.add_argument("--alignment-policy", choices=["naive", "max-energy", "center"], default="max-energy")
    ap.add_argument("--segment-hop", type=int, default=1)
    ap.add_argument("--awn-preprocess", choices=["legacy-unit-power", "radioml-native"],
                    default="radioml-native",
                    help="Primary AWN-input amplitude policy. Defaults to radioml-native, the "
                         "same default experiments/run_cfile_pipeline.py uses for real IQ files "
                         "(docs/parameter_validation.md section 19.1: external/adversarial-rf "
                         "applies no normalization between its loader and AWN.forward()). The "
                         "OTHER policy is additionally run for every segment and recorded in the "
                         "*_secondary columns, so neither choice hides the other's result.")
    ap.add_argument("--fixed-reference-segments", type=int, default=1,
                    help="Deterministic, detection-independent 128-sample reference segments per "
                         "1-second chunk, labelled selection_mode=fixed_reference.")

    ap.add_argument("--checkpoint", default="external/adversarial-rf/2016.10a_AWN.pkl")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-file-hash", action="store_true",
                    help="Skip the streamed SHA256 of the 2.9 GB capture (recorded as null).")
    ap.add_argument("--limit-chunks-per-scenario", type=int, default=None,
                    help="Smoke-test aid: process only the first N chunks of each scenario.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    out_dir = Path(args.output_dir)
    pred_csv = out_dir / "awn_predictions.csv"
    if pred_csv.exists() and not args.overwrite:
        raise FileExistsError(f"{pred_csv} already exists -- refusing to overwrite without --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)

    iq_path = Path(args.iq_path)
    if not iq_path.is_absolute():
        iq_path = REPO_ROOT / iq_path
    if not iq_path.exists():
        raise FileNotFoundError(f"IQ capture not found: {iq_path}")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = REPO_ROOT / checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(f"AWN checkpoint not found: {checkpoint}")

    t_run_start = time.perf_counter()

    frontend = ChannelFrontEnd(
        iq_path=iq_path,
        fs_in=args.sample_rate_in,
        fc_hz=args.capture_center_hz,
        fs_out=args.sample_rate_out,
        passband_hz=args.passband_hz,
        numtaps=args.fir_numtaps,
    )
    capture_shape_matches = {
        "expected_complex_samples": EXPECTED_COMPLEX_SAMPLES,
        "actual_complex_samples": frontend.total_complex_samples,
        "complex_samples_match": frontend.total_complex_samples == EXPECTED_COMPLEX_SAMPLES,
        "expected_file_bytes": EXPECTED_FILE_BYTES,
        "actual_file_bytes": frontend.file_bytes,
        "file_bytes_match": frontend.file_bytes == EXPECTED_FILE_BYTES,
        "duration_sec_from_file": frontend.total_complex_samples / frontend.fs_in,
    }
    print(f"[capture-check] {json.dumps(capture_shape_matches)}")

    print(f"[awn] loading real checkpoint {checkpoint} ...", flush=True)
    adapter = AWNModelAdapter(str(checkpoint), device=args.device)
    awn_info = verify_real_awn(adapter, checkpoint)

    scenarios = default_scenarios()
    by_name = {s.name: s for s in scenarios}

    # ---------------- stage 1: background noise-floor calibration ----------
    calib: Dict[str, dict] = {}
    for sc in scenarios:
        if sc.role != "background":
            continue
        print(f"\n[calibrate] {sc.name}: {sc.t_start}-{sc.t_end}s @ {sc.candidate_hz/1e6:.6f} MHz", flush=True)
        floors: List[float] = []
        n_chunks = int(round(sc.t_end - sc.t_start))
        if args.limit_chunks_per_scenario is not None:
            n_chunks = min(n_chunks, args.limit_chunks_per_scenario)
        for k in range(n_chunks):
            t = sc.t_start + k
            z, _m = frontend.chunk(t, sc.candidate_hz)
            floors.append(windowed_power_median(z, args.sensing_window))
        floor = float(np.median(floors))
        sc.floor_per_chunk = floors
        calib[sc.name] = {
            "scenario": sc.name,
            "candidate_center_frequency_hz": sc.candidate_hz,
            "window_sec": [sc.t_start, sc.t_end],
            "chunks_used": len(floors),
            "statistic": (
                "median over 1-second chunks of the per-chunk median windowed power "
                "(uniform moving average of |x|^2, length --sensing-window), interior samples only"
            ),
            "noise_floor_linear_power": floor,
            "per_chunk_min": float(np.min(floors)),
            "per_chunk_max": float(np.max(floors)),
            "per_chunk_median": float(np.median(floors)),
        }
        print(
            f"[calibrate] {sc.name}: noise_floor={floor:.6e} "
            f"(min={np.min(floors):.3e} max={np.max(floors):.3e}, n={len(floors)})",
            flush=True,
        )

    for sc in scenarios:
        src = by_name[sc.noise_floor_from]
        if src.name not in calib:
            raise RuntimeError(f"scenario {sc.name} needs calibration from {src.name}, which was not run")
        sc.noise_floor = calib[src.name]["noise_floor_linear_power"]

    # ---------------- stage 2: detection + real AWN inference --------------
    pred_rows: List[dict] = []
    chunk_records: List[dict] = []
    failures: List[dict] = []
    seg_counter = [0]

    with open(pred_csv, "w", newline="") as pf:
        writer = csv.DictWriter(pf, fieldnames=PRED_FIELDS)
        writer.writeheader()

        for sc in scenarios:
            n_chunks = int(round(sc.t_end - sc.t_start))
            if args.limit_chunks_per_scenario is not None:
                n_chunks = min(n_chunks, args.limit_chunks_per_scenario)
            print(
                f"\n=== scenario {sc.name} ({sc.role}) {sc.t_start}-{sc.t_end}s "
                f"@ {sc.candidate_hz/1e6:.6f} MHz, {n_chunks} chunk(s), "
                f"noise_floor={sc.noise_floor:.6e} ===",
                flush=True,
            )
            for k in range(n_chunks):
                t = sc.t_start + k
                try:
                    z, cmeta = frontend.chunk(t, sc.candidate_hz)
                    rows, crec = process_chunk(
                        z, sc, float(t), cmeta, frontend, adapter, args, seg_counter
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        {
                            "scenario": sc.name,
                            "elapsed_sec": float(t),
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:500],
                        }
                    )
                    print(f"[FAIL] {sc.name} t={t}s: {type(exc).__name__}: {exc}", flush=True)
                    continue

                for r in rows:
                    writer.writerow(r)
                pf.flush()
                pred_rows.extend(rows)
                chunk_records.append(crec)
                print(
                    f"[chunk] {sc.name} t={t:.0f}s occ={crec['occupied_samples']:7d} "
                    f"regions={crec['region_count_kept']:4d} segs={crec['segment_count_detected']:4d} "
                    f"rows={len(rows):4d} rel_floor={crec['chunk_power_rel_noise_floor_db']:+.2f}dB "
                    f"status={crec['detection_status']}",
                    flush=True,
                )

    # ---------------- stage 3: summaries + manifest ------------------------
    sensing_csv = out_dir / "chunk_sensing_timeline.csv"
    with open(sensing_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chunk_records[0].keys()) if chunk_records else ["scenario"])
        w.writeheader()
        w.writerows(chunk_records)
    print(f"[csv] wrote {len(chunk_records)} row(s) to {sensing_csv}")

    summary_rows = build_scenario_summary(scenarios, pred_rows, chunk_records)
    summary_csv = out_dir / "scenario_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[csv] wrote {len(summary_rows)} row(s) to {summary_csv}")

    if failures:
        fail_csv = out_dir / "failures.csv"
        with open(fail_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(failures[0].keys()))
            w.writeheader()
            w.writerows(failures)
        print(f"[csv] wrote {len(failures)} failure row(s) to {fail_csv}")

    file_sha = None
    if not args.skip_file_hash:
        print("[provenance] streaming SHA256 of the capture ...", flush=True)
        t0 = time.perf_counter()
        file_sha = sha256_file_streamed(iq_path)
        print(f"[provenance] sha256={file_sha} ({time.perf_counter()-t0:.1f}s)")

    overall_dist: Dict[str, int] = {}
    for r in pred_rows:
        overall_dist[r["predicted_modulation"]] = overall_dist.get(r["predicted_modulation"], 0) + 1

    manifest = {
        "experiment": "iss_real_rf_awn",
        "script": "experiments/run_iss_real_rf_awn.py",
        "generated_at_unix": time.time(),
        "wall_clock_sec": time.perf_counter() - t_run_start,
        "cli_args": vars(args),
        "capture": {
            "path": str(iq_path.relative_to(REPO_ROOT)) if iq_path.is_relative_to(REPO_ROOT) else str(iq_path),
            "receiver": CAPTURE_RECEIVER,
            "center_frequency_hz": frontend.fc_hz,
            "sample_rate_hz": frontend.fs_in,
            "gain_db": CAPTURE_GAIN_DB,
            "format": CAPTURE_IQ_FORMAT,
            "file_sha256_streamed": file_sha,
            "access_mode": "np.memmap(mode='r') + per-chunk byte-range slice (file never fully loaded)",
            **capture_shape_matches,
        },
        "signal_chain": frontend.describe(),
        "candidate_frequencies": {
            "drift_candidate_hz": DRIFT_CANDIDATE_HZ,
            "burst_candidate_hz": BURST_CANDIDATE_HZ,
            "naming_note": (
                "CANDIDATE centre frequencies only. No satellite, transmitter or protocol "
                "identity is claimed or confirmed anywhere in this round's outputs."
            ),
        },
        "sensing": {
            "detector": "src/sensing/energy_detection.py:energy_detect (real, unmodified)",
            "noise_floor_mode": "external (background-calibrated per candidate channel)",
            "sensing_window": args.sensing_window,
            "threshold_factor": args.threshold_factor,
            "min_region_len": args.min_region_len,
            "merge_gap": args.merge_gap,
            "alignment": "src/sensing/segmentation.py:select_aligned_segments",
            "alignment_policy": args.alignment_policy,
            "segment_hop": args.segment_hop,
            "seg_len": AWN_SEG_LEN,
            "preprocess": "src/sensing/normalize.py:apply_awn_preprocess",
            "awn_preprocess_primary": args.awn_preprocess,
            "awn_preprocess_secondary": secondary_preprocess(args.awn_preprocess),
            "awn_preprocess_note": (
                "Both policies are run for EVERY segment. The primary drives "
                "predicted_modulation/confidence/prob_*; the secondary is recorded in the "
                "*_secondary columns."
            ),
            "calibration": calib,
        },
        "awn": awn_info,
        "scenarios": [
            {
                "name": s.name,
                "role": s.role,
                "t_start_sec": s.t_start,
                "t_end_sec": s.t_end,
                "candidate_center_frequency_hz": s.candidate_hz,
                "candidate_label": s.candidate_label,
                "noise_floor_from": s.noise_floor_from,
                "noise_floor_linear_power": s.noise_floor,
                "description": s.description,
            }
            for s in scenarios
        ],
        "counts": {
            "chunks_processed": len(chunk_records),
            "chunks_with_detection": sum(1 for c in chunk_records if c["region_count_kept"] > 0),
            "chunks_without_detection": sum(1 for c in chunk_records if c["region_count_kept"] == 0),
            "regions_kept_total": sum(c["region_count_kept"] for c in chunk_records),
            "awn_inference_records": len(pred_rows),
            "awn_forward_calls": 2 * len(pred_rows) + 1,
            "energy_detected_records": sum(1 for r in pred_rows if r["selection_mode"] == "energy_detected"),
            "fixed_reference_records": sum(1 for r in pred_rows if r["selection_mode"] == "fixed_reference"),
            "failures": len(failures),
            "fallback_records": sum(1 for r in pred_rows if r["status"] != "ok"),
            "overall_predicted_class_distribution": dict(
                sorted(overall_dist.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
        },
        "ground_truth": {
            "true_label_mod": None,
            "accuracy_computed": False,
            "note": (
                "A real over-the-air capture carries no modulation label. No accuracy, "
                "correctness or attack-success metric is computed or claimed."
            ),
        },
        "out_of_scope_this_round": [
            "adversarial attack", "Top-K defense", "AWN retraining", "model-architecture change",
        ],
        "outputs": {
            "awn_predictions_csv": str(pred_csv),
            "scenario_summary_csv": str(summary_csv),
            "chunk_sensing_timeline_csv": str(sensing_csv),
            "failures_csv": str(out_dir / "failures.csv") if failures else None,
        },
        "reused_prior_analysis_not_recomputed": [
            "results/iss_20261108_initial/iss_spectrum_timeline.csv",
            "results/iss_20261108_initial/iss_high_resolution_events.csv",
            "results/iss_20261108_initial/waterfall/",
        ],
        "git": git_state(),
        "env": env_state(checkpoint),
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[manifest] wrote {manifest_path}")

    print("\n================ RUN SUMMARY ================")
    print(f"real AWN backend : {awn_info['awn_backend']} (status={awn_info['awn_status']})")
    print(f"chunks processed : {manifest['counts']['chunks_processed']}")
    print(f"AWN records      : {manifest['counts']['awn_inference_records']}")
    print(f"  energy_detected: {manifest['counts']['energy_detected_records']}")
    print(f"  fixed_reference: {manifest['counts']['fixed_reference_records']}")
    print(f"fallback records : {manifest['counts']['fallback_records']}")
    print(f"failures         : {manifest['counts']['failures']}")
    print(f"class distribution: {manifest['counts']['overall_predicted_class_distribution']}")
    print(f"peak RSS (MB)    : {manifest['peak_rss_mb']:.1f}")
    print(f"wall clock (s)   : {manifest['wall_clock_sec']:.1f}")
    print("=============================================")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
