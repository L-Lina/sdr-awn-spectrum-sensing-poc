"""
M2 -- signal_projection: communication-structure subspace projection operator Pi_M2.

WHAT THIS IS
------------
Three projections that constrain a perturbation `delta` to look like something a
radio could actually emit, instead of arbitrary per-sample noise:

  1. band_limit()                  -- spectral band-limiting (keep the dominant
                                      FFT bins, zero the rest).             O(T log T)
  2. symbol_align()                -- symbol-block alignment (piecewise-constant
                                      over non-overlapping symbol blocks).  O(T)
  3. constant_modulus_tangential() -- remove the radial component of `delta`
                                      relative to `x`, keeping only the
                                      tangential (phase-like) displacement. O(T)

`project()` applies any combination (each independently switchable), and
`SignalProjection` bundles a configuration into a callable operator that can be
passed straight to a search loop as a per-step projection hook.

All three are ORTHOGONAL projections onto a linear subspace, so each one on its
own is idempotent (`Pi(Pi(d)) == Pi(d)`): bit-exactly for `symbol_align`, and
to one rounding step of the output dtype for the other two, which is the best
any floating-point projector can do (the stored output is the ROUNDED
projection, so it no longer lies exactly in the subspace). Each operator's
docstring gives its measured figure. Their COMPOSITION is a different matter --
see "COMPOSITION" below, it matters.

INTERFACE (read from the sibling PoC repo, not assumed)
-------------------------------------------------------
  * `delta`, `x`: `[N, 2, T]` float32, ch0 = I, ch1 = Q, T = 128
    (`src/sensing/normalize.to_awn_input`, and the `x.ndim != 3 or
    x.shape[1] != 2` guards in `src/adapters/awn_adapter.py` /
    `attack_adapter.py`). Output keeps the input's shape and dtype.
  * FFT convention, for comparability with the repo's existing Top-K FFT
    defense (`src/adapters/defense_adapter.dummy_topk_defense`, which wraps
    `external/adversarial-rf/util/defense.py:fft_topk_denoise`): that defense
    does `np.fft.fft(x, axis=2)` on the REAL `[N, 2, T]` array, i.e. it treats
    the I and Q channels as two independent real signals, keeps the top-k
    magnitude bins per channel, and takes `.real` after the inverse FFT.
    `band_limit(channel_mode="real")` reproduces that convention.
    `channel_mode="complex"` (the DEFAULT here) instead treats the pair as one
    complex baseband signal `I + jQ` and masks bins of its complex spectrum.
    That is the physically meaningful one for IQ -- a complex baseband spectrum
    is NOT conjugate-symmetric, so an emitter occupying only the upper half of
    the band is representable in "complex" mode and is not in "real" mode.
    Both are exact orthogonal projections; they are different subspaces.
  * Symbol length: the repo's own transmit/receive structure is 8 samples per
    symbol -- `src/adapters/synth_txrx_adapter.py`,
    `LEGACY_CRC_PIPELINE_BURST = {"n_symbols": 16, ..., "sps": 8, ...}` and
    `DEMOD_SPS = 8`, documented there as "16 symbols x 8 sps = 128 samples".
    `DEFAULT_SYMBOL_LENGTH = 8` below comes from exactly that, and 16 blocks x
    8 samples tiles T = 128 with no remainder.
  * Modulation names are RadioML 2016.10a's eleven
    (`src/utils/config.RML2016_10A_MODULATIONS`,
    `configs/hailo_full_matrix.json:modulations`).

    CAVEAT, please confirm before quoting any per-modulation result: the repo
    pins sps = 8 only for its SYNTHETIC burst path (synth_txrx). The RadioML
    AMC path (`src/utils/pipeline.py`, `src/sensing/radioml_source.py`) carries
    no samples-per-symbol metadata at all -- there is no per-modulation symbol
    length anywhere in the repo to read. `SYMBOL_LENGTH_BY_MODULATION` and
    `CONSTANT_MODULUS_MODULATIONS` below are therefore derived from the
    modulation families themselves (and RadioML 2016.10a's generator, which
    used 8 samples/symbol for its digital modulations), NOT from repo data.
    Pass `symbol_length=` explicitly if your dataset says otherwise.

COMPOSITION
-----------
Composing orthogonal projections onto DIFFERENT subspaces does not give a
projection: `Pi_A Pi_B` is idempotent only if the two commute, and these do
not. Block-averaging a band-limited signal re-broadens its spectrum; the
tangential projection is a time-varying multiplication, which never commutes
with a frequency-domain mask. So `project(..., n_cycles=1)` -- one pass through
the enabled operators, the default -- returns a `delta` that lies in the
subspace of whichever operator ran LAST, and re-applying it changes the result.

`n_cycles > 1` runs the cycle repeatedly (POCS / von Neumann alternating
projections). All three sets here are linear subspaces, so the cyclic iteration
converges to the orthogonal projection onto their INTERSECTION, and the result
is then a genuine idempotent projection.

MEASURED on unit-average-power RadioML-scale IQ (N=6, T=128, band k=16,
symbol L=8, cm against a random x), POCS run to `tol=1e-12`:

    combination          cycles to converge   energy_retained
    band + symbol              ~3800              4.1e-03
    band + cm                  ~190              1.8e-28   (annihilated)
    symbol + cm                ~210              1.8e-49   (annihilated)
    band + symbol + cm          ~50              3.1e-15   (annihilated)

So: every combination that includes the constant-modulus projection has an
essentially TRIVIAL intersection, and POCS on it does not shape the
perturbation, it destroys it. That is not a bug in the iteration -- the
tangential constraint is a separate 1-D constraint at each of the 128 time
indices, and it has almost nothing in common with a 16-bin band limit or a
16-block constant structure. band + symbol is the only pair with a real
intersection (0.4% of the energy survives), and it needs thousands of cycles
because the angle between those two subspaces is small.

Practical consequence: use `n_cycles=1` and treat Pi_M2 as "shape the
perturbation, last operator wins" (accepting that it is then not idempotent),
or enable ONE projection at a time if you need a true projection. Reading a
POCS composite as "a structured perturbation" without checking
`info["energy_retained"]` would be a serious error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

__all__ = [
    "BAND_CHANNEL_MODES",
    "PROJECTION_NAMES",
    "DEFAULT_SYMBOL_LENGTH",
    "SYMBOL_LENGTH_BY_MODULATION",
    "CONSTANT_MODULUS_MODULATIONS",
    "ANALOG_MODULATIONS",
    "is_constant_modulus",
    "symbol_length_for",
    "resolve_band_k",
    "band_limit",
    "symbol_align",
    "constant_modulus_tangential",
    "project",
    "SignalProjection",
]

BAND_CHANNEL_MODES = ("complex", "real")
PROJECTION_NAMES = ("band", "symbol", "cm")

# src/adapters/synth_txrx_adapter.py: LEGACY_CRC_PIPELINE_BURST["sps"] == 8,
# DEMOD_SPS == 8, "16 symbols x 8 sps = 128 samples".
DEFAULT_SYMBOL_LENGTH = 8

# RadioML 2016.10a's three analog modulations -- a "symbol block" has no meaning
# for them, and they are not constant-modulus.
ANALOG_MODULATIONS = frozenset({"AM-DSB", "AM-SSB", "WBFM"})

# Constant-modulus families: every PSK (the constellation lies on a circle) and
# the frequency-shift family (constant envelope by construction). PAM4/QAM16/
# QAM64 carry information in the amplitude, so a tangential-only perturbation
# would be the wrong constraint for them. Derived from the modulation families,
# NOT from repo data -- see the module docstring's CAVEAT.
CONSTANT_MODULUS_MODULATIONS = frozenset({"BPSK", "QPSK", "8PSK", "CPFSK", "GFSK"})

# None == "no symbol structure" (the analog modulations); `symbol_length_for`
# raises rather than guessing for those.
SYMBOL_LENGTH_BY_MODULATION: Dict[str, Optional[int]] = {
    "8PSK": DEFAULT_SYMBOL_LENGTH,
    "BPSK": DEFAULT_SYMBOL_LENGTH,
    "QPSK": DEFAULT_SYMBOL_LENGTH,
    "CPFSK": DEFAULT_SYMBOL_LENGTH,
    "GFSK": DEFAULT_SYMBOL_LENGTH,
    "PAM4": DEFAULT_SYMBOL_LENGTH,
    "QAM16": DEFAULT_SYMBOL_LENGTH,
    "QAM64": DEFAULT_SYMBOL_LENGTH,
    "AM-DSB": None,
    "AM-SSB": None,
    "WBFM": None,
}

_TINY = 1e-12


# --------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------- #
def _check_iq(name: str, t: Tensor) -> Tensor:
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.ndim != 3 or t.shape[1] != 2:
        raise ValueError(f"{name} must be [N, 2, T] (I/Q channels), got {tuple(t.shape)}")
    if not t.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor, got {t.dtype}")
    return t


def _check_unit_interval(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or not (0.0 < v <= 1.0):
        raise ValueError(f"{name} must lie in (0, 1], got {value!r}")
    return v


def is_constant_modulus(modulation: str) -> bool:
    """True for the PSK / FSK (constant-envelope) families. See the CAVEAT."""
    return str(modulation) in CONSTANT_MODULUS_MODULATIONS


def symbol_length_for(modulation: str) -> int:
    """
    Samples per symbol for a RadioML 2016.10a modulation name.

    Raises for the analog modulations (no symbol structure) and for unknown
    names -- deliberately, so a typo cannot silently become a default of 8.
    """
    key = str(modulation)
    if key not in SYMBOL_LENGTH_BY_MODULATION:
        raise KeyError(
            f"unknown modulation {modulation!r}; known: {sorted(SYMBOL_LENGTH_BY_MODULATION)}"
        )
    length = SYMBOL_LENGTH_BY_MODULATION[key]
    if length is None:
        raise ValueError(
            f"{key} is an analog modulation ({sorted(ANALOG_MODULATIONS)}) with no symbol "
            "structure; pass symbol_length= explicitly or leave symbol alignment off"
        )
    return int(length)


# --------------------------------------------------------------------------- #
# 1. spectral band-limiting
# --------------------------------------------------------------------------- #
def _band_spectrum(delta: Tensor, channel_mode: str) -> Tuple[Tensor, int]:
    """Spectrum of `delta` plus its bin count, per `channel_mode`."""
    if channel_mode == "complex":
        d = torch.complex(delta[:, 0].double(), delta[:, 1].double())  # [N, T]
        spec = torch.fft.fft(d, dim=-1)                                # [N, T]
    else:  # "real": the repo's dummy_topk_defense convention, per channel
        spec = torch.fft.rfft(delta.double(), dim=-1)                  # [N, 2, T//2+1]
    return spec, int(spec.shape[-1])


def resolve_band_k(
    delta: Tensor,
    beta: float,
    *,
    channel_mode: str = "complex",
) -> Tensor:
    """
    Smallest per-sample bin count whose cumulative energy reaches `beta` of the
    total: `k = min{ k : sum of the k largest bin energies >= beta * total }`.

    Returns `[N]` int64 for `channel_mode="complex"`, `[N, 2]` for `"real"`
    (that mode selects per channel, as the repo's Top-K defense does).

    `beta >= 1.0` short-circuits to "every bin", so it is an exact identity
    rather than an FFT round-trip. All-zero input gives k = 1 and no NaN (the
    total is never used as a divisor).

    NOTE on idempotency: this rule is relative to the CURRENT input's total
    energy, and a projected signal has less total energy, so re-resolving beta
    on `band_limit(d, beta=b)` can select a strictly smaller k -- i.e. the
    beta FORM of the operator is not idempotent, even though the operator it
    resolves to (top-k) exactly is. Resolve k once and reuse it (that is what
    `project(..., return_info=True)["band_k"]` is for) whenever a search loop
    must apply the same subspace at every step.
    """
    _check_iq("delta", delta)
    if channel_mode not in BAND_CHANNEL_MODES:
        raise ValueError(f"channel_mode must be one of {BAND_CHANNEL_MODES}, got {channel_mode!r}")
    beta = _check_unit_interval("beta", beta)
    spec, n_bins = _band_spectrum(delta, channel_mode)
    lead = spec.shape[:-1]
    if beta >= 1.0:
        return torch.full(lead, n_bins, dtype=torch.int64, device=delta.device)
    # float64 so that two close bins cannot be reordered by rounding
    energy = (spec.real.double() ** 2 + spec.imag.double() ** 2)
    order = torch.argsort(energy, dim=-1, descending=True, stable=True)
    cum = energy.gather(-1, order).cumsum(dim=-1)
    # the total must be the LAST cumsum element, not an independent .sum():
    # identical summation order makes `cum[..., -1] >= beta * total` exact
    total = cum[..., -1:].clone()
    k = (cum < beta * total).sum(dim=-1) + 1
    return k.clamp_(min=1, max=n_bins).to(torch.int64)


def band_limit(
    delta: Tensor,
    *,
    k: Optional[Union[int, Tensor]] = None,
    beta: Optional[float] = None,
    channel_mode: str = "complex",
    return_k: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """
    Keep the `k` highest-energy FFT bins of `delta` along the time axis and zero
    the rest, then transform back to real I/Q. O(T log T) per sample.

    Exactly one of `k` / `beta`:
      k     int, or a per-sample tensor (`[N]` for "complex", `[N]`/`[N, 2]`
            for "real"); clamped to the available bin count.
      beta  cumulative energy fraction in (0, 1]; resolved by `resolve_band_k`.

    Rows that end up retaining EVERY bin are passed through byte-identically
    (no FFT round-trip), so `beta=1.0` / `k >= n_bins` is an exact identity
    rather than identity-to-1e-7.

    The FFT, the bin energies and the inverse FFT all run in float64 and the
    result is rounded to the input dtype exactly once (a float32 FFT round trip
    alone costs ~1e-7 relative, enough to leak energy back into the bins this
    operator just zeroed).

    An orthogonal projection onto the span of the retained bins, hence
    idempotent for a FIXED k -- but note the floating-point limit: the stored
    output is the ROUNDED projection, which no longer lies exactly in the
    subspace, so re-projecting it moves it by up to one rounding step. Measured
    for float32 in/out: `max|Pi(Pi(d)) - Pi(d)|` ~2e-7 of the peak amplitude
    (an FFT mixes every sample, so the error is peak-relative, not
    element-relative); for float64 in/out, ~2e-16 relative. Compare with that
    tolerance, not with exact equality. (The bin SELECTION depends on the input -- for a
    fixed k the selection is stable under re-application, because the retained
    bins keep their energy and the discarded ones are now zero. For `beta` see
    `resolve_band_k`'s note.)
    """
    _check_iq("delta", delta)
    if channel_mode not in BAND_CHANNEL_MODES:
        raise ValueError(f"channel_mode must be one of {BAND_CHANNEL_MODES}, got {channel_mode!r}")
    if (k is None) == (beta is None):
        raise ValueError("pass exactly one of k= or beta=")

    n, _, t = delta.shape
    spec, n_bins = _band_spectrum(delta, channel_mode)
    lead = spec.shape[:-1]  # (N,) for complex, (N, 2) for real

    if beta is not None:
        k_t = resolve_band_k(delta, beta, channel_mode=channel_mode)
    elif isinstance(k, Tensor):
        k_t = k.to(device=delta.device, dtype=torch.int64)
        if k_t.ndim == 1 and len(lead) == 2:          # [N] broadcast over channels
            k_t = k_t.view(-1, 1).expand(lead).contiguous()
        if tuple(k_t.shape) != tuple(lead):
            raise ValueError(f"k tensor must be {tuple(lead)} (or [N]), got {tuple(k_t.shape)}")
        k_t = k_t.clamp(min=1, max=n_bins)
    else:
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"k must be an int or a Tensor, got {type(k).__name__}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        k_t = torch.full(lead, min(int(k), n_bins), dtype=torch.int64, device=delta.device)

    # rank each bin by descending energy, keep ranks < k
    energy = (spec.real.double() ** 2 + spec.imag.double() ** 2)
    order = torch.argsort(energy, dim=-1, descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(-1, order, torch.arange(n_bins, device=delta.device).expand_as(order))
    mask = ranks < k_t.unsqueeze(-1)

    spec = spec * mask
    if channel_mode == "complex":
        back = torch.fft.ifft(spec, dim=-1)
        out = torch.stack([back.real, back.imag], dim=1)
    else:
        out = torch.fft.irfft(spec, n=t, dim=-1)
    out = out.to(delta.dtype)

    # exact pass-through for rows that kept everything
    full = mask.all(dim=-1)                       # (N,) or (N, 2)
    if bool(full.any()):
        if full.ndim == 1:
            out = torch.where(full.view(-1, 1, 1), delta, out)
        else:
            out = torch.where(full.unsqueeze(-1), delta, out)

    return (out, k_t) if return_k else out


# --------------------------------------------------------------------------- #
# 2. symbol-block alignment
# --------------------------------------------------------------------------- #
def symbol_align(
    delta: Tensor,
    *,
    symbol_length: Optional[int] = None,
    modulation: Optional[str] = None,
) -> Tensor:
    """
    Split T into non-overlapping blocks of `symbol_length` and replace each
    block by its own mean (block-constant expansion). O(T) per sample.

    Exactly one of `symbol_length` / `modulation` (the latter resolved through
    `symbol_length_for`, which raises for analog modulations rather than
    guessing). T must be divisible by the block length -- a trailing partial
    symbol is rejected, not silently averaged into a shorter block, since that
    would make the operator inconsistent across samples.

    An orthogonal projection onto the block-constant subspace, and the only one
    of the three that is idempotent BIT-EXACTLY in float32 (a block-constant
    signal survives rounding exactly, so re-averaging returns the same value).
    The block mean is taken in float64 and rounded to the input dtype once:
    float32 reduction over the last axis is not exact even when every element
    of a block is already identical (measured: a 9.3e-10 drift on a 2e-2
    perturbation, i.e. the operator was idempotent only to float32 epsilon),
    and in float64 it is exact.
    """
    _check_iq("delta", delta)
    if (symbol_length is None) == (modulation is None):
        raise ValueError("pass exactly one of symbol_length= or modulation=")
    if modulation is not None:
        symbol_length = symbol_length_for(modulation)
    if isinstance(symbol_length, bool) or not isinstance(symbol_length, int):
        raise TypeError(f"symbol_length must be an int, got {type(symbol_length).__name__}")
    if symbol_length < 1:
        raise ValueError(f"symbol_length must be >= 1, got {symbol_length}")

    n, c, t = delta.shape
    if symbol_length > t:
        raise ValueError(f"symbol_length ({symbol_length}) must not exceed T ({t})")
    if t % symbol_length:
        raise ValueError(
            f"T ({t}) must be divisible by symbol_length ({symbol_length}); "
            f"T=128 divides evenly by 1, 2, 4, 8, 16, 32, 64, 128"
        )
    if symbol_length == 1:
        return delta.clone()

    blocks = delta.double().reshape(n, c, t // symbol_length, symbol_length)
    means = blocks.mean(dim=-1, keepdim=True)
    return means.expand_as(blocks).reshape(n, c, t).to(delta.dtype).contiguous()


# --------------------------------------------------------------------------- #
# 3. constant-modulus tangential projection
# --------------------------------------------------------------------------- #
def constant_modulus_tangential(
    delta: Tensor,
    x: Tensor,
    *,
    eps: float = _TINY,
    min_mag_ratio: float = 1e-6,
    return_active: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """
    Remove the component of `delta` along the radial direction of `x`, keeping
    only the tangential part. O(T) per sample.

    Per time index, with u = x_t / ||x_t||:  d_t <- d_t - (d_t . u) u, computed
    as `d - ((d.x)/||x||^2) x` so no square root is needed. To first order this
    perturbs the phase of x and not its envelope, which is the right constraint
    for a constant-envelope emitter (PSK / GFSK / CPFSK).

    NUMERICAL STABILITY at ||x_t|| ~ 0: a near-zero sample has no phase
    reference, so the radial direction is undefined and this returns `delta`
    UNCHANGED there rather than dividing by ~0. Zeroing it instead would delete
    perturbation energy exactly at the zero crossings, which is both arbitrary
    and the opposite of conservative. The guard is
    `||x_t||^2 <= max(eps, (min_mag_ratio * rms(||x||))^2)` -- an absolute floor
    plus a per-sample relative one, so it behaves the same whether the batch is
    unit-average-power normalized (`normalize.normalize_segments`) or left at
    RadioML's native ~1e-2 amplitude ("radioml-native" preprocess policy).

    A fixed orthogonal projector per time index (it depends on `x`, which does
    not change), hence idempotent -- to one unit in the last place of the
    output dtype (measured: exactly 1 ULP on ~7% of elements for float32 in/out,
    ~1.6e-16 relative for float64; re-projecting a rounded projection cannot do
    better). Computed in float64 and rounded to the input dtype once, so the
    residual radial component sits at float32 rounding (~1e-7 relative to
    ||delta||*||x||) instead of the ~3e-5 a float32 projector leaves behind. With
    `return_active=True` also returns the bool `[N, T]` mask of time indices
    where the projection was actually applied.
    """
    _check_iq("delta", delta)
    _check_iq("x", x)
    if delta.shape != x.shape:
        raise ValueError(f"delta {tuple(delta.shape)} and x {tuple(x.shape)} must have the same shape")
    if not math.isfinite(float(eps)) or float(eps) <= 0:
        raise ValueError(f"eps must be a positive finite number, got {eps!r}")
    if not math.isfinite(float(min_mag_ratio)) or float(min_mag_ratio) < 0:
        raise ValueError(f"min_mag_ratio must be a finite non-negative number, got {min_mag_ratio!r}")

    xi, xq = x[:, 0].double(), x[:, 1].double()
    di, dq = delta[:, 0].double(), delta[:, 1].double()
    mag2 = xi * xi + xq * xq                                   # [N, T]

    # per-sample relative floor, referenced to the sample's mean square magnitude
    ref = mag2.mean(dim=-1, keepdim=True)                      # [N, 1]
    floor = torch.clamp(ref * (float(min_mag_ratio) ** 2), min=float(eps))
    active = mag2 > floor                                      # [N, T]

    coeff = (di * xi + dq * xq) / mag2.clamp_min(float(eps))    # (d.x)/||x||^2
    coeff = torch.where(active, coeff, torch.zeros_like(coeff))  # identity where inactive
    out = torch.stack([di - coeff * xi, dq - coeff * xq], dim=1).to(delta.dtype)
    return (out, active) if return_active else out


# --------------------------------------------------------------------------- #
# the combined operator
# --------------------------------------------------------------------------- #
def project(
    delta: Tensor,
    x: Optional[Tensor] = None,
    *,
    band: bool = False,
    band_k: Optional[Union[int, Tensor]] = None,
    band_beta: Optional[float] = None,
    band_channel_mode: str = "complex",
    symbol: bool = False,
    symbol_length: Optional[int] = None,
    constant_modulus: Union[bool, str] = False,
    cm_eps: float = _TINY,
    cm_min_mag_ratio: float = 1e-6,
    modulation: Optional[str] = None,
    order: Sequence[str] = PROJECTION_NAMES,
    n_cycles: int = 1,
    tol: Optional[float] = None,
    return_info: bool = False,
) -> Union[Tensor, Tuple[Tensor, Dict[str, object]]]:
    """
    Pi_M2: apply any combination of the three projections, in `order`.

    Switches
      band / symbol / constant_modulus
            enable each projection independently. `constant_modulus="auto"`
            turns it on iff `modulation` is in `CONSTANT_MODULUS_MODULATIONS`.
            With nothing enabled this is the identity (a clone).
      modulation
            supplies defaults: `symbol_length` when `symbol` is on and no
            explicit length was given, and the "auto" constant-modulus
            decision. An explicit `symbol_length` always wins.
      band_k / band_beta
            exactly one when `band` is on.
      x     required when the constant-modulus projection is on (it needs the
            carrier's radial direction); ignored otherwise.
      order any permutation/subset of ("band", "symbol", "cm"). Composition
            does NOT commute, so this changes the result; the last operator in
            the order is the subspace the output actually lies in.
      n_cycles / tol
            repeat the whole cycle up to `n_cycles` times (POCS), stopping
            early once the max absolute change over a full cycle is <= `tol`.
            `n_cycles=1` (default) is one pass and is NOT an idempotent
            operator when more than one projection is enabled -- read the
            module docstring's COMPOSITION section before using it for a
            minimum-EVM study.

    Returns `delta_projected`, or `(delta_projected, info)` with
    `return_info=True`. `info` carries the resolved `band_k` (reuse it to keep
    the subspace fixed across a search loop), `symbol_length`, the fraction of
    time indices where the tangential projection was active, the cycles
    actually run, the last cycle's max change, and `energy_retained`
    (`||Pi(d)||^2 / ||d||^2` per sample) -- watch that one: a composite that
    converges toward a trivial intersection shows up here as energy_retained
    falling toward 0.
    """
    _check_iq("delta", delta)
    for name, flag in (("band", band), ("symbol", symbol)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a bool, got {type(flag).__name__}")
    if isinstance(constant_modulus, str):
        if constant_modulus != "auto":
            raise ValueError(f"constant_modulus must be a bool or 'auto', got {constant_modulus!r}")
        if modulation is None:
            raise ValueError("constant_modulus='auto' needs modulation=")
        cm_on = is_constant_modulus(modulation)
    elif isinstance(constant_modulus, bool):
        cm_on = constant_modulus
    else:
        raise TypeError(f"constant_modulus must be a bool or 'auto', got {type(constant_modulus).__name__}")

    order = tuple(order)
    unknown = [o for o in order if o not in PROJECTION_NAMES]
    if unknown:
        raise ValueError(f"order may only contain {PROJECTION_NAMES}, got unknown {unknown}")
    if len(set(order)) != len(order):
        raise ValueError(f"order must not repeat an entry, got {order}")
    if isinstance(n_cycles, bool) or not isinstance(n_cycles, int) or n_cycles < 1:
        raise ValueError(f"n_cycles must be a positive integer, got {n_cycles!r}")
    if tol is not None and (not math.isfinite(float(tol)) or float(tol) < 0):
        raise ValueError(f"tol must be a finite non-negative number, got {tol!r}")
    if cm_on:
        if x is None:
            raise ValueError("the constant-modulus projection needs x= (the clean signal)")
        _check_iq("x", x)
        if x.shape != delta.shape:
            raise ValueError(f"x {tuple(x.shape)} must match delta {tuple(delta.shape)}")
    if band and (band_k is None) == (band_beta is None):
        raise ValueError("with band=True pass exactly one of band_k= or band_beta=")
    if symbol and symbol_length is None and modulation is None:
        raise ValueError("with symbol=True pass symbol_length= or modulation=")

    enabled = {"band": band, "symbol": symbol, "cm": cm_on}
    active_order = [o for o in order if enabled[o]]

    dims = (1, 2)
    energy_in = delta.detach().double().pow(2).sum(dim=dims)
    resolved_k: Optional[Tensor] = None
    resolved_symbol_length: Optional[int] = None
    cm_active_fraction: Optional[float] = None

    out = delta.clone()
    cycles_run = 0
    last_change = float("nan")
    for _ in range(n_cycles):
        prev = out
        for name in active_order:
            if name == "band":
                if resolved_k is None:
                    out, resolved_k = band_limit(
                        out, k=band_k, beta=band_beta,
                        channel_mode=band_channel_mode, return_k=True,
                    )
                else:
                    # reuse the first cycle's k so every cycle projects onto the
                    # SAME subspace -- re-resolving beta each cycle would move
                    # the target set and POCS would not converge to anything
                    out = band_limit(out, k=resolved_k, channel_mode=band_channel_mode)
            elif name == "symbol":
                if resolved_symbol_length is None:
                    resolved_symbol_length = (
                        int(symbol_length) if symbol_length is not None else symbol_length_for(modulation)
                    )
                out = symbol_align(out, symbol_length=resolved_symbol_length)
            else:  # "cm"
                out, active = constant_modulus_tangential(
                    out, x, eps=cm_eps, min_mag_ratio=cm_min_mag_ratio, return_active=True,
                )
                if cm_active_fraction is None:
                    cm_active_fraction = float(active.double().mean().item())
        cycles_run += 1
        last_change = float((out - prev).abs().max().item()) if active_order else 0.0
        if tol is not None and last_change <= float(tol):
            break

    if not return_info:
        return out

    energy_out = out.detach().double().pow(2).sum(dim=dims)
    info: Dict[str, object] = {
        "module": "signal_projection.project",
        "version": "M2/iq_stress_v2",
        "enabled": dict(enabled),
        "applied_order": list(active_order),
        "band_k": resolved_k,
        "band_channel_mode": band_channel_mode if band else None,
        "symbol_length": resolved_symbol_length,
        "cm_active_fraction": cm_active_fraction,
        "cycles_run": cycles_run,
        "cycles_requested": int(n_cycles),
        "last_cycle_max_change": last_change,
        "energy_retained": (energy_out / energy_in.clamp_min(_TINY)),
        "is_single_subspace": len(active_order) <= 1,
        "shape": tuple(int(s) for s in delta.shape),
        "dtype": str(delta.dtype),
    }
    return out, info


@dataclass
class SignalProjection:
    """
    A configured Pi_M2, callable as `op(delta, x)` -- convenient as a per-step
    projection hook in a search loop, where the configuration is fixed and only
    the tensors change.

    `pin_band_k=True` (the default) resolves `band_beta` to a per-sample k on
    the FIRST call and reuses it for every later call, so the operator keeps
    projecting onto the same subspace instead of drifting as the perturbation's
    spectrum changes. Call `reset()` to resolve again on the next call.

    The pin is keyed by ROW INDEX, not by position: `__call__(delta, x, idx)`
    takes the rows' indices in the original batch, so an optimizer that shrinks
    its batch as samples finish (anytime_search's `active_mask`) keeps each
    sample's own k. Rows seen for the first time are resolved then and there,
    and the pin buffer grows as needed. Without `idx` the rows are taken
    positionally, which is correct only for a batch of fixed composition.
    `band_k` holds the pin buffer (-1 marks a row that has not been resolved
    yet), which is why it must not be set together with `band_beta`.
    """

    def __post_init__(self) -> None:
        if self.band and self.band_k is not None and self.band_beta is not None:
            raise ValueError("set exactly one of band_k= or band_beta= (band_k also holds the pin buffer)")

    band: bool = False
    band_k: Optional[Union[int, Tensor]] = None
    band_beta: Optional[float] = None
    band_channel_mode: str = "complex"
    symbol: bool = False
    symbol_length: Optional[int] = None
    constant_modulus: Union[bool, str] = False
    cm_eps: float = _TINY
    cm_min_mag_ratio: float = 1e-6
    modulation: Optional[str] = None
    order: Sequence[str] = PROJECTION_NAMES
    n_cycles: int = 1
    tol: Optional[float] = None
    pin_band_k: bool = True
    last_info: Optional[Dict[str, object]] = field(default=None, repr=False)

    def reset(self) -> None:
        """Forget a pinned band_k (and the last info)."""
        if self.pin_band_k and self.band_beta is not None:
            self.band_k = None
        self.last_info = None

    def _pinned_k(self, delta: Tensor, idx: Optional[Tensor]) -> Tensor:
        """Per-row pinned k, resolving (and remembering) rows not seen before."""
        n = int(delta.shape[0])
        device = delta.device
        rows = (torch.arange(n, device=device) if idx is None
                else idx.to(device=device, dtype=torch.int64))
        if rows.ndim != 1 or int(rows.shape[0]) != n:
            raise ValueError(f"idx must be a 1-D index of length {n}, got {tuple(rows.shape)}")
        tail = () if self.band_channel_mode == "complex" else (2,)
        need = int(rows.max().item()) + 1

        buf = self.band_k if isinstance(self.band_k, Tensor) else None
        if buf is None or int(buf.shape[0]) < need:
            grown = torch.full((need, *tail), -1, dtype=torch.int64, device=device)
            if buf is not None:
                grown[: int(buf.shape[0])] = buf.to(device=device, dtype=torch.int64)
            buf = grown

        cur = buf.index_select(0, rows)
        unknown = cur < 0
        if unknown.ndim > 1:
            unknown = unknown.any(dim=tuple(range(1, unknown.ndim)))
        if bool(unknown.any()):
            fresh = resolve_band_k(delta, float(self.band_beta), channel_mode=self.band_channel_mode)
            sel = unknown.nonzero(as_tuple=False).flatten()
            buf[rows.index_select(0, sel)] = fresh.index_select(0, sel)
            cur = buf.index_select(0, rows)
        self.band_k = buf
        return cur

    def __call__(self, delta: Tensor, x: Optional[Tensor] = None,
                 idx: Optional[Tensor] = None) -> Tensor:
        idx_t = None if idx is None else torch.as_tensor(idx, dtype=torch.int64, device=delta.device)
        use_k: Optional[Union[int, Tensor]] = None
        use_beta: Optional[float] = None
        if self.band:
            if self.band_beta is not None and self.pin_band_k:
                use_k = self._pinned_k(delta, idx_t)
            elif self.band_beta is not None:
                use_beta = self.band_beta  # re-resolved on every call: see resolve_band_k's note
            elif isinstance(self.band_k, Tensor):
                use_k = (self.band_k if idx_t is None or int(self.band_k.shape[0]) == int(delta.shape[0])
                         else self.band_k.index_select(0, idx_t))
            else:
                use_k = self.band_k
        out, info = project(
            delta, x,
            band=self.band, band_k=use_k, band_beta=use_beta,
            band_channel_mode=self.band_channel_mode,
            symbol=self.symbol, symbol_length=self.symbol_length,
            constant_modulus=self.constant_modulus,
            cm_eps=self.cm_eps, cm_min_mag_ratio=self.cm_min_mag_ratio,
            modulation=self.modulation, order=self.order,
            n_cycles=self.n_cycles, tol=self.tol, return_info=True,
        )
        self.last_info = info
        return out
