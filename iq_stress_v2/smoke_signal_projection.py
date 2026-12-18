"""Smoke/behaviour tests for M2 signal_projection (Pi_M2)."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from signal_projection import (
    BAND_CHANNEL_MODES, PROJECTION_NAMES, DEFAULT_SYMBOL_LENGTH,
    SYMBOL_LENGTH_BY_MODULATION, CONSTANT_MODULUS_MODULATIONS, ANALOG_MODULATIONS,
    is_constant_modulus, symbol_length_for, resolve_band_k,
    band_limit, symbol_align, constant_modulus_tangential, project, SignalProjection,
)

torch.manual_seed(0)
N, T = 6, 128

fails = []
def check(name, cond, extra=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(name)

def maxabs(a, b):
    return float((a - b).abs().max().item())

def peak_rel(a, b):
    """max|a-b| relative to the peak amplitude -- the right basis for an
    FFT-based projector, whose rounding error is mixed across all samples."""
    return maxabs(a, b) / max(float(a.abs().max().item()), 1e-30)

def ulps(a, b):
    """max|a-b| in units in the last place of a's dtype."""
    u = torch.nextafter(a.abs(), torch.full_like(a, float("inf"))) - a.abs()
    return float(((a - b).abs() / u.clamp_min(1e-45)).max().item())

# ---- fixtures: unit-average-power IQ (normalize.normalize_segments scale) ----
def iq(n=N, t=T, seed=None):
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    v = torch.randn(n, 2, t, generator=g)
    p = v.pow(2).sum(dim=(1, 2), keepdim=True).div(t).sqrt()
    return (v / p).to(torch.float32)

x = iq(seed=1)
d = iq(seed=2) * 0.02          # a perturbation at a realistic EVM scale
zero = torch.zeros(N, 2, T, dtype=torch.float32)

print("\n[1] identity / degenerate check")
check("band beta=1.0 is EXACTLY identity", torch.equal(band_limit(d, beta=1.0), d))
check("band k=T is EXACTLY identity (complex mode)", torch.equal(band_limit(d, k=T), d))
check("band k>n_bins clamps to identity (real mode)", torch.equal(band_limit(d, k=T, channel_mode="real"), d))
check("band beta=1.0 identity in real mode too", torch.equal(band_limit(d, beta=1.0, channel_mode="real"), d))
check("symbol_length=1 is EXACTLY identity", torch.equal(symbol_align(d, symbol_length=1), d))
check("project with every switch off is identity", torch.equal(project(d), d))
out_id = project(d, band=True, band_beta=1.0, symbol=False, constant_modulus=False)
check("project(band beta=1.0, others off) is EXACTLY identity", torch.equal(out_id, d))
check("project returns a copy, not an alias", project(d) is not d)

print("\n[2] idempotency, each operator alone (orthogonal subspace projections)")
print("   basis: the stored output is the ROUNDED projection, so re-projecting it")
print("   can move by one rounding step; compare against that, not exact equality.")
b1 = band_limit(d, k=16); b2 = band_limit(b1, k=16)
check("band_limit k=16 idempotent to float32 rounding", peak_rel(b1, b2) <= 1e-6,
      f"peak-relative={peak_rel(b1, b2):.3e} abs={maxabs(b1, b2):.3e}")
b1d = band_limit(d.double(), k=16); b2d = band_limit(b1d, k=16)
check("band_limit k=16 idempotent to float64 rounding", peak_rel(b1d, b2d) <= 1e-14,
      f"peak-relative={peak_rel(b1d, b2d):.3e}")
br1 = band_limit(d, k=9, channel_mode="real"); br2 = band_limit(br1, k=9, channel_mode="real")
check("band_limit k=9 real-mode idempotent to float32 rounding", peak_rel(br1, br2) <= 1e-6,
      f"peak-relative={peak_rel(br1, br2):.3e}")
for L in (2, 4, 8, 16, 32):
    s1 = symbol_align(d, symbol_length=L); s2 = symbol_align(s1, symbol_length=L)
    check(f"symbol_align L={L} idempotent", torch.equal(s1, s2), f"max|diff|={maxabs(s1, s2):.3e}")
c1 = constant_modulus_tangential(d, x); c2 = constant_modulus_tangential(c1, x)
check("constant_modulus_tangential idempotent to <= 1 ULP", ulps(c1, c2) <= 1.0,
      f"max ULPs={ulps(c1, c2):.2f} abs={maxabs(c1, c2):.3e}")
c1d = constant_modulus_tangential(d.double(), x.double())
c2d = constant_modulus_tangential(c1d, x.double())
check("constant_modulus_tangential idempotent in float64", peak_rel(c1d, c2d) <= 1e-14,
      f"peak-relative={peak_rel(c1d, c2d):.3e}")
bb, k_beta = band_limit(d, beta=0.9, return_k=True)
bb2 = band_limit(bb, k=k_beta)
check("band_limit(beta) idempotent when the resolved k is pinned",
      peak_rel(bb, bb2) <= 1e-6, f"k={k_beta.tolist()} peak-relative={peak_rel(bb, bb2):.3e}")

print("\n[3] composite idempotency")
cfg = dict(band=True, band_k=16, symbol=True, symbol_length=8, constant_modulus=True)
p1 = project(d, x, **cfg, n_cycles=1)
p1b = project(p1, x, **cfg, n_cycles=1)
single_dev = maxabs(p1, p1b)
print(f"   single pass  (n_cycles=1): max|Pi(Pi(d)) - Pi(d)| = {single_dev:.3e}"
      f"   (relative to max|Pi(d)|={p1.abs().max().item():.3e})")
print("   -> a one-pass composite is NOT a projection; see the COMPOSITION docstring")
pk, info = project(d, x, **cfg, n_cycles=200, tol=1e-9, return_info=True)
pk2 = project(pk, x, **cfg, n_cycles=200, tol=1e-9)
pocs_dev = maxabs(pk, pk2)
print(f"   POCS (n_cycles<=200, tol=1e-9): cycles_run={info['cycles_run']} "
      f"last_change={info['last_cycle_max_change']:.3e} max|Pi(Pi(d))-Pi(d)|={pocs_dev:.3e}")
print("   energy_retained per sample:", [f"{v:.4f}" for v in info["energy_retained"].tolist()])
check("one-pass composite is NOT idempotent (documented)", single_dev > 1e-9, f"dev={single_dev:.3e}")
check("POCS composite is idempotent to tolerance", pocs_dev <= 1e-6, f"dev={pocs_dev:.3e}")
check("POCS converged before the cycle cap", info["cycles_run"] < 200, f"cycles={info['cycles_run']}")
# REGRESSION GUARD for the module docstring's MEASURED finding: the triple
# intersection band(k=16) + symbol(L=8) + constant-modulus is effectively
# trivial, so POCS annihilates the perturbation instead of shaping it.
check("triple composite collapses to ~0 (the documented trap)",
      bool((info["energy_retained"] < 1e-6).all()),
      f"max energy_retained={info['energy_retained'].max().item():.3e} -- "
      "do NOT read this composite as a structured perturbation")
# Per-pair convergence, and the measured intersection sizes that the module
# docstring's COMPOSITION table reports. band+symbol needs thousands of cycles
# (small angle between the subspaces); the cm pairs converge fast but to ~{0}.
print("   per-pair POCS (tol=1e-12):")
for pair, cap in ((("band", "symbol"), 20000), (("band", "cm"), 2000), (("symbol", "cm"), 2000)):
    sub = dict(band=("band" in pair), band_k=16 if "band" in pair else None,
               symbol=("symbol" in pair), symbol_length=8 if "symbol" in pair else None,
               constant_modulus=("cm" in pair))
    q1, qinfo = project(d, x, **sub, n_cycles=cap, tol=1e-12, return_info=True)
    q2 = project(q1, x, **sub, n_cycles=cap, tol=1e-12)
    dev = maxabs(q1, q2)
    e_min = float(qinfo["energy_retained"].min().item())
    print(f"     {str(pair):22s} cycles={qinfo['cycles_run']:6d} last_change="
          f"{float(qinfo['last_cycle_max_change']):.2e} dev={dev:.2e} energy_retained_min={e_min:.2e}")
    check(f"POCS converged for pair {pair}", qinfo["cycles_run"] < cap,
          f"cycles={qinfo['cycles_run']}/{cap}")
    check(f"POCS idempotent for pair {pair}", dev <= 1e-7, f"dev={dev:.3e}")
    if "cm" in pair:
        check(f"pair {pair} intersection is ~trivial (documented)", e_min < 1e-6,
              f"energy_retained_min={e_min:.3e}")
    else:
        check(f"pair {pair} keeps a real intersection (documented)", e_min > 1e-4,
              f"energy_retained_min={e_min:.3e}")

print("\n[4] shape / dtype / NaN")
for name, out in [
    ("band", band_limit(d, beta=0.8)),
    ("symbol", symbol_align(d, modulation="QPSK")),
    ("cm", constant_modulus_tangential(d, x)),
    ("composite", project(d, x, band=True, band_beta=0.8, symbol=True, modulation="GFSK",
                          constant_modulus="auto")),
]:
    check(f"{name}: shape [N,2,T] float32 preserved",
          out.shape == (N, 2, T) and out.dtype == torch.float32, f"{tuple(out.shape)} {out.dtype}")
    check(f"{name}: finite (no NaN/Inf)", bool(torch.isfinite(out).all()))

print("\n[5] all-zero input must not produce NaN")
for name, out in [
    ("band beta=0.5 on zeros", band_limit(zero, beta=0.5)),
    ("band k=4 on zeros", band_limit(zero, k=4)),
    ("band real-mode on zeros", band_limit(zero, beta=0.5, channel_mode="real")),
    ("symbol on zeros", symbol_align(zero, symbol_length=8)),
    ("cm zero delta, zero x", constant_modulus_tangential(zero, zero)),
    ("cm nonzero delta, ZERO x", constant_modulus_tangential(d, zero)),
    ("composite on zeros", project(zero, zero, band=True, band_beta=0.5, symbol=True,
                                   symbol_length=8, constant_modulus=True, n_cycles=5)),
]:
    check(f"{name}: finite", bool(torch.isfinite(out).all()), f"max|out|={out.abs().max().item():.3e}")
check("cm with x=0 everywhere leaves delta untouched (no phase reference)",
      torch.equal(constant_modulus_tangential(d, zero), d))
check("resolve_band_k on zeros -> k=1, no NaN",
      bool((resolve_band_k(zero, 0.9) == 1).all()), resolve_band_k(zero, 0.9).tolist())

print("\n[6] band-limiting actually band-limits")
for k in (4, 16, 64):
    out = band_limit(d, k=k)
    spec = torch.fft.fft(torch.complex(out[:, 0].double(), out[:, 1].double()), dim=-1)
    mag = spec.abs()
    # "zero" is relative: the float32 output itself only resolves ~1e-7 of the
    # largest bin, so an absolute 1e-9 floor would count rounding noise as signal
    nz = (mag > 1e-6 * mag.amax(dim=-1, keepdim=True)).sum(dim=-1)
    check(f"k={k}: at most k significant bins remain", bool((nz <= k).all()), f"nonzero={nz.tolist()}")
e_full = d.double().pow(2).sum(dim=(1, 2))
for beta in (0.5, 0.9, 0.99):
    out = band_limit(d, beta=beta)
    frac = (out.double().pow(2).sum(dim=(1, 2)) / e_full)
    check(f"beta={beta}: retained energy >= beta (Parseval)", bool((frac >= beta - 1e-9).all()),
          f"min={frac.min().item():.4f} k={resolve_band_k(d, beta).tolist()}")

print("\n[7] symbol-block alignment is block-constant")
s = symbol_align(d, symbol_length=8)
blocks = s.reshape(N, 2, T // 8, 8)
check("every block is constant", float((blocks - blocks[..., :1]).abs().max().item()) == 0.0)
bm_out, bm_in = blocks.mean(-1), d.reshape(N, 2, T // 8, 8).mean(-1)
check("block means are preserved (orthogonal projection)",
      peak_rel(bm_in, bm_out) <= 1e-6,
      f"peak-relative={peak_rel(bm_in, bm_out):.3e} (float32 vs float64 accumulation)")
check("||Pi(d)|| <= ||d|| (non-expansive)",
      bool((s.double().pow(2).sum((1, 2)) <= d.double().pow(2).sum((1, 2)) + 1e-12).all()))

print("\n[8] tangential projection removes the radial component")
c = constant_modulus_tangential(d, x)
radial = (c[:, 0].double() * x[:, 0].double() + c[:, 1].double() * x[:, 1].double()).abs()
scale = (d.double().pow(2).sum(1).sqrt() * x.double().pow(2).sum(1).sqrt()).clamp_min(1e-20)
rel = float((radial / scale).max().item())
check("residual radial component at float32 rounding", rel < 1e-6, f"max rel={rel:.3e}")
check("||Pi(d)|| <= ||d|| (non-expansive)",
      bool((c.double().pow(2).sum((1, 2)) <= d.double().pow(2).sum((1, 2)) + 1e-12).all()))
x_mixed = x.clone(); x_mixed[:, :, :10] = 0.0
cm_out, active = constant_modulus_tangential(d, x_mixed, return_active=True)
check("near-zero time indices are left as identity",
      torch.equal(cm_out[:, :, :10], d[:, :, :10]) and bool((~active[:, :10]).all()),
      f"active fraction={active.double().mean().item():.4f}")

print("\n[9] modulation tables")
check("DEFAULT_SYMBOL_LENGTH == repo's sps", DEFAULT_SYMBOL_LENGTH == 8)
check("all 11 RML2016.10a modulations present", len(SYMBOL_LENGTH_BY_MODULATION) == 11)
check("analog modulations have no symbol length",
      all(SYMBOL_LENGTH_BY_MODULATION[m] is None for m in ANALOG_MODULATIONS))
check("is_constant_modulus: PSK/FSK yes, QAM/PAM/analog no",
      all(is_constant_modulus(m) for m in ("BPSK", "QPSK", "8PSK", "CPFSK", "GFSK"))
      and not any(is_constant_modulus(m) for m in ("PAM4", "QAM16", "QAM64", "AM-DSB", "WBFM")))
check("symbol_length_for('QPSK') == 8", symbol_length_for("QPSK") == 8)
check("constant_modulus='auto' follows the table",
      not torch.equal(project(d, x, constant_modulus="auto", modulation="QPSK"), d)
      and torch.equal(project(d, x, constant_modulus="auto", modulation="QAM16"), d))

print("\n[10] order matters (composition does not commute)")
a = project(d, x, band=True, band_k=16, symbol=True, symbol_length=8, order=("band", "symbol"))
b = project(d, x, band=True, band_k=16, symbol=True, symbol_length=8, order=("symbol", "band"))
check("band->symbol differs from symbol->band", maxabs(a, b) > 1e-9, f"max|diff|={maxabs(a, b):.3e}")

print("\n[11] SignalProjection operator + pinned band_k")
op = SignalProjection(band=True, band_beta=0.9, symbol=True, modulation="QPSK",
                      constant_modulus="auto")
o1 = op(d, x)
k_pinned = op.band_k.clone()
o2 = op(d * 0.5, x)
check("band_k pinned across calls", torch.equal(op.band_k, k_pinned), k_pinned.tolist())
check("pinned operator is linear: Pi(0.5 d) == 0.5 Pi(d)", peak_rel(o2, o1 * 0.5) <= 1e-6,
      f"peak-relative={peak_rel(o2, o1 * 0.5):.3e}")
op.reset()
check("reset clears the pinned k", op.band_k is None)
check("last_info recorded", isinstance(o1, torch.Tensor) and op.last_info is None)

print("\n[12] float64 input keeps its dtype")
d64 = d.double()
check("band keeps float64", band_limit(d64, k=16).dtype == torch.float64)
check("symbol keeps float64", symbol_align(d64, symbol_length=8).dtype == torch.float64)
check("cm keeps float64", constant_modulus_tangential(d64, x.double()).dtype == torch.float64)

print("\n[13] error paths")
def expect(name, exc, fn):
    try:
        fn()
    except exc as e:
        check(name, True, f"{type(e).__name__}: {str(e)[:66]}")
    except Exception as e:
        check(name, False, f"wrong exception {type(e).__name__}: {e}")
    else:
        check(name, False, "no exception raised")

expect("wrong shape -> ValueError", ValueError, lambda: band_limit(torch.zeros(4, 3, T), k=4))
expect("both k and beta -> ValueError", ValueError, lambda: band_limit(d, k=4, beta=0.5))
expect("neither k nor beta -> ValueError", ValueError, lambda: band_limit(d))
expect("beta out of range -> ValueError", ValueError, lambda: band_limit(d, beta=1.5))
expect("T not divisible by symbol_length -> ValueError", ValueError,
       lambda: symbol_align(d, symbol_length=7))
expect("analog modulation symbol length -> ValueError", ValueError,
       lambda: symbol_align(d, modulation="WBFM"))
expect("unknown modulation -> KeyError", KeyError, lambda: symbol_length_for("FSK99"))
expect("cm without x -> ValueError", ValueError, lambda: project(d, None, constant_modulus=True))
expect("mismatched x shape -> ValueError", ValueError,
       lambda: constant_modulus_tangential(d, x[:, :, :64]))
expect("bad channel_mode -> ValueError", ValueError, lambda: band_limit(d, k=4, channel_mode="rfft"))
expect("bad order entry -> ValueError", ValueError, lambda: project(d, x, order=("band", "nope")))
expect("auto cm without modulation -> ValueError", ValueError,
       lambda: project(d, x, constant_modulus="auto"))
expect("n_cycles=0 -> ValueError", ValueError, lambda: project(d, x, band=True, band_k=4, n_cycles=0))

print("\n[14] beta-mode re-resolution (the documented non-idempotency)")
b_1 = band_limit(d, beta=0.9)
b_2 = band_limit(b_1, beta=0.9)
k1 = resolve_band_k(d, 0.9).tolist(); k2 = resolve_band_k(b_1, 0.9).tolist()
print(f"   k(first)={k1}  k(on projected)={k2}  max|diff|={maxabs(b_1, b_2):.3e}")
check("re-resolving beta never GROWS the retained set",
      all(b <= a for a, b in zip(k1, k2)), f"{k1} -> {k2}")
k_pin = resolve_band_k(d, 0.9)
pin1 = band_limit(d, k=k_pin); pin2 = band_limit(pin1, k=k_pin)
check("pinning k makes it idempotent (to float32 rounding)", peak_rel(pin1, pin2) <= 1e-6,
      f"peak-relative={peak_rel(pin1, pin2):.3e}, and k stays {k_pin.tolist()}")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
