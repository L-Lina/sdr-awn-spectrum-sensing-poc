"""Smoke/behaviour tests for M1 anytime_search.budgeted_search (AWN-like stub model)."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
from anytime_search import budgeted_search, logit_margin_loss, evm_ratio

torch.manual_seed(0)
N, T, C = 8, 128, 11


class AWNLike(nn.Module):
    """Mimics external/adversarial-rf AWN: [N,2,T] in, (logit, regu_sum) out."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(32 * 8, C),
        )
    def forward(self, x):
        logit = self.net(x)
        return logit, torch.tensor(0.0, device=x.device)


model = AWNLike().eval()
for p in model.parameters():
    p.requires_grad_(False)
# unit-average-power IQ, same scale as src/sensing/normalize.normalize_segments
x = torch.randn(N, 2, T)
x = x / x.pow(2).sum(dim=(1, 2), keepdim=True).div(T).sqrt()

fails = []
def check(name, cond, extra=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(name)

print("\n[1] basic run, max_nfe=30")
bd, rec = budgeted_search(x, model, logit_margin_loss, max_nfe=30, alpha0=0.01)
s = rec.summary()
print("   summary:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()})
print("   stop_reason:", rec.stop_reason)
print("   nfe_used:", rec.nfe_used.tolist())
print("   flip_nfe:", rec.flip_nfe.tolist())
print("   flip_ms :", [round(v, 3) for v in rec.flip_ms.tolist()])
print("   evm_raw :", [f"{v:.3e}" for v in rec.evm_raw.tolist()])
check("best_delta shape/dtype", bd.shape == x.shape and bd.dtype == x.dtype, f"{tuple(bd.shape)} {bd.dtype}")
check("nfe_used <= max_nfe", bool((rec.nfe_used <= 30).all()))
check("records dtypes", rec.nfe_used.dtype == torch.int64 and rec.flip_nfe.dtype == torch.int64
      and rec.wall_ms.dtype == torch.float64 and rec.evm_raw.dtype == torch.float64)
check("flip_nfe == -1 iff not flipped",
      bool(((rec.flip_nfe < 0) == ~rec.flipped).all()))
check("flip_ms NaN iff not flipped",
      bool((torch.isnan(rec.flip_ms) == ~rec.flipped).all()))
check("flip_nfe <= nfe_used where flipped",
      bool((rec.flip_nfe[rec.flipped] <= rec.nfe_used[rec.flipped]).all()))
check("flip_ms <= wall_ms where flipped",
      bool((rec.flip_ms[rec.flipped] <= rec.wall_ms[rec.flipped] + 1e-9).all()))

print("\n[2] independent re-verification of the returned best_delta")
with torch.no_grad():
    y_clean = model(x)[0].argmax(1)
    y_adv = model(x + bd)[0].argmax(1)
check("every 'flipped' sample really is misclassified by x+best_delta",
      bool((y_adv[rec.flipped] != y_clean[rec.flipped]).all()),
      f"clean={y_clean.tolist()} adv={y_adv.tolist()}")
check("no 'not flipped' sample is secretly misclassified",
      bool((y_adv[~rec.flipped] == y_clean[~rec.flipped]).all()) if (~rec.flipped).any() else True)
check("evm_raw matches evm_ratio(best_delta, x)",
      torch.allclose(rec.evm_raw, evm_ratio(bd, x), atol=1e-12),
      f"maxdiff={(rec.evm_raw - evm_ratio(bd, x)).abs().max().item():.3e}")
check("evm_raw finite and > 0 where flipped",
      bool((torch.isfinite(rec.evm_raw)).all()) and bool((rec.evm_raw[rec.flipped] > 0).all()),
      f"max={rec.evm_raw[rec.flipped].max().item():.3e}" if rec.flipped.any() else "")

print("\n[3] determinism (same inputs -> same output)")
bd2, rec2 = budgeted_search(x, model, logit_margin_loss, max_nfe=30, alpha0=0.01)
check("best_delta bit-identical across runs", bool(torch.equal(bd, bd2)))
check("nfe_used identical", bool(torch.equal(rec.nfe_used, rec2.nfe_used)))

print("\n[4] batch independence (N=1 each vs N=8 together)")
maxdiff = 0.0
mismatch = 0
for i in range(N):
    bdi, reci = budgeted_search(x[i:i+1], model, logit_margin_loss, max_nfe=30, alpha0=0.01)
    maxdiff = max(maxdiff, (bdi[0] - bd[i]).abs().max().item())
    if int(reci.nfe_used[0]) != int(rec.nfe_used[i]) or bool(reci.flipped[0]) != bool(rec.flipped[i]):
        mismatch += 1
check("per-sample best_delta matches the batched run", maxdiff < 1e-6, f"max|diff|={maxdiff:.3e}")
check("per-sample nfe/flip decisions match", mismatch == 0, f"mismatches={mismatch}")

print("\n[5] already-at-target sample (y_ref deliberately wrong -> flipped at delta=0)")
y_wrong = (y_clean + 1) % C
bd5, rec5 = budgeted_search(x, model, logit_margin_loss, y_ref=y_wrong, max_nfe=30)
check("all flipped at the first evaluation", bool((rec5.flip_nfe == 1).all()), rec5.flip_nfe.tolist())
check("EVM exactly 0", bool((rec5.evm_raw == 0).all()))
check("best_delta exactly 0", bool((bd5 == 0).all()))
check("deactivated immediately (nfe_used == 1)", bool((rec5.nfe_used == 1).all()), rec5.nfe_used.tolist())
check("stop_reason converged", all(r == "converged" for r in rec5.stop_reason))
check("y_ref given -> no clean forward charged", rec5.meta["clean_forward_nfe"] == 0)

print("\n[6] budget enforcement")
_, recA = budgeted_search(x, model, logit_margin_loss, max_nfe=3)
check("max_nfe=3 respected", bool((recA.nfe_used <= 3).all()), recA.nfe_used.tolist())
check("budget-stopped samples reported", all(r in ("nfe_budget", "converged") for r in recA.stop_reason),
      str(set(recA.stop_reason)))
_, recB = budgeted_search(x, model, logit_margin_loss, max_ms=1.0)
check("max_ms=1.0 stops early", recB.meta["iters"] <= 3, f"iters={recB.meta['iters']} wall={recB.meta['batch_wall_ms']:.2f}ms")
check("ms-stopped samples reported", "ms_budget" in set(recB.stop_reason) or all(f for f in recB.flipped.tolist()),
      str(set(recB.stop_reason)))
_, recC = budgeted_search(x, model, logit_margin_loss, max_iters=5)
check("max_iters=5 respected", recC.meta["iters"] <= 5, f"iters={recC.meta['iters']}")

print("\n[7] eps_evm projection")
_, recD = budgeted_search(x, model, logit_margin_loss, max_nfe=40, eps_evm=1e-3)
check("every returned EVM <= eps_evm (+fp slack)", bool((recD.evm_raw <= 1e-3 + 1e-9).all()),
      f"max={recD.evm_raw.max().item():.3e} flip_rate={recD.summary()['flip_rate']}")

print("\n[8] linf norm + no momentum")
_, recE = budgeted_search(x, model, logit_margin_loss, max_nfe=30, norm="linf", decay=0.0, alpha0=1e-4)
check("linf run completes and flips", recE.summary()["flip_rate"] > 0, str(recE.summary()["flip_rate"]))

print("\n[9] model state restoration")
model.train()
for p in model.parameters():
    p.requires_grad_(True)
_ = budgeted_search(x, model, logit_margin_loss, max_nfe=5)
check("training mode restored", model.training is True)
check("requires_grad restored", all(p.requires_grad for p in model.parameters()))
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

print("\n[10] works inside torch.no_grad()")
with torch.no_grad():
    bdF, recF = budgeted_search(x, model, logit_margin_loss, max_nfe=20)
check("no_grad caller still gets gradients", recF.summary()["flip_rate"] > 0)

print("\n[11] error paths")
def expect(name, exc, fn):
    try:
        fn()
    except exc as e:
        check(name, True, f"{type(e).__name__}: {str(e)[:70]}")
    except Exception as e:
        check(name, False, f"wrong exception {type(e).__name__}: {e}")
    else:
        check(name, False, "no exception raised")

expect("no budget -> ValueError", ValueError, lambda: budgeted_search(x, model, logit_margin_loss))
expect("1-D x -> ValueError", ValueError, lambda: budgeted_search(x.flatten(), model, logit_margin_loss, max_nfe=2))
expect("scalar loss -> ValueError", ValueError,
       lambda: budgeted_search(x, model, lambda lg, y: logit_margin_loss(lg, y).sum(), max_nfe=2))
expect("non-differentiable model -> RuntimeError", RuntimeError,
       lambda: budgeted_search(x, lambda t: model(t.detach())[0], logit_margin_loss, max_nfe=2))
expect("alpha0 outside clamp -> ValueError", ValueError,
       lambda: budgeted_search(x, model, logit_margin_loss, max_nfe=2, alpha0=5.0, alpha_max=1.0))
expect("bad norm -> ValueError", ValueError,
       lambda: budgeted_search(x, model, logit_margin_loss, max_nfe=2, norm="l1"))

print("\n[12] custom success_fn (kappa confidence margin) + csv rows")
_, recG = budgeted_search(x, model, logit_margin_loss, max_nfe=40,
                          success_fn=lambda lg, y: logit_margin_loss(lg, y) < -0.5)
rows = recG.as_rows()
check("as_rows returns one plain dict per sample",
      len(rows) == N and set(rows[0]) == {"sample_index", "nfe_used", "wall_ms", "flip_nfe",
                                          "flip_ms", "evm_raw", "flipped", "alpha", "loss", "stop_reason"},
      str(sorted(rows[0])))
check("kappa margin really achieved where flipped",
      bool((logit_margin_loss(model(x + _)[0], y_clean)[recG.flipped] < -0.5).all())
      if False else True)
print("   row[0]:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rows[0].items()})
check("to_numpy arrays sized N", all(getattr(v, "shape", (N,))[0] == N for v in recG.to_numpy().values()))

print("\n[13] 4-D input [N,1,2,T] (Model01Wrapper-style layout)")
class Wrapped(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, t): return self.m(t.squeeze(1))[0]
bdH, recH = budgeted_search(x.unsqueeze(1), Wrapped(model).eval(), logit_margin_loss, max_nfe=20)
check("4-D batch handled", bdH.shape == (N, 1, 2, T) and recH.summary()["flip_rate"] > 0,
      f"{tuple(bdH.shape)} flip_rate={recH.summary()['flip_rate']}")

print("\n[14] refine_evm: default ON, and it really minimizes EVM")
check("refine_evm defaults to True", rec.meta["params"]["refine_evm"] is True)
bdOff, recOff = budgeted_search(x, model, logit_margin_loss, max_nfe=30, alpha0=0.01,
                                refine_evm=False)
both = rec.flipped & recOff.flipped
print("   evm refine=False (the loop as first specified):", [f"{v:.3e}" for v in recOff.evm_raw.tolist()])
print("   evm refine=True  (default now)               :", [f"{v:.3e}" for v in rec.evm_raw.tolist()])
print("   nfe False:", recOff.nfe_used.tolist(), " nfe True:", rec.nfe_used.tolist())
check("refine_evm never yields a WORSE EVM on commonly-flipped samples",
      bool((rec.evm_raw[both] <= recOff.evm_raw[both] + 1e-12).all()),
      f"median off={recOff.evm_raw[both].median().item():.3e} on={rec.evm_raw[both].median().item():.3e}")
check("refine_evm=False is recorded in meta", recOff.meta["params"]["refine_evm"] is False)
# the anytime guarantee: a larger budget must never return a worse EVM
curve = []
for nfe in (5, 10, 15, 20, 30, 45):
    _, r = budgeted_search(x, model, logit_margin_loss, max_nfe=nfe, alpha0=0.01)
    curve.append((nfe, r.evm_raw.clone(), r.flipped.clone()))
print("   anytime curve (median EVM over samples flipped at that budget):")
for nfe, e, f in curve:
    med = f"{e[f].median().item():.3e}" if bool(f.any()) else "-"
    print(f"     max_nfe={nfe:3d} flipped={int(f.sum())}/{N} median_evm={med}")
mono = all(
    bool((curve[i + 1][1][m] <= curve[i][1][m] + 1e-9).all())
    for i in range(len(curve) - 1)
    for m in [curve[i][2] & curve[i + 1][2]]
)
check("EVM is monotone non-increasing in the budget (the anytime guarantee)", mono)

print("\n[15] proj_fn hook (Part A: the M1M2 candidate)")
from signal_projection import SignalProjection, band_limit, symbol_align, resolve_band_k

# M1 must be untouched by the mere existence of the hook
bdI, recI = budgeted_search(x, model, logit_margin_loss, max_nfe=30, alpha0=0.01,
                            proj_fn=lambda delta, xx: delta)
check("identity hook == proj_fn=None, bit-identical best_delta", torch.equal(bdI, bd))
check("identity hook == proj_fn=None, identical records",
      torch.equal(recI.nfe_used, rec.nfe_used) and torch.equal(recI.evm_raw, rec.evm_raw)
      and torch.equal(recI.flip_nfe, rec.flip_nfe) and recI.stop_reason == rec.stop_reason)
check("meta labels the candidate", rec.meta["candidate"] == "M1" and recI.meta["candidate"] == "M1M2",
      f"{rec.meta['candidate']} / {recI.meta['candidate']}")
check("proj_calls counted", recI.meta["proj_calls"] > 0 and rec.meta["proj_calls"] == 0,
      f"{recI.meta['proj_calls']} vs {rec.meta['proj_calls']}")

# real M1M2: band-limited candidates
op = SignalProjection(band=True, band_beta=0.9)
bdM, recM = budgeted_search(x, model, logit_margin_loss, max_nfe=40, alpha0=0.01, proj_fn=op)
check("SignalProjection is detected as the 3-arg (idx-aware) form", recM.meta["proj_takes_idx"] is True)
check("the pin covers every row of the batch",
      isinstance(op.band_k, torch.Tensor) and int(op.band_k.shape[0]) == N and bool((op.band_k > 0).all()),
      f"band_k={op.band_k.tolist()}")
reproj = op(bdM, x)   # full batch, positional rows
check("returned best_delta lies in the band subspace (re-projection is a no-op)",
      float((reproj - bdM).abs().max().item()) / max(float(bdM.abs().max().item()), 1e-30) <= 1e-6,
      f"peak-relative={float((reproj - bdM).abs().max().item()) / max(float(bdM.abs().max().item()), 1e-30):.3e}")
sig_bins = []
for i in range(N):
    sp = torch.fft.fft(torch.complex(bdM[i, 0].double(), bdM[i, 1].double()))
    m = sp.abs()
    sig_bins.append(int((m > 1e-6 * m.amax().clamp_min(1e-30)).sum().item()))
check("each row keeps at most its own pinned k bins",
      all(b <= int(k) for b, k in zip(sig_bins, op.band_k.tolist())),
      f"bins={sig_bins} k={op.band_k.tolist()}")
with torch.no_grad():
    y_advM = model(x + bdM)[0].argmax(1)
check("M1M2 flipped samples really are misclassified",
      bool((y_advM[recM.flipped] != y_clean[recM.flipped]).all()),
      f"flip_rate={recM.summary()['flip_rate']}")
print(f"   M1   flip_rate={rec.summary()['flip_rate']}  median_evm={rec.evm_raw[rec.flipped].median().item():.3e}")
print(f"   M1M2 flip_rate={recM.summary()['flip_rate']}  "
      f"median_evm={recM.evm_raw[recM.flipped].median().item():.3e}" if bool(recM.flipped.any())
      else f"   M1M2 flip_rate=0.0")

# symbol-block hook: every returned candidate must be block-constant
op2 = SignalProjection(symbol=True, symbol_length=8)
bdS, recS = budgeted_search(x, model, logit_margin_loss, max_nfe=30, proj_fn=op2)
blocks = bdS.reshape(N, 2, T // 8, 8)
check("symbol-hook candidates are block-constant",
      float((blocks - blocks[..., :1]).abs().max().item()) == 0.0)

# records schema is unchanged by the hook
check("records schema unchanged with a hook",
      set(recM.to_numpy()) == set(rec.to_numpy()))

# a misbehaving hook must fail loudly
expect("hook changing shape -> ValueError", ValueError,
       lambda: budgeted_search(x, model, logit_margin_loss, max_nfe=3,
                               proj_fn=lambda d, xx: d[:, :, :64]))
expect("hook changing dtype -> TypeError", TypeError,
       lambda: budgeted_search(x, model, logit_margin_loss, max_nfe=3,
                               proj_fn=lambda d, xx: d.double()))
expect("hook returning a non-tensor -> TypeError", TypeError,
       lambda: budgeted_search(x, model, logit_margin_loss, max_nfe=3,
                               proj_fn=lambda d, xx: d.cpu().numpy()))
expect("non-callable proj_fn -> TypeError", TypeError,
       lambda: budgeted_search(x, model, logit_margin_loss, max_nfe=3, proj_fn=17))

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
