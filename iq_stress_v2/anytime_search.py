"""
M1 -- anytime_search: budgeted iterative optimizer for IQ numerical-boundary tests.

WHAT THIS IS
------------
A per-sample, budget-aware gradient optimizer over an additive perturbation
`delta` on an IQ batch. Unlike a fixed-step attack (torchattacks' PGD/BIM run
`steps` iterations for every sample regardless), this one:

  * spends its budget where it is still useful -- a sample that has already
    reached the objective and whose step size has collapsed is removed from the
    batch (`active_mask`), so the remaining compute goes to the hard samples;
  * is interruptible -- `max_nfe` / `max_ms` bound the work, and whatever has
    been found when the budget runs out is returned (the "anytime" property);
  * keeps the *minimum-EVM* successful perturbation per sample (`best_delta`),
    not merely the last iterate, and with `refine_evm` (ON by default) that
    buffer falls monotonically, so a bigger budget is never worse than a
    smaller one -- the actual anytime guarantee;
  * reports per-sample cost and time-to-success (`nfe_used`, `wall_ms`,
    `flip_nfe`, `flip_ms`) so budget-vs-success curves can be plotted without
    re-running anything;
  * takes an optional per-step projection hook (`proj_fn`), which is how the
    M1M2 candidate is built: pass `signal_projection.SignalProjection` and
    every candidate the search evaluates is constrained to the communication
    structure subspace. `proj_fn=None` (default) is plain M1.

VERIFIED INTERFACE (read from the sibling PoC repo, not assumed)
----------------------------------------------------------------
Checked against `src/adapters/attack_adapter.py`, `src/adapters/awn_adapter.py`,
`src/sensing/normalize.py` and `configs/hailo_full_matrix.json`:

  * IQ tensor layout is `[N, 2, T]` float32 -- channel 0 = I (real),
    channel 1 = Q (imag), T = `sensing.segment_len` = 128
    (`normalize.to_awn_input`, and the explicit
    `if x.ndim != 3 or x.shape[1] != 2: raise ValueError` guard in both
    adapters). This module is shape-agnostic beyond "dim 0 is the batch", so
    `[N, 2, T]` and `[N, 1, 2, T]` both work; every per-sample reduction runs
    over `dims = 1..ndim-1`.
  * The real model forward returns a TUPLE `(logit, regu_sum)`
    (`awn_adapter.AWNModelAdapter.infer`: `logit, _regu_sum = self.model(x_t)`);
    `Model01Wrapper` unwraps it to bare logits. `_as_logits()` below accepts
    either, so `model` may be the raw AWN or a wrapper.
  * 11 classes (`_AWN_N_CLASSES`, `configs/hailo_full_matrix.json:modulations`).
  * Untargeted convention in this project is "move away from the model's OWN
    clean prediction" (`attack_adapter.apply`: `y_pred = wrapped_model(x_ta)
    .argmax(dim=1)`, passed as the label to every attack). `y_ref=None` below
    reproduces exactly that.
  * `attack_adapter`'s `[0,1]`-domain min-max bridge
    (`iq_to_ta_input_minmax` / `ta_output_to_iq_minmax`) exists only because
    torchattacks assumes image-style `[0,1]` 4D input. This module calls the
    model directly, so it stays in the RAW IQ domain end to end -- which is
    also why `evm_raw` really is raw: `delta` and `x` are never rescaled, and
    no `torch.clamp(..., 0, 1)` can clip the ~12% of samples that fall outside
    `[-1, 1]`.
  * `attack_adapter`'s `TemperatureLogitsWrapper` exists because this
    checkpoint's top1-top2 logit gaps reach the hundreds, so float32 softmax
    saturates exactly and `CrossEntropyLoss` backprops an exactly-zero
    gradient. A *logit margin* loss (`logit_margin_loss` below) is computed on
    raw logits with no softmax, so it has no saturation regime and needs no
    temperature hack. Pass a temperature-scaled margin only if you deliberately
    want one.
  * Per-sample return fields mirror the adapter's own per-sample meta arrays
    (`attack_iq_linf_normalized` float32 `[N]`,
    `attack_gradient_nonzero_count` int64 `[N]`), so
    `BudgetedSearchRecords.to_numpy()` drops straight into
    `src/utils/csv_writer.py`.

BATCH INDEPENDENCE
------------------
`model.eval()` is forced for the duration of the call (and the previous mode
restored afterwards, as `attack_adapter.apply`'s `finally` block does). This
matters for correctness, not just for BN statistics: per-sample gradients are
obtained from one `autograd.grad(loss.sum(), inp)` call, which is only equal to
N independent backward passes if the forward has no cross-sample coupling. In
eval mode BatchNorm uses running statistics, so each sample is independent and
`active_mask` sub-batching cannot change any sample's trajectory. Do not call
this with a model in train mode -- hence the forced `.eval()`.

Unlike `torchattacks.CW` (whose `cost.item() > prev_cost` early stop compares a
whole-batch-summed cost, making its result batch-size dependent -- see
`attack_adapter.apply`'s batching notes), every stopping and step-size decision
here is per sample, so batching is an implementation optimization only.

CONVENTIONS
-----------
  * `margin_fn(logits, y_ref) -> [N]` is MINIMIZED. `logit_margin_loss`
    (`z_y - max_{j != y} z_j`) is the canonical choice: it crosses 0 exactly at
    the decision boundary.
  * "target reached" / "flip" defaults to the prediction actually changing
    (`argmax(logits) != y_ref`), independently of the loss convention. Override
    with `success_fn` for a confidence margin, e.g.
    `lambda lg, y: logit_margin_loss(lg, y) < -kappa`.
  * `g` is the NORMALIZED DESCENT direction of the margin loss (i.e. built from
    `-dL/ddelta`), so `delta = alpha * g` moves the loss down.
  * EVM is the RMS error-vector magnitude as a fraction of signal RMS:
    `sqrt(sum(delta^2) / sum(x^2))` per sample. Over `[N, 2, T]` this sums
    I^2 + Q^2, i.e. it is the usual complex-baseband EVM. Multiply by 100 for %.

Usage
-----
    from anytime_search import budgeted_search, logit_margin_loss

    best_delta, rec = budgeted_search(
        x, model, logit_margin_loss, max_nfe=50, max_ms=2000.0, alpha0=0.01,
    )
    x_adv = x + best_delta
    rows = rec.as_rows()            # -> csv_writer
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

__all__ = [
    "NORMS",
    "BudgetedSearchRecords",
    "budgeted_search",
    "logit_margin_loss",
    "evm_ratio",
]

NORMS = ("l2", "linf")

# Guard for every division by a norm/energy. Deliberately far below float32
# resolution so it never perturbs a well-scaled sample, and never 0 so an
# all-zero gradient or an all-zero segment yields 0 rather than NaN.
_TINY = 1e-12

LossFn = Callable[[Tensor, Tensor], Tensor]
SuccessFn = Callable[[Tensor, Tensor], Tensor]


# --------------------------------------------------------------------------- #
# validators (standalone copies of src/utils/config.py's require_* helpers --
# this module is importable without the PoC repo on sys.path)
# --------------------------------------------------------------------------- #
def _require_positive_finite_float(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return v


def _require_nonneg_finite_float(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return v


def _require_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


# --------------------------------------------------------------------------- #
# losses / metrics
# --------------------------------------------------------------------------- #
def logit_margin_loss(logits: Tensor, y: Tensor) -> Tensor:
    """
    Per-sample logit margin `z_y - max_{j != y} z_j`, computed on RAW logits.

    > 0  : still classified as `y` (the margin is how far from the boundary).
    < 0  : already misclassified.

    Minimizing this is the untargeted objective. No softmax is involved, so it
    does not suffer the exact float32 saturation that makes CrossEntropyLoss
    backprop zero on this checkpoint (see module docstring).
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be [N, C], got {tuple(logits.shape)}")
    if logits.shape[1] < 2:
        raise ValueError(f"logit_margin_loss needs C >= 2 classes, got C={logits.shape[1]}")
    if y.ndim != 1 or y.shape[0] != logits.shape[0]:
        raise ValueError(f"y must be [N] matching logits [N, C]; got {tuple(y.shape)} vs {tuple(logits.shape)}")

    idx = y.view(-1, 1)
    true_logit = logits.gather(1, idx).squeeze(1)
    other = logits.scatter(1, idx, float("-inf")).amax(dim=1)
    return true_logit - other


def evm_ratio(delta: Tensor, x: Tensor, eps: float = _TINY) -> Tensor:
    """
    RMS error-vector magnitude per sample, as a fraction of the signal's RMS:
    `sqrt(sum(delta^2) / sum(x^2))`, reduced over every non-batch dim.

    Computed in float64 regardless of input dtype -- at the EVM levels this
    search targets (1e-3 and below) a float32 sum over 256 elements loses
    enough precision to reorder two candidate deltas, which would corrupt the
    `best_delta` selection itself.
    """
    if delta.shape != x.shape:
        raise ValueError(f"delta {tuple(delta.shape)} and x {tuple(x.shape)} must have the same shape")
    dims = tuple(range(1, x.ndim))
    num = delta.detach().double().pow(2).sum(dim=dims)
    den = x.detach().double().pow(2).sum(dim=dims).clamp_min(eps)
    return (num / den).sqrt()


# --------------------------------------------------------------------------- #
# internals
# --------------------------------------------------------------------------- #
def _as_logits(out: object) -> Tensor:
    """Accept bare logits or the real AWN's `(logit, regu_sum)` tuple."""
    if isinstance(out, (tuple, list)):
        if not out:
            raise ValueError("model returned an empty tuple/list; expected (logits, ...)")
        out = out[0]
    if not isinstance(out, Tensor):
        raise TypeError(f"model must return a Tensor (or a tuple starting with one), got {type(out).__name__}")
    if out.ndim != 2:
        raise ValueError(f"model must return logits [N, C], got {tuple(out.shape)}")
    return out


def _bcast(v: Tensor, ndim: int) -> Tensor:
    """View a per-sample `[N]` vector as `[N, 1, 1, ...]` for broadcasting."""
    return v.view(-1, *([1] * (ndim - 1)))


def _unit_dir(v: Tensor, norm: str, dims: Tuple[int, ...]) -> Tensor:
    """Unit-length step direction under the chosen norm."""
    if norm == "linf":
        return v.sign()
    scale = v.pow(2).sum(dim=dims, keepdim=True).sqrt().clamp_min(_TINY)
    return v / scale


def _l1_mean_normalize(v: Tensor, dims: Tuple[int, ...]) -> Tensor:
    """
    MI-FGSM's gradient normalization: divide by mean(|g|) before accumulating
    into the momentum buffer, so the buffer is not dominated by whichever
    iteration happened to have the largest raw gradient magnitude
    (torchattacks.MIFGSM does the same before its sign() step).
    """
    return v / v.abs().mean(dim=dims, keepdim=True).clamp_min(_TINY)


def _shrink_toward_zero(delta: Tensor, step: Tensor, norm: str, dims: Tuple[int, ...]) -> Tensor:
    """
    Move `delta` back toward 0 by `step` in the chosen norm, never past 0.

    Used by `refine_evm` for samples that have ALREADY reached the target: the
    useful move there is to give perturbation energy back, not to push further
    into the wrong class.
      l2   : scale so that ||delta||_2 drops by `step`.
      linf : pull every element's magnitude down by `step`.
    """
    if norm == "linf":
        return delta.sign() * (delta.abs() - step).clamp_min(0.0)
    cur = delta.pow(2).sum(dim=dims, keepdim=True).sqrt().clamp_min(_TINY)
    return delta * (1.0 - step / cur).clamp_min(0.0)


def _project_evm(delta: Tensor, x: Tensor, eps_evm: float) -> Tensor:
    """Scale `delta` down (never up) so its per-sample EVM is <= eps_evm."""
    cur = evm_ratio(delta, x).to(delta.dtype)
    factor = (eps_evm / cur.clamp_min(_TINY)).clamp(max=1.0)
    return delta * _bcast(factor, delta.ndim)


def _eval_batch(
    model: Callable[[Tensor], object],
    x_sub: Tensor,
    delta_sub: Tensor,
    y_sub: Tensor,
    margin_fn: LossFn,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    One forward + backward on a sub-batch. Returns (logits, loss, grad), all
    detached. `grad` is dL/d(delta) for each sample (equal to dL/d(x+delta)).
    """
    inp = (x_sub + delta_sub).detach().requires_grad_(True)
    logits = _as_logits(model(inp))
    loss = margin_fn(logits, y_sub)
    if loss.ndim == 2 and loss.shape[1] == 1:
        loss = loss.squeeze(1)
    if loss.ndim != 1 or loss.shape[0] != x_sub.shape[0]:
        raise ValueError(
            f"margin_fn must return a per-sample [N] tensor; got {tuple(loss.shape)} for N={x_sub.shape[0]}. "
            "A scalar (already-reduced) loss would make per-sample step-size adaptation meaningless."
        )
    try:
        (grad,) = torch.autograd.grad(loss.sum(), inp)
    except RuntimeError as exc:  # most commonly: loss not connected to inp
        raise RuntimeError(
            f"backward through margin_fn(model(x + delta)) failed ({type(exc).__name__}: {exc}). "
            "The model must be differentiable w.r.t. its input and margin_fn must not detach/no_grad it "
            "(a numpy-fallback model has nothing to backprop through)."
        ) from exc
    return logits.detach(), loss.detach(), grad.detach()


def _apply_proj(
    proj_fn: Callable[..., Tensor],
    delta_sub: Tensor,
    x_sub: Tensor,
    idx: Tensor,
    takes_idx: bool,
) -> Tensor:
    """Call the per-step projection hook and check what it gave back."""
    out = proj_fn(delta_sub, x_sub, idx) if takes_idx else proj_fn(delta_sub, x_sub)
    if not isinstance(out, Tensor):
        raise TypeError(f"proj_fn must return a Tensor, got {type(out).__name__}")
    if out.shape != delta_sub.shape:
        raise ValueError(
            f"proj_fn must preserve shape: got {tuple(out.shape)} for input {tuple(delta_sub.shape)}"
        )
    if out.dtype != delta_sub.dtype:
        raise TypeError(
            f"proj_fn must preserve dtype: got {out.dtype} for input {delta_sub.dtype}"
        )
    return out.detach()


# --------------------------------------------------------------------------- #
# result container
# --------------------------------------------------------------------------- #
@dataclass
class BudgetedSearchRecords:
    """
    Per-sample record, all tensors `[N]` on `x`'s device.

    nfe_used    int64   model evaluations charged to this sample. One NFE is
                        one forward+backward on it; the `y_ref=None` clean
                        forward, when performed, costs 1 NFE for every sample
                        (`meta["clean_forward_nfe"]`). A sample stops
                        accumulating NFE once it leaves `active_mask`.
    wall_ms     float64 wall time of the iterations during which this sample
                        was still active. Each iteration's full measured
                        elapsed time is charged to EVERY sample in it -- this
                        is "how long this sample was being worked on", NOT an
                        amortized per-sample cost, so these do not sum to
                        `meta["batch_wall_ms"]` for N > 1. For honest
                        single-sample latency, run with N=1.
    flip_nfe    int64   `nfe_used` at the first iteration where the target was
                        reached; -1 if never reached.
    flip_ms     float64 `wall_ms` at that same moment; NaN if never reached.
    evm_raw     float64 raw-domain EVM of the returned `best_delta`.
    flipped     bool    target reached at least once.
    alpha       float   final per-sample step size (collapsed ~= converged).
    loss        float   margin loss at the last evaluation of this sample.
    stop_reason str     per sample: "converged" | "nfe_budget" | "ms_budget" |
                        "max_iters".
    """

    nfe_used: Tensor
    wall_ms: Tensor
    flip_nfe: Tensor
    flip_ms: Tensor
    evm_raw: Tensor
    flipped: Tensor
    alpha: Tensor
    loss: Tensor
    stop_reason: List[str]
    meta: Dict[str, object]

    def to_numpy(self) -> Dict[str, object]:
        """Per-sample arrays as numpy, ready for src/utils/csv_writer.py."""
        return {
            "nfe_used": self.nfe_used.cpu().numpy(),
            "wall_ms": self.wall_ms.cpu().numpy(),
            "flip_nfe": self.flip_nfe.cpu().numpy(),
            "flip_ms": self.flip_ms.cpu().numpy(),
            "evm_raw": self.evm_raw.cpu().numpy(),
            "flipped": self.flipped.cpu().numpy(),
            "alpha": self.alpha.cpu().numpy(),
            "loss": self.loss.cpu().numpy(),
            "stop_reason": list(self.stop_reason),
        }

    def as_rows(self) -> List[Dict[str, object]]:
        """One plain-python dict per sample (CSV-writer friendly)."""
        arrays = self.to_numpy()
        n = int(self.nfe_used.shape[0])
        rows: List[Dict[str, object]] = []
        for i in range(n):
            row: Dict[str, object] = {"sample_index": i}
            for key, arr in arrays.items():
                value = arr[i]
                row[key] = value if key == "stop_reason" else value.item()
            rows.append(row)
        return rows

    def summary(self) -> Dict[str, object]:
        """Batch-level roll-up (flip rate, median cost/EVM over flipped samples)."""
        flipped = self.flipped
        n = int(flipped.shape[0])
        n_flipped = int(flipped.sum().item())
        out: Dict[str, object] = {
            "n": n,
            "n_flipped": n_flipped,
            "flip_rate": (n_flipped / n) if n else 0.0,
            "nfe_used_mean": float(self.nfe_used.double().mean().item()) if n else 0.0,
            "batch_wall_ms": self.meta.get("batch_wall_ms"),
            "iters": self.meta.get("iters"),
        }
        if n_flipped:
            out["flip_nfe_median"] = float(self.flip_nfe[flipped].double().median().item())
            out["flip_ms_median"] = float(self.flip_ms[flipped].median().item())
            out["evm_raw_median_flipped"] = float(self.evm_raw[flipped].median().item())
            out["evm_raw_max_flipped"] = float(self.evm_raw[flipped].max().item())
        return out


# --------------------------------------------------------------------------- #
# the optimizer
# --------------------------------------------------------------------------- #
def budgeted_search(
    x: Tensor,
    model: Callable[[Tensor], object],
    margin_fn: LossFn,
    *,
    y_ref: Optional[Tensor] = None,
    max_nfe: Optional[int] = None,
    max_ms: Optional[float] = None,
    max_iters: Optional[int] = None,
    alpha0: float = 0.01,
    decay: float = 1.0,
    norm: str = "l2",
    grow: float = 1.5,
    shrink: float = 0.75,
    settle: float = 0.5,
    alpha_min: float = 1e-8,
    alpha_max: float = 1.0,
    stop_alpha: float = 1e-4,
    improve_tol: float = 0.0,
    success_fn: Optional[SuccessFn] = None,
    eps_evm: Optional[float] = None,
    clamp: Optional[Tuple[float, float]] = None,
    refine_evm: bool = True,
    proj_fn: Optional[Callable[..., Tensor]] = None,
    sync_cuda: bool = True,
) -> Tuple[Tensor, BudgetedSearchRecords]:
    """
    Budgeted iterative optimizer: minimize `margin_fn` per sample while keeping
    the minimum-EVM perturbation that reaches the target.

    Parameters
    ----------
    x           `[N, 2, T]` float IQ batch (any `[N, ...]` shape works). Raw
                domain -- do NOT pre-map into a `[0,1]` attack domain, or
                `evm_raw` stops being raw.
    model       callable `x -> logits [N, C]` or `-> (logits, aux)`. Must be
                differentiable w.r.t. its input. Forced to `.eval()` for the
                duration (previous mode and `requires_grad` flags restored).
    margin_fn   `(logits, y_ref) -> [N]`, MINIMIZED. See `logit_margin_loss`.
    y_ref       reference labels `[N]`. `None` (default) = the model's own
                clean prediction, this project's untargeted convention; that
                clean forward costs 1 NFE per sample.
    max_nfe     per-sample cap on model evaluations (NOT a batch total), so a
                budget means the same thing whatever N is.
    max_ms      wall-clock cap for the WHOLE call, in ms, checked at the top of
                each iteration; an iteration already in flight is never cut
                short, so the real runtime can overshoot by one iteration.
    max_iters   optional hard iteration cap (safety net / reproducible runs).
                At least one of `max_nfe` / `max_ms` / `max_iters` is required.
    alpha0      initial per-sample step size, in the units of `x` (L2 step
                length when `norm="l2"`, per-element when `norm="linf"`).
    decay       momentum decay (1.0 = MI-FGSM's accumulation; 0.0 = none).
    norm        "l2" (default, matches the L2-flavoured EVM objective) or
                "linf" (sign steps, PGD-style).
    grow/shrink/settle
                step-size factors: not-yet-flipped & loss improved -> *grow;
                not-yet-flipped & not improved -> *shrink; already flipped ->
                *settle (shrink toward the boundary to trade EVM down).
    alpha_min/alpha_max
                clamp applied after every adaptation.
    stop_alpha  a FLIPPED sample whose alpha falls below this is deactivated
                (further refinement cannot pay for itself).
    improve_tol loss must drop by more than this to count as "improved".
    success_fn  `(logits, y_ref) -> bool [N]`. Default `argmax != y_ref`.
    eps_evm     optional per-sample EVM ceiling; `delta` is projected (scaled
                down) onto it after every step. `None` = unconstrained, which
                is the point of a minimum-EVM search.
    clamp       optional `(lo, hi)` box on `x + delta`. `None` by default and
                normally correct: this project's IQ is NOT confined to
                `[-1, 1]` (~12% of samples fall outside it), so clamping would
                inject clipping artifacts into the clean-vs-adversarial diff.
    refine_evm  ON by default, because it is what makes the anytime guarantee
                monotone: `best_evm` can then only fall, so stopping at any
                budget returns a result no worse than stopping earlier. Pass
                `refine_evm=False` to get the loop exactly as first specified
                (and to reproduce runs made before this became the default).

                With it off, a sample that has reached the target keeps
                stepping in the SAME descent direction with a *settle*-shrunk
                step, so ||delta|| (and therefore EVM) only ever grows after
                the first success. The "update best_delta when the current raw
                EVM is smaller" rule can then never fire a second time, and
                `evm_raw` is exactly the EVM at the flip iteration -- post-flip
                compute buys early deactivation and nothing else. That is a
                coherent design (find the boundary fast, stop), it just is not
                a minimization.

                With it ON, an already-flipped sample instead walks BACK along
                its own perturbation by `alpha` (`_shrink_toward_zero`), giving
                energy back until it un-flips; the un-flipped sample then meets
                the ordinary rules again (loss got worse -> *shrink) and steps
                forward with a smaller alpha. Alternating those two moves with
                the *settle* rule is a bisection on the boundary, so `best_evm`
                falls monotonically and `best_delta` really is the
                minimum-EVM success seen. Costs more NFE per sample.
    proj_fn     optional per-step projection hook, called as
                `proj_fn(delta, x)` -- or `proj_fn(delta, x, idx)` if its
                signature takes a third positional parameter, where `idx` are
                the row indices of the active sub-batch in the ORIGINAL batch.
                It is applied to the freshly updated `delta` at the END of each
                iteration, i.e. after the step (and after `eps_evm` /`clamp`)
                and BEFORE the margin loss and EVM of that candidate are
                computed at the next evaluation, so every recorded loss,
                success flag and `evm_raw` belongs to the PROJECTED candidate
                and `best_delta` is itself projected. Must return a tensor of
                the same shape and dtype it was given.

                `None` (default) keeps the search bit-identical to a build
                without this parameter; M1 behaviour is untouched. Passing
                `signal_projection.SignalProjection` gives the M1M2 candidate.

                Order note: `eps_evm` and `clamp` are applied BEFORE the hook.
                An EVM ceiling still holds afterwards for any non-expansive
                hook, which every projection in `signal_projection` is (they
                are orthogonal projections, so ||Pi(d)|| <= ||d||); a hook that
                can grow the norm would invalidate `eps_evm`.

                The hook sees only the ACTIVE sub-batch. A hook carrying
                per-sample state (such as a pinned `band_k`) must therefore key
                that state by `idx`, not by position -- which is exactly why
                the three-argument form exists, and what
                `SignalProjection.__call__(delta, x, idx)` does.
    sync_cuda   `torch.cuda.synchronize()` around each timed region when `x` is
                on CUDA, so `wall_ms` / `flip_ms` are not meaningless async
                launch times.

    Returns
    -------
    (best_delta, records)
        `best_delta` `[N, ...]` -- for a FLIPPED sample, the minimum-EVM delta
        that reached the target; for a sample that never flipped, the LAST
        iterate (so `x + best_delta` is still the best effort made, and
        `records.flipped` tells the two cases apart -- check it before
        reporting any EVM statistic).
    """
    # ---- validation -------------------------------------------------------
    if not isinstance(x, Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.ndim < 2:
        raise ValueError(f"x must be at least 2-D ([N, ...]); got {tuple(x.shape)}")
    if not x.is_floating_point():
        raise TypeError(f"x must be a floating-point tensor, got {x.dtype}")
    if not callable(model):
        raise TypeError("model must be callable")
    if not callable(margin_fn):
        raise TypeError("margin_fn must be callable")
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    if max_nfe is None and max_ms is None and max_iters is None:
        raise ValueError(
            "a compute budget is required: pass max_nfe (per-sample model evaluations) "
            "and/or max_ms (wall-clock ms) and/or max_iters"
        )
    if max_nfe is not None:
        _require_positive_int("max_nfe", max_nfe)
    if max_ms is not None:
        _require_positive_finite_float("max_ms", max_ms)
    if max_iters is not None:
        _require_positive_int("max_iters", max_iters)
    _require_positive_finite_float("alpha0", alpha0)
    _require_nonneg_finite_float("decay", decay)
    _require_positive_finite_float("grow", grow)
    _require_positive_finite_float("shrink", shrink)
    _require_positive_finite_float("settle", settle)
    _require_positive_finite_float("alpha_min", alpha_min)
    _require_positive_finite_float("alpha_max", alpha_max)
    _require_nonneg_finite_float("stop_alpha", stop_alpha)
    _require_nonneg_finite_float("improve_tol", improve_tol)
    if alpha_min > alpha_max:
        raise ValueError(f"alpha_min ({alpha_min}) must be <= alpha_max ({alpha_max})")
    if not (alpha_min <= alpha0 <= alpha_max):
        raise ValueError(f"alpha0 ({alpha0}) must lie in [alpha_min, alpha_max] = [{alpha_min}, {alpha_max}]")
    if eps_evm is not None:
        _require_positive_finite_float("eps_evm", eps_evm)
    if clamp is not None:
        if not (isinstance(clamp, Sequence) and len(clamp) == 2):
            raise ValueError(f"clamp must be a (lo, hi) pair, got {clamp!r}")
        lo, hi = float(clamp[0]), float(clamp[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
            raise ValueError(f"clamp must be a finite (lo, hi) pair with lo < hi, got {clamp!r}")
        clamp = (lo, hi)
    if success_fn is not None and not callable(success_fn):
        raise TypeError("success_fn must be callable")
    proj_takes_idx = False
    if proj_fn is not None:
        if not callable(proj_fn):
            raise TypeError("proj_fn must be callable")
        # probe the arity ONCE, outside the loop: three positional parameters
        # means the hook wants the active rows' original indices
        try:
            sig = inspect.signature(proj_fn)
            positional = [
                prm for prm in sig.parameters.values()
                if prm.kind in (prm.POSITIONAL_ONLY, prm.POSITIONAL_OR_KEYWORD)
            ]
            if any(prm.kind is prm.VAR_POSITIONAL for prm in sig.parameters.values()):
                proj_takes_idx = True
            else:
                bound = len(positional) - (1 if inspect.ismethod(proj_fn) else 0)
                proj_takes_idx = bound >= 3
        except (TypeError, ValueError):
            proj_takes_idx = False  # un-introspectable callable: use the 2-arg form

    x = x.detach()
    n = int(x.shape[0])
    if n == 0:
        raise ValueError("x must have a non-empty batch dimension")
    dims = tuple(range(1, x.ndim))
    device = x.device
    dtype = x.dtype

    def _sync() -> None:
        if sync_cuda and x.is_cuda:
            torch.cuda.synchronize(device)

    # ---- model state: force eval + no param grads, restore afterwards ------
    # (same contract as attack_adapter.apply()'s finally block)
    was_training = bool(getattr(model, "training", False))
    params = list(model.parameters()) if hasattr(model, "parameters") else []
    orig_requires_grad = [bool(p.requires_grad) for p in params]

    t_start = time.perf_counter()
    try:
        if hasattr(model, "eval"):
            model.eval()
        for p in params:
            p.requires_grad_(False)

        # ---- 2. state ------------------------------------------------------
        delta = torch.zeros_like(x)
        momentum = torch.zeros_like(x)
        active_mask = torch.ones(n, dtype=torch.bool, device=device)
        best_delta = torch.zeros_like(x)
        best_evm = torch.full((n,), float("inf"), dtype=torch.float64, device=device)

        nfe_used = torch.zeros(n, dtype=torch.int64, device=device)
        wall_ms = torch.zeros(n, dtype=torch.float64, device=device)
        flip_nfe = torch.full((n,), -1, dtype=torch.int64, device=device)
        flip_ms = torch.full((n,), float("nan"), dtype=torch.float64, device=device)
        flipped = torch.zeros(n, dtype=torch.bool, device=device)
        alpha = torch.full((n,), float(alpha0), dtype=dtype, device=device)
        prev_loss = torch.full((n,), float("inf"), dtype=torch.float32, device=device)
        last_loss = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        stop_reason: List[str] = ["max_iters"] * n

        nonfinite_grad_iters = 0
        nonfinite_loss_iters = 0
        clean_forward_nfe = 0
        proj_calls = 0

        # ---- reference labels: the model's own clean prediction ------------
        if y_ref is None:
            _sync()
            t_iter = time.perf_counter()
            with torch.no_grad():
                clean_logits = _as_logits(model(x))
            _sync()
            iter_ms = (time.perf_counter() - t_iter) * 1000.0
            y_ref = clean_logits.argmax(dim=1).detach()
            clean_forward_nfe = 1
            nfe_used += 1
            wall_ms += iter_ms
        else:
            if not isinstance(y_ref, Tensor):
                raise TypeError(f"y_ref must be a torch.Tensor or None, got {type(y_ref).__name__}")
            if y_ref.ndim != 1 or int(y_ref.shape[0]) != n:
                raise ValueError(f"y_ref must be [N]={n}, got {tuple(y_ref.shape)}")
            y_ref = y_ref.to(device=device, dtype=torch.long).detach()

        # ---- 3./4. unified loop --------------------------------------------
        # Iteration 0 IS step 3 of the spec: momentum is 0, so the update below
        # reduces to `delta = alpha0 * g` with g the normalized descent
        # direction at delta = 0, and no step-size adaptation fires for a
        # not-yet-flipped sample because prev_loss is still +inf.
        iters = 0
        with torch.enable_grad():  # work even if the caller is inside no_grad()
            while bool(active_mask.any()):
                if max_iters is not None and iters >= max_iters:
                    for i in active_mask.nonzero(as_tuple=False).flatten().tolist():
                        stop_reason[i] = "max_iters"
                    break
                if max_ms is not None and (time.perf_counter() - t_start) * 1000.0 >= max_ms:
                    for i in active_mask.nonzero(as_tuple=False).flatten().tolist():
                        stop_reason[i] = "ms_budget"
                    break

                # per-sample NFE budget
                can_run = active_mask.clone()
                if max_nfe is not None:
                    out_of_nfe = active_mask & (nfe_used >= max_nfe)
                    if bool(out_of_nfe.any()):
                        for i in out_of_nfe.nonzero(as_tuple=False).flatten().tolist():
                            stop_reason[i] = "nfe_budget"
                        active_mask = active_mask & ~out_of_nfe
                        can_run = can_run & ~out_of_nfe
                if not bool(can_run.any()):
                    break

                idx = can_run.nonzero(as_tuple=False).flatten()
                x_sub = x.index_select(0, idx)
                d_sub = delta.index_select(0, idx)
                y_sub = y_ref.index_select(0, idx)

                # --- gradient on the active sub-batch ------------------------
                _sync()
                t_iter = time.perf_counter()
                logits_s, loss_s, grad_s = _eval_batch(model, x_sub, d_sub, y_sub, margin_fn)
                _sync()
                iter_ms = (time.perf_counter() - t_iter) * 1000.0
                iters += 1

                nfe_used[idx] += 1
                wall_ms[idx] += iter_ms

                if not bool(torch.isfinite(grad_s).all()):
                    grad_s = torch.nan_to_num(grad_s, nan=0.0, posinf=0.0, neginf=0.0)
                    nonfinite_grad_iters += 1
                loss_f = loss_s.detach().to(torch.float32)
                if not bool(torch.isfinite(loss_f).all()):
                    # +inf == "no improvement" for the adaptation rule below
                    loss_f = torch.nan_to_num(loss_f, nan=float("inf"), posinf=float("inf"), neginf=-float("inf"))
                    nonfinite_loss_iters += 1
                last_loss[idx] = loss_f

                # --- target reached? ----------------------------------------
                if success_fn is None:
                    succ_s = logits_s.argmax(dim=1) != y_sub
                else:
                    succ_s = success_fn(logits_s, y_sub)
                    if not isinstance(succ_s, Tensor) or succ_s.shape != (idx.numel(),):
                        raise ValueError(
                            f"success_fn must return a bool tensor [N_active]={idx.numel()}, "
                            f"got {type(succ_s).__name__} {tuple(getattr(succ_s, 'shape', ()))}"
                        )
                    succ_s = succ_s.to(torch.bool)

                # first time this sample reached the target
                newly = succ_s & ~flipped.index_select(0, idx)
                if bool(newly.any()):
                    j = idx[newly]
                    flip_nfe[j] = nfe_used.index_select(0, j)
                    flip_ms[j] = wall_ms.index_select(0, j)
                flipped[idx] = flipped.index_select(0, idx) | succ_s

                # --- keep the minimum-EVM successful delta -------------------
                evm_s = evm_ratio(d_sub, x_sub)
                better = succ_s & (evm_s < best_evm.index_select(0, idx))
                if bool(better.any()):
                    j = idx[better]
                    best_delta[j] = d_sub[better]
                    best_evm[j] = evm_s[better]

                # --- per-sample step-size adaptation -------------------------
                a_sub = alpha.index_select(0, idx)
                prev_sub = prev_loss.index_select(0, idx)
                first_eval = ~torch.isfinite(prev_sub)
                improved = torch.isfinite(prev_sub) & (loss_f < prev_sub - improve_tol)
                factor = torch.where(
                    succ_s,
                    torch.full_like(a_sub, float(settle)),
                    torch.where(
                        improved,
                        torch.full_like(a_sub, float(grow)),
                        torch.full_like(a_sub, float(shrink)),
                    ),
                )
                # nothing to compare against on a sample's first evaluation, so
                # leave alpha at alpha0 (keeps step 3 exactly `alpha0 * g`)
                factor = torch.where(first_eval & ~succ_s, torch.ones_like(a_sub), factor)
                a_sub = (a_sub * factor).clamp(min=float(alpha_min), max=float(alpha_max))
                alpha[idx] = a_sub
                prev_loss[idx] = loss_f

                # --- deactivate finished samples -----------------------------
                # spec rule: reached the target and the step size has collapsed.
                # The `best_evm <= 0` term is an extra early exit for samples
                # already misclassified at delta = 0 -- EVM 0 is unbeatable, so
                # every further iteration on them is pure waste.
                done = succ_s & ((a_sub < stop_alpha) | (best_evm.index_select(0, idx) <= 0))
                if bool(done.any()):
                    j = idx[done]
                    active_mask[j] = False
                    for i in j.tolist():
                        stop_reason[i] = "converged"

                # --- momentum + step for the still-active samples ------------
                step_sel = active_mask.index_select(0, idx)
                if bool(step_sel.any()):
                    k = idx[step_sel]
                    g_hat = _l1_mean_normalize(-grad_s[step_sel], dims)  # descent direction
                    m = decay * momentum.index_select(0, k) + g_hat
                    momentum[k] = m
                    a_k = _bcast(alpha.index_select(0, k), x.ndim)
                    d_k = delta.index_select(0, k)
                    d_new = d_k + a_k * _unit_dir(m, norm, dims)
                    if refine_evm:
                        # already-flipped samples give perturbation energy back
                        # instead of pushing deeper; this is what keeps best_evm
                        # monotone (see the refine_evm docs)
                        d_back = _shrink_toward_zero(d_k, a_k, norm, dims)
                        d_new = torch.where(_bcast(succ_s[step_sel], x.ndim), d_back, d_new)
                    if eps_evm is not None:
                        d_new = _project_evm(d_new, x.index_select(0, k), float(eps_evm))
                    if clamp is not None:
                        x_k = x.index_select(0, k)
                        d_new = (x_k + d_new).clamp(min=clamp[0], max=clamp[1]) - x_k
                    if proj_fn is not None:
                        d_new = _apply_proj(
                            proj_fn, d_new, x.index_select(0, k), k, proj_takes_idx
                        )
                        proj_calls += 1
                    delta[k] = d_new

        # ---- 5. finalize ------------------------------------------------------
        # A sample that never reached the target has no "best" delta; return its
        # last iterate so `x + best_delta` is still its best effort, and let
        # `flipped` / `stop_reason` mark it.
        never = ~flipped
        if bool(never.any()):
            j = never.nonzero(as_tuple=False).flatten()
            best_delta[j] = delta.index_select(0, j)
            best_evm[j] = evm_ratio(delta.index_select(0, j), x.index_select(0, j))

        _sync()
        batch_wall_ms = (time.perf_counter() - t_start) * 1000.0

        meta: Dict[str, object] = {
            "module": "anytime_search.budgeted_search",
            "version": "M1/iq_stress_v2",
            "iters": iters,
            "batch_wall_ms": batch_wall_ms,
            "nfe_total": int(nfe_used.sum().item()),
            "clean_forward_nfe": clean_forward_nfe,
            "n": n,
            "n_flipped": int(flipped.sum().item()),
            "x_shape": tuple(int(s) for s in x.shape),
            "dtype": str(dtype),
            "device": str(device),
            "model_class": type(model).__name__,
            "success_criterion": "argmax != y_ref" if success_fn is None else "custom success_fn",
            "y_ref_source": "clean_prediction" if clean_forward_nfe else "caller",
            "nonfinite_grad_iters": nonfinite_grad_iters,
            "nonfinite_loss_iters": nonfinite_loss_iters,
            "proj_fn": None if proj_fn is None else type(proj_fn).__name__,
            "proj_takes_idx": proj_takes_idx,
            "proj_calls": proj_calls,
            "candidate": "M1" if proj_fn is None else "M1M2",
            "budget": {"max_nfe": max_nfe, "max_ms": max_ms, "max_iters": max_iters},
            "params": {
                "alpha0": float(alpha0), "decay": float(decay), "norm": norm,
                "grow": float(grow), "shrink": float(shrink), "settle": float(settle),
                "alpha_min": float(alpha_min), "alpha_max": float(alpha_max),
                "stop_alpha": float(stop_alpha), "improve_tol": float(improve_tol),
                "refine_evm": bool(refine_evm),
                "eps_evm": None if eps_evm is None else float(eps_evm),
                "clamp": None if clamp is None else (float(clamp[0]), float(clamp[1])),
            },
        }

        records = BudgetedSearchRecords(
            nfe_used=nfe_used,
            wall_ms=wall_ms,
            flip_nfe=flip_nfe,
            flip_ms=flip_ms,
            evm_raw=best_evm,
            flipped=flipped,
            alpha=alpha,
            loss=last_loss,
            stop_reason=stop_reason,
            meta=meta,
        )
        return best_delta, records

    finally:
        for p, rg in zip(params, orig_requires_grad):
            p.requires_grad_(rg)
        if was_training and hasattr(model, "train"):
            model.train()
