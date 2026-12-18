"""
Placeholder + real adversarial attack adapter.

dummy_attack(...) is the numpy-only placeholder (kept as the default and as
the fallback target for AttackAdapter below).

AttackAdapter wraps the real attack path: Model01Wrapper from
external/adversarial-rf/util/adv_attack.py plus the third-party torchattacks
library, mirroring the construction pattern in
external/adversarial-rf/util/multi_attack_eval.py.

A real gradient-based attack additionally needs a *real* (differentiable)
AWN model -- if AWNModelAdapter fell back to the numpy dummy (e.g. because
torch isn't installed), there is nothing to backprop through, so this
adapter also falls back in that case regardless of whether torchattacks
itself is importable.

This module never modifies external/AWN or external/adversarial-rf; it only
reads from the latter (adds its path to sys.path for the duration of the
import attempt).

Supported attack names: none, fgsm, pgd, cw (original, backward-compatible
set -- every formal experiment in docs/formal_experiment_plan.md phases 0-4
depends on these three's exact existing default parameter values, which are
UNCHANGED below), plus the extended set bim, mifgsm, difgsm, vmifgsm, vnifgsm,
rfgsm, tpgd, deepfool, fab, square, apgd, apgdt, autoattack, ead (=
torchattacks.EADL1, see _ATTACK_CLASS_MAP). Every constructor kwarg name and
default below was read directly from the INSTALLED torchattacks==3.5.1
package via inspect.signature(), not assumed from memory or from
external/adversarial-rf's own (sometimes older-version-targeting) call
sites -- see docs/ATTACK_NAME_MAPPING.md for the full per-attack
parameter/targeted-mode/input-constraint table and the introspection
transcript it was built from.

x_clean is only unit-average-power normalized (src/sensing/normalize.py), not
clamped to [-1,1] -- roughly 12% of samples fall outside that range in
practice. A fixed (x+1)/2 mapping into torchattacks' assumed [0,1] domain
would therefore silently clip those samples via torchattacks' own
torch.clamp(..., 0, 1) before any attack-specific perturbation is even
applied, contaminating clean-vs-attacked diffs with clipping artifacts. This
adapter uses the existing per-segment min-max mapping already provided by
external/adversarial-rf/util/adv_attack.py (iq_to_ta_input_minmax /
ta_output_to_iq_minmax / Model01Wrapper.set_minmax) instead of the fixed-range
iq_to_ta_input / ta_output_to_iq, so every sample round-trips losslessly
through the [0,1] domain regardless of its original magnitude. This mapping
is shared by ALL attacks below (not just fgsm/pgd/cw) -- every torchattacks
class ultimately calls the wrapped model's forward() on whatever tensor it
is given, and the mapping/wrapper boundary is identical for all of them.

This checkpoint's raw logits are large enough (top1-top2 margins in the
hundreds) that float32 softmax saturates exactly, making CrossEntropyLoss's
gradient exactly zero regardless of eps. TemperatureLogitsWrapper below
divides logits by a positive temperature T *only* inside the attack's own
loss computation (attack_logits = logits / T) to de-saturate that gradient;
it is never used for clean/attacked/defended AWN inference anywhere else.
"""

from __future__ import annotations

import contextlib
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from src.adapters.iq_difgsm import IQDIFGSM
from src.utils.config import (
    require_nonneg_finite_float,
    require_positive_finite_float,
    require_positive_int,
)

_ADVERSARIAL_RF_ROOT = Path(__file__).resolve().parents[2] / "external" / "adversarial-rf"
_REAL_ATTACK_SOURCE = "external/adversarial-rf/util/adv_attack.py:Model01Wrapper + torchattacks"

_NO_OP_ATTACKS = {"", "none"}

# AWN's real class count (external/adversarial-rf/models/model.py:AWN,
# num_classes=11 in src/adapters/awn_adapter.py:_AWN_2016_10A_CFG) -- FAB/
# APGDT/AutoAttack default to torchattacks' own n_classes=10 (a CIFAR-10
# convention) if not told otherwise, which would be silently wrong for this
# 11-class problem. Used as the default (not hardcoded-forced) below --
# still overridable via an explicit n_classes in attack_params, e.g. for a
# deliberate mismatch test.
_AWN_N_CLASSES = 11

# Every constructor kwarg name below, per attack, is verified via
# inspect.signature(torchattacks.<Class>.__init__) against the INSTALLED
# torchattacks==3.5.1 -- see docs/ATTACK_NAME_MAPPING.md for the raw
# introspection transcript. "eps" is included only for attacks whose real
# signature has it (deepfool/cw/ead do not).
_ATTACK_ACCEPTED_PARAMS: Dict[str, set] = {
    "fgsm": {"eps"},
    "bim": {"eps", "alpha", "steps"},
    "pgd": {"eps", "alpha", "steps", "random_start"},
    "mifgsm": {"eps", "alpha", "steps", "decay"},
    # difgsm uses the IQ-native src/adapters/iq_difgsm.py:IQDIFGSM, not
    # torchattacks.DIFGSM (see _ATTACK_CLASS_MAP and docs/ATTACK_NAME_MAPPING.md
    # for why) -- "seed" is IQDIFGSM-only (no torchattacks attack accepts it
    # as a constructor kwarg; reuses the same CLI flag/config field --attack-
    # internal-seed already defined for fab/square/apgd/apgdt/autoattack).
    "difgsm": {"eps", "alpha", "steps", "decay", "resize_rate", "diversity_prob", "random_start", "seed"},
    "vmifgsm": {"eps", "alpha", "steps", "decay", "N", "beta"},
    "vnifgsm": {"eps", "alpha", "steps", "decay", "N", "beta"},
    "rfgsm": {"eps", "alpha", "steps"},
    "tpgd": {"eps", "alpha", "steps"},
    "cw": {"c", "kappa", "steps", "lr"},
    "deepfool": {"steps", "overshoot"},
    "fab": {"norm", "eps", "steps", "n_restarts", "alpha_max", "eta", "beta", "seed", "multi_targeted", "n_classes"},
    "square": {"norm", "eps", "n_queries", "n_restarts", "p_init", "loss", "resc_schedule", "seed"},
    "apgd": {"norm", "eps", "steps", "n_restarts", "seed", "loss", "eot_iter", "rho"},
    "apgdt": {"norm", "eps", "steps", "n_restarts", "seed", "eot_iter", "rho", "n_classes"},
    "autoattack": {"norm", "eps", "version", "n_classes", "seed"},
    "ead": {"kappa", "lr", "binary_search_steps", "max_iterations", "abort_early", "initial_const", "beta"},
}
_SUPPORTED_ATTACKS = {"none"} | set(_ATTACK_ACCEPTED_PARAMS)

# forward(images, labels) -- confirmed via inspect.getsource() on
# every class's .forward(): every attack except tpgd requires real labels
# (this adapter always passes the model's OWN clean prediction, y_pred, as
# an untargeted "move away from this" label -- the same convention the
# pre-existing fgsm/pgd/cw branches already used). tpgd's forward signature
# is (images, labels=None) and never references labels internally (pure
# KL-divergence between clean and perturbed output distributions) -- passing
# y_pred to it is harmless (accepted positionally, then ignored), so no
# special-casing is needed at the call site.
_ATTACK_NEEDS_LABELS = {name: (name != "tpgd") for name in _SUPPORTED_ATTACKS if name != "none"}

# Empirically verified via atk.supported_mode on a constructed
# instance of each class (torchattacks==3.5.1) -- not assumed from
# documentation. 'targeted' present means .set_mode_targeted_by_label()
# etc. work; this adapter only ever uses 'default' (untargeted) mode
# (matches every formal experiment's convention) -- this table
# is for docs/ATTACK_NAME_MAPPING.md's record, not exercised by targeted
# calls here.
_ATTACK_TARGETED_SUPPORT: Dict[str, list] = {
    "fgsm": ["default", "targeted"], "bim": ["default", "targeted"], "pgd": ["default", "targeted"],
    "mifgsm": ["default", "targeted"],
    # difgsm: IQDIFGSM (src/adapters/iq_difgsm.py, IQ-native reimplementation,
    # NOT torchattacks.DIFGSM -- see docs/ATTACK_NAME_MAPPING.md) only
    # implements untargeted mode; no set_mode_targeted_* method exists on it.
    "difgsm": ["default"],
    "vmifgsm": ["default", "targeted"],
    "vnifgsm": ["default", "targeted"], "rfgsm": ["default", "targeted"], "tpgd": ["default"],
    "cw": ["default", "targeted"], "deepfool": ["default"], "fab": ["default", "targeted"],
    "square": ["default", "targeted"], "apgd": ["default"], "apgdt": ["default (inherently targeted internally)"],
    "autoattack": ["default"], "ead": ["default", "targeted"],
}

_Model01Wrapper = None
_iq_to_ta_input_minmax = None
_ta_output_to_iq_minmax = None
_torchattacks = None
_nn = None
_import_error: Exception | None = None

try:
    _path_str = str(_ADVERSARIAL_RF_ROOT)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)
    from util.adv_attack import Model01Wrapper as _Model01Wrapper  # type: ignore
    from util.adv_attack import iq_to_ta_input_minmax as _iq_to_ta_input_minmax  # type: ignore
    from util.adv_attack import ta_output_to_iq_minmax as _ta_output_to_iq_minmax  # type: ignore
    import torchattacks as _torchattacks  # type: ignore
    import torch.nn as _nn  # type: ignore
except Exception as exc:  # noqa: BLE001 - torch/torchattacks missing, or any other import-time failure
    _import_error = exc

# ---------------------------------------------------------------------------
# iq_stress_v2 candidates (M1 / M2-PGD / M1M2) -- ADDITIVE registration.
#
# These names are deliberately kept OUT of _SUPPORTED_ATTACKS: that set is
# imported and iterated by experiments/run_attack_compatibility_smoke.py and
# documents the original 17-attack torchattacks surface, whose behaviour and
# meta schema this block does not touch. _validate_attack_name() accepts the
# union of both sets; apply() dispatches these three to
# _apply_iq_stress_v2() BEFORE any of the existing code runs, so no existing
# attack can reach a new branch and no new attack can reach an existing one.
#
# Unlike every attack above, these run in the RAW IQ domain: they call the AWN
# model directly instead of going through Model01Wrapper's [0,1] image-style
# bridge, because minimum-EVM search and the communication-structure
# projections are only meaningful in raw IQ units. Consequences, both recorded
# in the returned meta:
#   * they need only torch + the real AWN module, NOT torchattacks and NOT
#     external/adversarial-rf -- self.awn_model is enough;
#   * "m2-pgd" is a raw-domain L-inf PGD, so its eps is in RAW IQ units and is
#     NOT comparable with the existing "pgd" profile's eps, which lives in the
#     per-sample min-max [0,1] domain (eps_raw ~ eps_01 * (amax - amin)). It
#     exists as the pure-projection control group for m1m2, not as a
#     replacement for "pgd".
# What AttackAdapter(eval_pipeline_v2=True) changes about the EXISTING attacks,
# and why each change cannot move a single bit. Asserted by
# iq_stress_v2/smoke_v2_bitsafe.py (max_diff == 0.0 against V1, per attack).
#
#   1. torch.no_grad() around input conversion, the min-max mapping, the
#      normalized min/max readout and the clean prediction. x comes from numpy
#      and never requires grad, so no graph was ever recorded for this region;
#      no_grad only skips bookkeeping. The attack itself runs OUTSIDE this
#      scope, with grad enabled exactly as in V1.
#   2. One fused device->host transfer for the normalized min/max
#      (torch.stack((min, max)).tolist()) instead of two .item() calls. min and
#      max are exact reductions; stacking two 0-d results cannot change them.
#   3. Cached parameter/submodule lists and a cached TemperatureLogitsWrapper
#      per temperature, so a repeated call stops re-walking named_modules() and
#      re-registering a fresh nn.Module (the profiler's 4170-26550
#      __setattr__/named_modules calls per 30 attacks, see
#      docs/research/PERFORMANCE_AND_LATENCY_ANALYSIS_ZH_TW.md section (8)).
#      Same objects, same order, same arithmetic. .eval() is skipped only when
#      every submodule is already in eval mode, i.e. when the call would be a
#      no-op on the state.
#   4. pin_memory() + non_blocking=True for the host->device copy on CUDA only.
#      Identical bytes, identical dtype, identical preprocessing order; the
#      pinned staging tensor is kept alive for the whole call.
#   5. The diagnostics pass uses x_ta.detach() instead of
#      x_ta.clone().detach(): .detach() already returns a new tensor and
#      requires_grad_ is set on that new tensor, so x_ta's own flags are
#      untouched and the forward sees the same values.
#
# Deliberately NOT done, because the brief forbids it or it cannot be proven
# bit-safe: no MKLDNN/TF32 change, no fp16/bf16, no change to any cross-sample
# batch reduction order, no freeze mechanism that would alter a sub-batch
# compute path, and no caching of the torchattacks object itself (its
# constructor stores per-call state such as eps/alpha and several attacks keep
# internal buffers across calls).
_V2_BITSAFE_NOTES = "see _V2_BITSAFE_NOTES in src/adapters/attack_adapter.py"

_IQ_STRESS_V2_ROOT = Path(__file__).resolve().parents[2] / "iq_stress_v2"
IQ_STRESS_V2_ATTACKS = ("m1", "m2-pgd", "m1m2")
_IQ_STRESS_V2_SOURCE = "iq_stress_v2/anytime_search.py:budgeted_search + signal_projection.py:SignalProjection"

_budgeted_search = None
_logit_margin_loss = None
_BudgetedSearchRecords = None
_evm_ratio = None
_v2_as_logits = None
_SignalProjection = None
_iq_stress_v2_import_error: Exception | None = None

try:
    _v2_path_str = str(_IQ_STRESS_V2_ROOT)
    if _v2_path_str not in sys.path:
        sys.path.append(_v2_path_str)  # append, never insert: must not shadow stdlib/site-packages
    from anytime_search import budgeted_search as _budgeted_search  # type: ignore
    from anytime_search import logit_margin_loss as _logit_margin_loss  # type: ignore
    from anytime_search import BudgetedSearchRecords as _BudgetedSearchRecords  # type: ignore
    from anytime_search import evm_ratio as _evm_ratio  # type: ignore
    from anytime_search import _as_logits as _v2_as_logits  # type: ignore
    from signal_projection import SignalProjection as _SignalProjection  # type: ignore
except Exception as exc:  # noqa: BLE001 - torch missing, or iq_stress_v2 absent
    _iq_stress_v2_import_error = exc

# Search knobs (m1/m1m2) + PGD knobs (m2-pgd) + projection knobs (m2-pgd/m1m2).
# pgd_steps/pgd_alpha mirror this repo's own PGD configuration (alpha = eps/4,
# steps = 10, see _build_torchattacks) so the control group is configured like
# the pgd everyone already ran.
_IQ_STRESS_V2_SEARCH_PARAMS = {
    "max_nfe", "max_ms", "max_iters", "alpha0", "decay", "norm", "grow", "shrink", "settle",
    "alpha_min", "alpha_max", "stop_alpha", "improve_tol", "refine_evm", "eps_evm", "clamp",
}
_IQ_STRESS_V2_PGD_PARAMS = {"pgd_steps", "pgd_alpha"}
_IQ_STRESS_V2_PROJ_PARAMS = {
    "band", "band_k", "band_beta", "band_channel_mode", "symbol", "symbol_length",
    "constant_modulus", "cm_eps", "cm_min_mag_ratio", "modulation", "proj_order",
    "proj_cycles", "proj_tol", "pin_band_k",
}
_IQ_STRESS_V2_ACCEPTED_PARAMS: Dict[str, set] = {
    "m1": set(_IQ_STRESS_V2_SEARCH_PARAMS),
    "m2-pgd": _IQ_STRESS_V2_PGD_PARAMS | _IQ_STRESS_V2_PROJ_PARAMS,
    "m1m2": _IQ_STRESS_V2_SEARCH_PARAMS | _IQ_STRESS_V2_PROJ_PARAMS,
}
_IQ_STRESS_V2_SEARCH_DEFAULTS: Dict[str, object] = {"max_nfe": 50}
_IQ_STRESS_V2_PROJ_DEFAULTS: Dict[str, object] = {
    "band": True, "band_beta": 0.9, "band_channel_mode": "complex",
    "symbol": False, "constant_modulus": False, "proj_cycles": 1,
}
_IQ_STRESS_V2_PGD_DEFAULTS: Dict[str, object] = {"pgd_steps": 10, "pgd_alpha": None}

_ATTACK_CLASS_MAP: Dict[str, object] = {}
if _torchattacks is not None:
    _ATTACK_CLASS_MAP = {
        "fgsm": _torchattacks.FGSM, "bim": _torchattacks.BIM, "pgd": _torchattacks.PGD,
        "mifgsm": _torchattacks.MIFGSM, "difgsm": IQDIFGSM, "vmifgsm": _torchattacks.VMIFGSM,
        "vnifgsm": _torchattacks.VNIFGSM, "rfgsm": _torchattacks.RFGSM, "tpgd": _torchattacks.TPGD,
        "cw": _torchattacks.CW, "deepfool": _torchattacks.DeepFool, "fab": _torchattacks.FAB,
        "square": _torchattacks.Square, "apgd": _torchattacks.APGD, "apgdt": _torchattacks.APGDT,
        "autoattack": _torchattacks.AutoAttack,
        "ead": _torchattacks.EADL1,  # this repo's "ead" name aliases EADL1 (the old project's adv_train.py
                                      # treats 'eadl1'/'eaden' as two separate names; EADEN is reachable
                                      # here via attack_params={"_ead_variant": "eaden"}, see _build_torchattacks).
    }


if _nn is not None:
    class TemperatureLogitsWrapper(_nn.Module):
        """
        Divides the wrapped model's logits by a fixed positive temperature.

        Used ONLY inside AttackAdapter.apply()'s internal attack-loss
        computation (constructing the torchattacks attack object) -- never
        for clean/attacked/defended AWN inference, which always calls
        self.wrapped_model / the real AWN model directly. Does not copy the
        wrapped model, does not detach, does not use no_grad -- the gradient
        graph flows through this wrapper exactly as it would through
        self.wrapped_model directly, just scaled by 1/temperature.
        """

        def __init__(self, wrapped_model, temperature: float) -> None:
            super().__init__()
            require_positive_finite_float("attack_temperature", temperature)
            self.wrapped_model = wrapped_model
            self.temperature = temperature

        def forward(self, x):
            return self.wrapped_model(x) / self.temperature
else:
    TemperatureLogitsWrapper = None  # torch unavailable -- apply() falls back to dummy_attack before this is ever used


# Optional backend-toggle path retained for historical compatibility. It reproduces an exploratory
# latency measurement on Raspberry Pi 5 / torch 2.14.0+cpu (docs/research/
# PERFORMANCE_AND_LATENCY_ANALYSIS_ZH_TW.md section 17) in which oneDNN was disabled around the
# PGD/BIM attack call at B=1. That measurement is not an attack-acceleration method and does not
# generalise to other platforms; formal attack evaluations use the default path. Never applied to
# batches (at B=32 the same switch made the forward >4x slower). Opt-in via
# AttackAdapter(b1_pgd_bim_mkldnn_off=True); default False.
_B1_MKLDNN_OFF_ATTACKS = frozenset({"pgd", "bim"})

# Extended optional backend-toggle set, retained for historical compatibility with the exploratory
# Raspberry Pi 5 backend-toggle latency measurement (results/attack_b1_accel_full_20261004_100032,
# experiments/benchmark_attack_b1_acceleration_full_pi5.py, intra 4 / interop 1, 88-sample formal subset;
# fab and autoattack from the targeted rerun of the same benchmark). An attack was listed when that
# measurement recorded 0 SEMANTIC_DIFFERENT / 0 INVALID / 0 exceptions and the benchmark ON path was
# bit-identical to apply() on 88/88; fgsm and deepfool (2/88 deterministic SEMANTIC_DIFFERENT) are not
# listed. Not an attack-acceleration method; formal attack evaluations use the default path.
# Opt-in via AttackAdapter(b1_mkldnn_off_extended=True); default False.
_B1_MKLDNN_OFF_EXTENDED_ATTACKS = frozenset({
    "mifgsm", "difgsm", "vmifgsm", "vnifgsm", "rfgsm", "tpgd", "cw", "fab", "square", "apgd", "apgdt",
    "autoattack", "ead"})


@contextlib.contextmanager
def mkldnn_disabled_scope(torch_module):
    """Disable oneDNN (mkldnn) for the enclosed block only; restore the previous state in
    `finally` (also on exceptions) and verify the restoration."""
    get_enabled = torch_module._C._get_mkldnn_enabled
    set_enabled = torch_module._C._set_mkldnn_enabled
    previous = bool(get_enabled())
    set_enabled(False)
    try:
        yield
    finally:
        set_enabled(previous)
        if bool(get_enabled()) != previous:
            raise RuntimeError("mkldnn state was not restored after the scoped attack call")


def _validate_attack_name(attack: str) -> str:
    attack_name = (attack or "none").lower()
    if attack_name not in _SUPPORTED_ATTACKS and attack_name not in IQ_STRESS_V2_ATTACKS:
        raise ValueError(
            f"Unsupported attack '{attack_name}' (supported: "
            f"{sorted(_SUPPORTED_ATTACKS)}; iq_stress_v2 candidates: {sorted(IQ_STRESS_V2_ATTACKS)})"
        )
    return attack_name


def dummy_attack(x: np.ndarray, attack: str, epsilon: float = 0.02, seed: Optional[int] = 0) -> np.ndarray:
    """
    Apply a deterministic sign-noise perturbation as a stand-in for a real
    gradient-based attack. The perturbation itself is identical regardless
    of which supported attack name was requested (the name only affects
    logging/eps in this placeholder, never a real attack-specific algorithm).
    """
    attack_name = _validate_attack_name(attack)
    if attack_name in _NO_OP_ATTACKS:
        print("[PLACEHOLDER] dummy_attack: attack='none' -> no-op")
        return x

    rng = np.random.default_rng(seed)
    perturbation = (epsilon * rng.choice([-1.0, 1.0], size=x.shape)).astype(np.float32)
    x_adv = (x + perturbation).astype(np.float32)
    print(f"[PLACEHOLDER] dummy_attack: attack='{attack_name}' eps={epsilon} -> perturbed {x_adv.shape}")
    return x_adv


def _build_torchattacks(
    attack_name: str, wrapped_model, eps: float,
    cw_c: float = 1.0, cw_steps: int = 20, cw_lr: float = 0.01,
    attack_params: Optional[Dict[str, object]] = None,
):
    """
    fgsm/pgd/cw: EXACT pre-existing hardcoded defaults, unchanged, so every
    earlier formal experiment's behavior is bit-for-bit reproduced when
    attack_params is None/empty (pgd: alpha=eps/4, steps=10; cw: c/steps/lr
    from cw_c/cw_steps/cw_lr) -- attack_params may still override individual
    values for these three (e.g. an explicit {"steps": 20} for pgd), but an
    omitted attack_params changes nothing about their behavior.

    All other attacks (bim, mifgsm, difgsm, vmifgsm, vnifgsm, rfgsm, tpgd,
    deepfool, fab, square, apgd, apgdt, autoattack, ead): generic dispatch
    via _ATTACK_ACCEPTED_PARAMS -- only keys that class's real constructor
    accepts are passed; a key absent from attack_params (or explicitly None)
    is simply never passed, letting torchattacks' OWN installed default
    apply (verified via inspect.signature, not duplicated/
    hardcoded here, so it can never drift from the installed version).
    fab/apgdt/autoattack default n_classes to _AWN_N_CLASSES (11) unless
    attack_params explicitly overrides it -- torchattacks' own default of 10
    is a CIFAR-10 convention and would be silently wrong for this 11-class
    problem.
    """
    params = dict(attack_params or {})
    ead_variant = params.pop("_ead_variant", "eadl1")

    if attack_name == "fgsm":
        return _torchattacks.FGSM(wrapped_model, eps=params.get("eps", eps))
    if attack_name == "pgd":
        return _torchattacks.PGD(
            wrapped_model, eps=params.get("eps", eps),
            alpha=params.get("alpha", eps / 4), steps=params.get("steps", 10),
            **({"random_start": params["random_start"]} if params.get("random_start") is not None else {}),
        )
    if attack_name == "cw":
        return _torchattacks.CW(
            wrapped_model, c=params.get("c", cw_c), kappa=params.get("kappa", 0),
            steps=params.get("steps", cw_steps), lr=params.get("lr", cw_lr),
        )

    if attack_name not in _ATTACK_CLASS_MAP:
        raise ValueError(f"No real-attack builder for '{attack_name}'")

    accepted = _ATTACK_ACCEPTED_PARAMS[attack_name]
    kwargs = {}
    if "eps" in accepted:
        kwargs["eps"] = params.get("eps", eps)
    for key, value in params.items():
        if key in accepted and key != "eps" and value is not None:
            kwargs[key] = value
    if attack_name in ("fab", "apgdt", "autoattack") and "n_classes" not in kwargs:
        kwargs["n_classes"] = _AWN_N_CLASSES

    cls = _torchattacks.EADEN if (attack_name == "ead" and ead_variant == "eaden") else _ATTACK_CLASS_MAP[attack_name]
    return cls(wrapped_model, **kwargs)


def _pgd_raw_with_projection(
    x_t, model, margin_fn, *, eps: float, alpha: float, steps: int,
    proj_fn=None, sync_cuda: bool = True,
):
    """
    Standard L-inf PGD in the RAW IQ domain, with an optional projection applied
    after each update -- the "m2-pgd" control group.

    Deliberately NOT torchattacks.PGD: that one runs inside Model01Wrapper's
    [0,1] min-max bridge and offers no per-step hook, so a projection could not
    be inserted between its update and the next forward. Reimplemented here so
    that m2-pgd and m1m2 differ ONLY in the search (fixed-step PGD vs budgeted
    anytime search) and share the model-call convention, the raw domain, the
    success criterion and the per-sample record schema.

    Consequences, recorded in the returned meta: `eps`/`alpha` are RAW IQ units
    and are not comparable with the existing "pgd" profile's [0,1]-domain eps;
    the number of model evaluations is fixed at `steps` gradient passes plus the
    clean forward plus one final scoring forward, with no early exit.

    Returns (best_delta, BudgetedSearchRecords) -- the same object the budgeted
    search returns, so every downstream consumer sees one schema.
    """
    import torch

    n = int(x_t.shape[0])
    device, dtype = x_t.device, x_t.dtype
    x_t = x_t.detach()

    def _sync() -> None:
        if sync_cuda and x_t.is_cuda:
            torch.cuda.synchronize(device)

    was_training = bool(getattr(model, "training", False))
    params = list(model.parameters()) if hasattr(model, "parameters") else []
    orig_requires_grad = [bool(p.requires_grad) for p in params]

    t_start = time.perf_counter()
    try:
        if hasattr(model, "eval"):
            model.eval()
        for prm in params:
            prm.requires_grad_(False)

        delta = torch.zeros_like(x_t)
        best_delta = torch.zeros_like(x_t)
        best_evm = torch.full((n,), float("inf"), dtype=torch.float64, device=device)
        nfe_used = torch.zeros(n, dtype=torch.int64, device=device)
        wall_ms = torch.zeros(n, dtype=torch.float64, device=device)
        flip_nfe = torch.full((n,), -1, dtype=torch.int64, device=device)
        flip_ms = torch.full((n,), float("nan"), dtype=torch.float64, device=device)
        flipped = torch.zeros(n, dtype=torch.bool, device=device)
        last_loss = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        rows = torch.arange(n, device=device)

        # clean prediction = this project's untargeted reference label, charged
        # as 1 NFE per sample exactly as budgeted_search charges it
        _sync()
        t_iter = time.perf_counter()
        with torch.no_grad():
            y_ref = _v2_as_logits(model(x_t)).argmax(dim=1).detach()
        _sync()
        nfe_used += 1
        wall_ms += (time.perf_counter() - t_iter) * 1000.0

        def _score(logits, loss_vec) -> None:
            """Record success / first flip / minimum-EVM delta for the CURRENT delta."""
            nonlocal best_delta, flipped
            succ = logits.argmax(dim=1) != y_ref
            newly = succ & ~flipped
            if bool(newly.any()):
                j = rows[newly]
                flip_nfe[j] = nfe_used.index_select(0, j)
                flip_ms[j] = wall_ms.index_select(0, j)
            flipped = flipped | succ
            evm = _evm_ratio(delta, x_t)
            better = succ & (evm < best_evm)
            if bool(better.any()):
                j = rows[better]
                best_delta[j] = delta.index_select(0, j)
                best_evm[j] = evm[better]
            if loss_vec is not None:
                last_loss.copy_(loss_vec.detach().to(torch.float32))

        with torch.enable_grad():
            for _ in range(int(steps)):
                _sync()
                t_iter = time.perf_counter()
                inp = (x_t + delta).detach().requires_grad_(True)
                logits = _v2_as_logits(model(inp))
                loss = margin_fn(logits, y_ref)
                (grad,) = torch.autograd.grad(loss.sum(), inp)
                _sync()
                iter_ms = (time.perf_counter() - t_iter) * 1000.0
                nfe_used += 1
                wall_ms += iter_ms
                _score(logits.detach(), loss.detach())

                # the standard PGD step (descent on the margin), then the projection
                delta = (delta - float(alpha) * grad.detach().sign()).clamp(
                    min=-float(eps), max=float(eps)
                )
                if proj_fn is not None:
                    projected = proj_fn(delta, x_t, rows)
                    if projected.shape != delta.shape or projected.dtype != delta.dtype:
                        raise ValueError(
                            f"projection must preserve shape/dtype: got {tuple(projected.shape)}/"
                            f"{projected.dtype} for {tuple(delta.shape)}/{delta.dtype}"
                        )
                    delta = projected.detach()

        # score the final update too, so the last step is never unmeasured
        _sync()
        t_iter = time.perf_counter()
        with torch.no_grad():
            logits = _v2_as_logits(model(x_t + delta))
            loss = margin_fn(logits, y_ref)
        _sync()
        nfe_used += 1
        wall_ms += (time.perf_counter() - t_iter) * 1000.0
        _score(logits, loss)

        never = ~flipped
        if bool(never.any()):
            j = rows[never]
            best_delta[j] = delta.index_select(0, j)
            best_evm[j] = _evm_ratio(delta.index_select(0, j), x_t.index_select(0, j))

        _sync()
        batch_wall_ms = (time.perf_counter() - t_start) * 1000.0
        records = _BudgetedSearchRecords(
            nfe_used=nfe_used, wall_ms=wall_ms, flip_nfe=flip_nfe, flip_ms=flip_ms,
            evm_raw=best_evm, flipped=flipped,
            alpha=torch.full((n,), float(alpha), dtype=dtype, device=device),
            loss=last_loss, stop_reason=["pgd_steps"] * n,
            meta={
                "module": "attack_adapter._pgd_raw_with_projection",
                "version": "M2-PGD/iq_stress_v2",
                "iters": int(steps),
                "batch_wall_ms": batch_wall_ms,
                "nfe_total": int(nfe_used.sum().item()),
                "clean_forward_nfe": 1,
                "n": n,
                "n_flipped": int(flipped.sum().item()),
                "candidate": "M2-PGD",
                "eps_domain": "raw_iq",
                "params": {"eps": float(eps), "alpha": float(alpha), "steps": int(steps)},
            },
        )
        return best_delta, records
    finally:
        for prm, rg in zip(params, orig_requires_grad):
            prm.requires_grad_(rg)
        if was_training and hasattr(model, "train"):
            model.train()


class AttackAdapter:
    """
    Uniform attack interface: apply(x, attack, eps) -> (x_adv, meta).

    Falls back to dummy_attack when torch/torchattacks aren't both
    importable, when no real (differentiable) AWN model is supplied, or on
    any runtime failure while constructing/running the real attack. Never
    reports a fallback as a success -- attack_status/attack_backend in the
    returned meta always reflect what actually ran.
    """

    def __init__(self, awn_model=None, device: str = "cpu", b1_pgd_bim_mkldnn_off: bool = False,
                 b1_mkldnn_off_extended: bool = False, eval_pipeline_v2: bool = False) -> None:
        """awn_model: the real torch nn.Module from AWNModelAdapter, or None if it's running dummy.

        eval_pipeline_v2: opt-in bit-safe execution path for the EXISTING attacks
        (default False = the unchanged V1 path). It only removes work that cannot
        change a number -- see _V2_BITSAFE_NOTES and iq_stress_v2/smoke_v2_bitsafe.py,
        which asserts max_diff == 0.0 between the two. Construct two adapters, one
        per setting, to interleave V1/V2 benchmarks inside a single run.

        b1_pgd_bim_mkldnn_off: optional backend-toggle path retained for historical compatibility
        (default False = PyTorch default backend path). When
        True, apply() disables mkldnn ONLY around atk(x, y) and ONLY for pgd/bim with N == 1; clean
        prediction, pre/post-processing, diagnostics, other attacks and N > 1 are unaffected.

        b1_mkldnn_off_extended: independent opt-in (default False) with the same scope, for the
        attacks in _B1_MKLDNN_OFF_EXTENDED_ATTACKS only. It never affects pgd/bim, which stay governed
        by b1_pgd_bim_mkldnn_off alone.
        """
        self.b1_pgd_bim_mkldnn_off = bool(b1_pgd_bim_mkldnn_off)
        self.b1_mkldnn_off_extended = bool(b1_mkldnn_off_extended)
        self.device = device
        # The raw AWN module, kept so the iq_stress_v2 candidates can call it
        # directly. Assigned BEFORE the early returns below, so m1/m2-pgd/m1m2
        # stay available even when torchattacks or Model01Wrapper is missing --
        # they need neither.
        self.awn_model = awn_model
        self.eval_pipeline_v2 = bool(eval_pipeline_v2)
        self._v2_tlw_cache: Dict[float, object] = {}   # temperature -> TemperatureLogitsWrapper
        self._v2_params_cache = None                   # cached parameter list (V2 only)
        self._v2_modules_cache = None                  # cached submodule list (V2 only)
        self.wrapped_model = None
        self.backend_name = "dummy_attack"
        self.status = "fallback"
        self.notes = ""

        if _torchattacks is None or _Model01Wrapper is None:
            self.notes = (
                f"Real attack import failed ({type(_import_error).__name__}: {_import_error}); "
                f"falling back to dummy_attack. {_REAL_ATTACK_SOURCE} requires torch and the "
                "third-party torchattacks package, and at least one of them could not be imported in the current environment "
                "-- see docs/integration_plan.md."
            )
            return

        if awn_model is None:
            self.notes = (
                "Real AWN model unavailable (AWNModelAdapter fell back to the numpy dummy), so "
                "there is no differentiable model to attack; falling back to dummy_attack."
            )
            return

        try:
            self.wrapped_model = _Model01Wrapper(awn_model).to(device)
            self.backend_name = _REAL_ATTACK_SOURCE
            self.status = "ok"
            self.notes = f"Loaded real attack path via {_REAL_ATTACK_SOURCE}"
        except Exception as exc:  # noqa: BLE001
            self.wrapped_model = None
            self.backend_name = "dummy_attack"
            self.status = "fallback"
            self.notes = f"Model01Wrapper construction failed ({type(exc).__name__}: {exc}); using dummy fallback."

    def _b1_mkldnn_off_rule(self, attack_name: str, batch_size: int) -> Optional[str]:
        """Which opt-in rule disables mkldnn for this call: 'pgd_bim', 'extended' or None."""
        if batch_size != 1:
            return None
        if self.b1_pgd_bim_mkldnn_off and attack_name in _B1_MKLDNN_OFF_ATTACKS:
            return "pgd_bim"
        if self.b1_mkldnn_off_extended and attack_name in _B1_MKLDNN_OFF_EXTENDED_ATTACKS:
            return "extended"
        return None

    def _b1_mkldnn_off_applies(self, attack_name: str, batch_size: int) -> bool:
        return self._b1_mkldnn_off_rule(attack_name, batch_size) is not None

    # ---- V2 bit-safe helpers (used only when eval_pipeline_v2=True) ----------
    def _v2_param_list(self) -> list:
        """Cached parameter list: same objects, same order, walked once."""
        if self._v2_params_cache is None:
            self._v2_params_cache = list(self.wrapped_model.parameters())
        return self._v2_params_cache

    def _v2_needs_eval(self) -> bool:
        """True iff some submodule is still in train mode, i.e. .eval() would really change state."""
        if self._v2_modules_cache is None:
            self._v2_modules_cache = list(self.wrapped_model.modules())
        return any(m.training for m in self._v2_modules_cache)

    def _v2_temperature_wrapper(self, temperature: float):
        """One TemperatureLogitsWrapper per temperature, reused across calls."""
        key = float(temperature)
        wrapper = self._v2_tlw_cache.get(key)
        if wrapper is None:
            wrapper = TemperatureLogitsWrapper(self.wrapped_model, key)
            self._v2_tlw_cache[key] = wrapper
        return wrapper

    def _build_v2_projection(self, params: Dict[str, object]) -> Tuple[object, Dict[str, object]]:
        """Build the SignalProjection for m2-pgd / m1m2 and a JSON-safe echo of it."""
        cfg: Dict[str, object] = dict(_IQ_STRESS_V2_PROJ_DEFAULTS)
        for key in _IQ_STRESS_V2_PROJ_PARAMS:
            if key in params and params[key] is not None:
                cfg[key] = params[key]
        if cfg.get("band_k") is not None:
            cfg.pop("band_beta", None)  # mutually exclusive (band_k also holds the pin buffer)

        kwargs: Dict[str, object] = {}
        for key in ("band", "band_k", "band_beta", "band_channel_mode", "symbol", "symbol_length",
                    "constant_modulus", "cm_eps", "cm_min_mag_ratio", "modulation", "pin_band_k"):
            if key in cfg:
                kwargs[key] = cfg[key]
        if "proj_order" in cfg:
            kwargs["order"] = tuple(cfg["proj_order"])
        if "proj_cycles" in cfg:
            kwargs["n_cycles"] = int(cfg["proj_cycles"])
        if "proj_tol" in cfg:
            kwargs["tol"] = cfg["proj_tol"]

        op = _SignalProjection(**kwargs)
        proj_config = {
            key: (list(value) if isinstance(value, tuple) else value)
            for key, value in kwargs.items()
            if not hasattr(value, "shape")
        }
        if hasattr(kwargs.get("band_k"), "shape"):
            proj_config["band_k"] = "per-sample tensor (see meta['band_k'])"
        return op, proj_config

    def _apply_iq_stress_v2(
        self,
        x: np.ndarray,
        attack_name: str,
        *,
        eps: float,
        temperature: float,
        seed: Optional[int],
        attack_params: Optional[Dict[str, object]],
        attack_input_min: float,
        attack_input_max: float,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """
        m1 / m2-pgd / m1m2 -- the iq_stress_v2 candidates.

        Returns the SAME meta keys the existing attacks return (so every current
        consumer keeps working, with None where a key does not apply) PLUS the
        per-sample record arrays, all numpy:
            nfe_used     int64 [N]   model evaluations charged to the sample
            wall_ms      float64 [N] wall time while the sample was still active
            flip_nfe     int64 [N]   nfe_used at first success, -1 if never
            flip_ms      float64 [N] wall_ms at first success, NaN if never
            evm_raw      float64 [N] raw-domain EVM of the returned perturbation
            flipped      bool [N]    reached the target at least once
            alpha, loss, stop_reason, plus proj_config / band_k /
            energy_retained for the projected candidates.

        eps semantics, recorded in meta["attack_eps_semantics"]: m2-pgd uses eps
        as its RAW-domain L-inf radius; m1/m1m2 do NOT use eps at all (a
        minimum-EVM search is unconstrained by design) unless attack_params
        carries an explicit eps_evm. Never read an m1 result as "eps-bounded".
        """
        params = dict(attack_params or {})
        accepted = _IQ_STRESS_V2_ACCEPTED_PARAMS[attack_name]
        unknown = sorted(set(params) - accepted)
        if unknown:
            raise ValueError(
                f"attack_params keys {unknown} are not accepted by '{attack_name}' "
                f"(accepted: {sorted(accepted)})"
            )

        uses_projection = attack_name in ("m2-pgd", "m1m2")
        base_meta: Dict[str, object] = {
            "attack_backend": None, "attack_status": None, "attack_notes": None,
            "attack_training_before": None, "attack_training_after": None,
            "attack_input_min": attack_input_min, "attack_input_max": attack_input_max,
            "attack_normalized_min": None, "attack_normalized_max": None,
            "attack_output_has_nan": None, "attack_output_has_inf": None,
            "attack_temperature": temperature,
            "attack_iq_linf_normalized": None,
            "attack_gradient_nonzero_count": None, "attack_gradient_total_count": None,
            "attack_gradient_maxabs": None,
            "cw_c": None, "cw_steps": None, "cw_lr": None,
            "attack_candidate": attack_name,
            "attack_domain": "raw_iq",
            "attack_eps_semantics": (
                "raw-domain L-inf radius" if attack_name == "m2-pgd"
                else "unused (minimum-EVM search; pass attack_params['eps_evm'] for a ceiling)"
            ),
            "nfe_used": None, "wall_ms": None, "flip_nfe": None, "flip_ms": None,
            "evm_raw": None, "flipped": None, "alpha": None, "loss": None,
            "stop_reason": None, "search_meta": None,
            "proj_config": None, "band_k": None, "energy_retained": None,
        }

        if self.awn_model is None or _budgeted_search is None:
            reason = (
                "the real AWN model is unavailable (AWNModelAdapter fell back to the numpy dummy)"
                if self.awn_model is None else
                f"iq_stress_v2 could not be imported ({type(_iq_stress_v2_import_error).__name__}: "
                f"{_iq_stress_v2_import_error})"
            )
            x_adv = dummy_attack(x, attack=attack_name, epsilon=eps, seed=seed)
            base_meta.update({
                "attack_backend": "dummy_attack", "attack_status": "fallback",
                "attack_notes": f"'{attack_name}' needs a differentiable raw-IQ model, but {reason}; "
                                "used the numpy dummy fallback.",
                "attack_output_has_nan": bool(np.isnan(x_adv).any()),
                "attack_output_has_inf": bool(np.isinf(x_adv).any()),
            })
            print(f"[attack_adapter] backend=dummy_attack status=fallback candidate={attack_name}")
            return x_adv, base_meta

        import torch

        model = self.awn_model
        training_before = bool(getattr(model, "training", False))
        x_t = torch.from_numpy(x).to(self.device)

        temp = float(temperature)
        if temp == 1.0:
            margin_fn = _logit_margin_loss
        else:
            def margin_fn(logits, y, _t=temp):  # temperature only scales the margin
                return _logit_margin_loss(logits / _t, y)

        proj_op = None
        proj_config = None
        if uses_projection:
            proj_op, proj_config = self._build_v2_projection(params)

        try:
            if attack_name == "m2-pgd":
                pgd_steps = int(params.get("pgd_steps") or _IQ_STRESS_V2_PGD_DEFAULTS["pgd_steps"])
                pgd_alpha = params.get("pgd_alpha")
                if pgd_alpha is None:
                    pgd_alpha = float(eps) / 4.0  # this repo's own PGD default
                best_delta, records = _pgd_raw_with_projection(
                    x_t, model, margin_fn, eps=float(eps), alpha=float(pgd_alpha),
                    steps=pgd_steps, proj_fn=proj_op,
                )
            else:
                search_kwargs: Dict[str, object] = dict(_IQ_STRESS_V2_SEARCH_DEFAULTS)
                for key in _IQ_STRESS_V2_SEARCH_PARAMS:
                    if key in params and params[key] is not None:
                        search_kwargs[key] = params[key]
                if search_kwargs.get("clamp") is not None:
                    search_kwargs["clamp"] = tuple(search_kwargs["clamp"])  # type: ignore[arg-type]
                best_delta, records = _budgeted_search(
                    x_t, model, margin_fn, proj_fn=proj_op, **search_kwargs  # type: ignore[arg-type]
                )
            x_adv = (x_t + best_delta).detach().cpu().numpy().astype(np.float32)
            backend, status = _IQ_STRESS_V2_SOURCE, "ok"
            notes = (
                f"'{attack_name}' ran in the raw IQ domain against the real AWN model "
                f"(deterministic: seed={seed} is not used by this path)."
            )

            arrays = records.to_numpy()
            base_meta.update({
                "nfe_used": arrays["nfe_used"].astype(np.int64),
                "wall_ms": arrays["wall_ms"].astype(np.float64),
                "flip_nfe": arrays["flip_nfe"].astype(np.int64),
                "flip_ms": arrays["flip_ms"].astype(np.float64),
                "evm_raw": arrays["evm_raw"].astype(np.float64),
                "flipped": arrays["flipped"].astype(bool),
                "alpha": np.asarray(arrays["alpha"], dtype=np.float32),
                "loss": np.asarray(arrays["loss"], dtype=np.float32),
                "stop_reason": list(arrays["stop_reason"]),
                "search_meta": records.meta,
            })

            if proj_op is not None:
                base_meta["proj_config"] = proj_config
                band_k = getattr(proj_op, "band_k", None)
                if hasattr(band_k, "detach"):
                    base_meta["band_k"] = band_k.detach().cpu().numpy().astype(np.int64)
                elif band_k is not None:
                    base_meta["band_k"] = np.full(x.shape[0], int(band_k), dtype=np.int64)
                # How much of the RETURNED perturbation survives one more
                # application of Pi_M2: ~1.0 confirms it really lies in the
                # projection's subspace. Well below 1.0 means it does not --
                # which is exactly what a multi-operator Pi with proj_cycles=1
                # produces (see signal_projection's COMPOSITION section).
                with torch.no_grad():
                    reproj = proj_op(best_delta, x_t)
                    dims = tuple(range(1, best_delta.ndim))
                    num = reproj.double().pow(2).sum(dim=dims)
                    den = best_delta.double().pow(2).sum(dim=dims)
                    ratio = torch.where(den > 1e-30, num / den.clamp_min(1e-30),
                                        torch.ones_like(den))
                base_meta["energy_retained"] = ratio.cpu().numpy().astype(np.float64)
        except Exception as exc:  # noqa: BLE001 - never report a fallback as a success
            x_adv = dummy_attack(x, attack=attack_name, epsilon=eps, seed=seed)
            backend, status = "dummy_attack", "fallback"
            notes = (f"'{attack_name}' failed at runtime ({type(exc).__name__}: {exc}); "
                     "used the numpy dummy fallback.")

        base_meta.update({
            "attack_backend": backend, "attack_status": status, "attack_notes": notes,
            "attack_training_before": training_before,
            "attack_training_after": bool(getattr(model, "training", False)),
            "attack_output_has_nan": bool(np.isnan(x_adv).any()),
            "attack_output_has_inf": bool(np.isinf(x_adv).any()),
        })
        print(f"[attack_adapter] backend={backend} status={status} candidate={attack_name} "
              f"input={x.shape} output={x_adv.shape}")
        return x_adv, base_meta

    def apply(
        self,
        x: np.ndarray,
        attack: str,
        eps: float,
        temperature: float = 1.0,
        seed: Optional[int] = 0,
        diagnostics: bool = False,
        cw_c: float = 1.0,
        cw_steps: int = 20,
        cw_lr: float = 0.01,
        attack_params: Optional[Dict[str, object]] = None,
    ) -> Tuple[np.ndarray, Dict[str, str]]:
        """x: [N, 2, T] float32. Returns (x_adv, meta) with x_adv of the same shape.

        temperature: positive T dividing AWN logits inside the attack's own
        loss computation only (attack_logits = logits / T). T=1.0 reproduces
        prior behavior exactly. Clean/attacked/defended AWN inference
        elsewhere in the pipeline always uses raw, untouched logits.

        diagnostics: if True, run one extra autograd.grad pass (same attack
        model, same clean-prediction label) purely to report gradient
        nonzero-count/maxabs in the returned meta; never affects x_adv.

        cw_c/cw_steps/cw_lr: CW-only strength knobs (unchanged from earlier
        formal experiments). attack_params: generic dict of extra per-attack kwargs (see
        _ATTACK_ACCEPTED_PARAMS / docs/ATTACK_NAME_MAPPING.md) for every
        attack beyond fgsm/pgd/cw's original three-attack surface; also
        usable to override individual fgsm/pgd/cw defaults if explicitly
        needed (never changes their default behavior when omitted).

        Batching (N>1) safety classification -- verified for
        fgsm/pgd/cw only via a 60-sample paired batch_size=1 vs batch_size=16
        test (docs/research/PERFORMANCE_AND_LATENCY_ANALYSIS_ZH_TW.md
        section 15.1/15.2); the other 14 supported attacks (bim, mifgsm,
        difgsm, vmifgsm, vnifgsm, rfgsm, tpgd, deepfool, fab, square, apgd,
        apgdt, autoattack, ead) have NOT been individually verified and MUST
        NOT be assumed batch-size-invariant just because this method accepts
        N>1 for them without raising:
          - fgsm: confirmed implementation_optimization -- batch_size=1 and
            N>1 produce bit-identical output per sample.
          - pgd: implementation_optimization ONLY when attack_params
            explicitly sets random_start=False (confirmed bit-identical,
            0.0 max diff over 60 samples). With random_start left at
            torchattacks' own default (True, the case if attack_params
            omits random_start entirely), batch_size changes how many times
            PGD's internal RNG is drawn between calls, so per-sample output
            differs run-to-run REGARDLESS of batch_size -- this is PGD's own
            stochastic behavior, not something apply() controls, and must
            not be read as a batching bug.
          - cw: NOT an implementation_optimization at N>1. torchattacks.CW's
            early-stop check (`if cost.item() > prev_cost: return
            best_adv_images`) compares the whole-batch-summed cost, so a
            batch of N samples stops together rather than each sample
            stopping at its own optimum -- confirmed to change the
            optimization trajectory (60-sample paired test: 95.0% prediction
            match, tensor max diff 0.00138, batch_size=1 vs 16). Any caller
            batching CW must label the result batched_algorithmic_variant,
            never implementation_optimization, and should default to
            batch_size=1 for results meant to be compared against
            single-sample CW baselines.
        No code path in this repo currently defaults every attack to a
        specific batch size -- N is always whatever the caller's x already
        is; batch_size=1 callers (including src/utils/pipeline.py's formal
        run_dry_run_experiment, whose x_clean is normally N=1 or N=(detected
        region count)) are completely unaffected by this note.
        """
        require_positive_finite_float("attack_temperature", temperature)
        require_nonneg_finite_float("attack_eps", eps)
        require_positive_finite_float("cw_c", cw_c)
        require_positive_int("cw_steps", cw_steps)
        require_positive_finite_float("cw_lr", cw_lr)
        if x.ndim != 3 or x.shape[1] != 2:
            raise ValueError(f"AttackAdapter expects input [N, 2, T], got {x.shape}")
        attack_name = _validate_attack_name(attack)
        input_shape = x.shape
        input_dtype = x.dtype
        attack_input_min = float(np.min(x))
        attack_input_max = float(np.max(x))

        if attack_name in _NO_OP_ATTACKS:
            print(f"[attack_adapter] attack='none' -> no-op (backend={self.backend_name})")
            return x, {
                "attack_backend": self.backend_name,
                "attack_status": "ok",
                "attack_notes": "attack='none' -> no-op",
                "attack_training_before": None,
                "attack_training_after": None,
                "attack_input_min": attack_input_min,
                "attack_input_max": attack_input_max,
                "attack_normalized_min": None,
                "attack_normalized_max": None,
                "attack_output_has_nan": bool(np.isnan(x).any()),
                "attack_output_has_inf": bool(np.isinf(x).any()),
                "attack_temperature": temperature,
                "attack_iq_linf_normalized": None,
                "attack_gradient_nonzero_count": None,
                "attack_gradient_total_count": None,
                "attack_gradient_maxabs": None,
                "cw_c": cw_c, "cw_steps": cw_steps, "cw_lr": cw_lr,
            }

        if attack_name in IQ_STRESS_V2_ATTACKS:
            # Additive branch: nothing below this line can be reached by m1 /
            # m2-pgd / m1m2, and this branch can never be reached by any of the
            # original 17 attacks.
            return self._apply_iq_stress_v2(
                x, attack_name, eps=eps, temperature=temperature, seed=seed,
                attack_params=attack_params,
                attack_input_min=attack_input_min, attack_input_max=attack_input_max,
            )

        normalized_min = None
        normalized_max = None
        iq_linf_normalized = None
        gradient_nonzero_count = None
        gradient_total_count = None
        gradient_maxabs = None
        mkldnn_b1_off_applied = False
        mkldnn_b1_off_extended_applied = False

        if self.wrapped_model is not None:
            training_before = self.wrapped_model.training
            if self.eval_pipeline_v2:
                v2_params = self._v2_param_list()  # walked once, cached (see _V2_BITSAFE_NOTES)
                orig_requires_grad = [p.requires_grad for p in v2_params]
                orig_param_devices = [p.device for p in v2_params]
            else:
                v2_params = None
                orig_requires_grad = [p.requires_grad for p in self.wrapped_model.parameters()]
                orig_param_devices = [p.device for p in self.wrapped_model.parameters()]
            try:
                import torch

                x_pinned = None  # kept alive for the whole call when pinned (V2/CUDA)
                if self.eval_pipeline_v2:
                    with torch.no_grad():
                        if str(self.device).startswith("cuda"):
                            x_pinned = torch.from_numpy(x).pin_memory()
                            x_t = x_pinned.to(self.device, non_blocking=True)
                        else:
                            x_t = torch.from_numpy(x).to(self.device)
                        x_ta, a, b = _iq_to_ta_input_minmax(x_t)
                        # one fused transfer instead of two .item() syncs
                        normalized_min, normalized_max = torch.stack((x_ta.min(), x_ta.max())).tolist()
                        self.wrapped_model.set_minmax(a, b)
                        y_pred = self.wrapped_model(x_ta).argmax(dim=1)
                    attack_model = self._v2_temperature_wrapper(temperature)
                else:
                    x_t = torch.from_numpy(x).to(self.device)
                    x_ta, a, b = _iq_to_ta_input_minmax(x_t)
                    normalized_min = float(x_ta.min().item())
                    normalized_max = float(x_ta.max().item())
                    self.wrapped_model.set_minmax(a, b)
                    with torch.no_grad():
                        y_pred = self.wrapped_model(x_ta).argmax(dim=1)

                    attack_model = TemperatureLogitsWrapper(self.wrapped_model, temperature)
                atk = _build_torchattacks(
                    attack_name, attack_model, eps,
                    cw_c=cw_c, cw_steps=cw_steps, cw_lr=cw_lr, attack_params=attack_params,
                )
                mkldnn_rule = self._b1_mkldnn_off_rule(attack_name, x.shape[0])
                if mkldnn_rule is not None:
                    with mkldnn_disabled_scope(torch):
                        x_ta_adv = atk(x_ta, y_pred)
                    mkldnn_b1_off_applied = mkldnn_rule == "pgd_bim"
                    mkldnn_b1_off_extended_applied = mkldnn_rule == "extended"
                else:
                    x_ta_adv = atk(x_ta, y_pred)
                iq_linf_normalized = (
                    (x_ta_adv - x_ta).abs().amax(dim=(1, 2, 3)).detach().cpu().numpy().astype(np.float32)
                )
                x_adv_t = _ta_output_to_iq_minmax(x_ta_adv, a, b)
                x_adv = x_adv_t.detach().cpu().numpy().astype(np.float32)
                backend, status, notes = self.backend_name, "ok", self.notes

                if diagnostics:
                    try:
                        import torch.nn as nn

                        if v2_params is None or self._v2_needs_eval():
                            self.wrapped_model.eval()
                        x_ta_grad = (
                            x_ta.detach().requires_grad_(True) if v2_params is not None
                            else x_ta.clone().detach().requires_grad_(True)
                        )
                        diag_out = attack_model(x_ta_grad)
                        diag_loss = nn.CrossEntropyLoss()(diag_out, y_pred)
                        diag_grad = torch.autograd.grad(
                            diag_loss, x_ta_grad, retain_graph=False, create_graph=False
                        )[0]
                        gradient_nonzero_count = (
                            (diag_grad != 0).sum(dim=(1, 2, 3)).detach().cpu().numpy().astype(np.int64)
                        )
                        gradient_total_count = np.full(x.shape[0], diag_grad[0].numel(), dtype=np.int64)
                        gradient_maxabs = (
                            diag_grad.abs().amax(dim=(1, 2, 3)).detach().cpu().numpy().astype(np.float32)
                        )
                        del diag_grad, diag_out, diag_loss, x_ta_grad
                    except Exception as diag_exc:  # noqa: BLE001 - diagnostics must never break the real attack output
                        print(
                            f"[attack_adapter] diagnostics pass failed "
                            f"({type(diag_exc).__name__}: {diag_exc}); gradient stats left as None, "
                            "real attack output unaffected."
                        )
                        gradient_nonzero_count = None
                        gradient_total_count = None
                        gradient_maxabs = None
            except Exception as exc:  # noqa: BLE001 - real backend failed at call time
                x_adv = dummy_attack(x, attack=attack_name, epsilon=eps, seed=seed)
                backend = "dummy_attack"
                status = "fallback"
                notes = f"Real attack call failed at runtime ({type(exc).__name__}: {exc}); used numpy fallback."
            finally:
                # Full state restoration, applied on every call:
                # model.eval(), original train/eval flag (recorded, not
                # silently kept), requires_grad per-parameter, and device --
                # unconditionally, whether the attack succeeded or the
                # except branch above already ran.
                if training_before:
                    print("[attack_adapter] warning: wrapped model was already in train mode before this call")
                # V2 skips .eval() only when no submodule is in train mode, so
                # the state it would have written is already the state we have.
                if v2_params is None or self._v2_needs_eval():
                    self.wrapped_model.eval()
                self.wrapped_model.clear_minmax()
                for p, req_grad, dev in zip(
                    self.wrapped_model.parameters() if v2_params is None else v2_params,
                    orig_requires_grad, orig_param_devices,
                ):
                    p.requires_grad_(req_grad)
                    if p.device != dev:
                        p.data = p.data.to(dev)
            training_after = self.wrapped_model.training
        else:
            x_adv = dummy_attack(x, attack=attack_name, epsilon=eps, seed=seed)
            backend, status, notes = self.backend_name, self.status, self.notes
            training_before = None
            training_after = None

        if x_adv.shape != input_shape:
            raise RuntimeError(f"AttackAdapter output shape {x_adv.shape} != input shape {input_shape}")
        if x_adv.dtype != input_dtype:
            raise RuntimeError(f"AttackAdapter output dtype {x_adv.dtype} != input dtype {input_dtype}")

        print(f"[attack_adapter] backend={backend} status={status} input={input_shape} output={x_adv.shape}")
        meta = {
            "attack_backend": backend,
            "attack_status": status,
            "attack_notes": notes,
            "attack_training_before": training_before,
            "attack_training_after": training_after,
            "attack_input_min": attack_input_min,
            "attack_input_max": attack_input_max,
            "attack_normalized_min": normalized_min,
            "attack_normalized_max": normalized_max,
            "attack_output_has_nan": bool(np.isnan(x_adv).any()),
            "attack_output_has_inf": bool(np.isinf(x_adv).any()),
            "attack_temperature": temperature,
            "attack_iq_linf_normalized": iq_linf_normalized,
            "attack_gradient_nonzero_count": gradient_nonzero_count,
            "attack_gradient_total_count": gradient_total_count,
            "attack_gradient_maxabs": gradient_maxabs,
            "cw_c": cw_c, "cw_steps": cw_steps, "cw_lr": cw_lr,
        }
        if self.eval_pipeline_v2:  # key only exists when opted in, so legacy meta is unchanged
            meta["attack_eval_pipeline"] = "v2"
        if self.b1_pgd_bim_mkldnn_off:  # key only exists when opted in, so legacy meta is unchanged
            meta["attack_b1_pgd_bim_mkldnn_off_applied"] = mkldnn_b1_off_applied
        if self.b1_mkldnn_off_extended:  # likewise only present when the extended option is opted in
            meta["attack_b1_mkldnn_off_extended_applied"] = mkldnn_b1_off_extended_applied
        return x_adv, meta
