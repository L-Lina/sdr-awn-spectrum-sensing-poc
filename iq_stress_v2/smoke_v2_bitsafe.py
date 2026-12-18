#!/usr/bin/env python3
"""
Bit-equality test for AttackAdapter(eval_pipeline_v2=True) -- Part C.

Asserts that the V2 execution path produces output IDENTICAL TO THE BIT for the
existing attacks: max_diff == 0.0 on the returned tensor, equal sha256 of its
bytes, and equal per-sample meta arrays.

    python3 iq_stress_v2/smoke_v2_bitsafe.py
    python3 iq_stress_v2/smoke_v2_bitsafe.py --checkpoint external/adversarial-rf/2016.10a_AWN.pkl --n 8

Stochastic attacks are NOT a V2 failure. Each attack is first run twice through
V1 alone; if V1 does not reproduce itself, the attack is reported as stochastic
in that configuration and excluded from the bit-equality assertion instead of
being counted as a V2 regression (torchattacks' PGD random_start, FAB/Square
restarts and RFGSM's random init all behave this way -- see AttackAdapter.apply's
batching notes).

Environment fallbacks, both announced loudly in the report:
  * no real AWN checkpoint -> a stub model with the same I/O contract;
  * no external/adversarial-rf/util/adv_attack.py -> a local stub of
    Model01Wrapper / iq_to_ta_input_minmax / ta_output_to_iq_minmax, built from
    the formulas recorded in docs/parameter_validation.md section 2804
    ("x_iq = x01 * b + a" in minmax mode, "a = x.amin(dim=(1,2))",
    "b = x.amax(...) - a") and from the wrapper's documented job of unwrapping
    the AWN's (logit, regu_sum) tuple.
    A stub run still tests exactly what this file is for: V1 and V2 call the
    SAME bridge, so any difference between them comes from the V2 changes. It
    does NOT validate the real bridge's numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_ADV_RF_ROOT = REPO_ROOT / "external" / "adversarial-rf"

_STUB_ADV_ATTACK = '''
"""LOCAL STUB of external/adversarial-rf/util/adv_attack.py -- pipeline tests only."""
import torch
import torch.nn as nn


def iq_to_ta_input_minmax(x):
    """[N,2,T] raw IQ -> ([N,1,2,T] in [0,1], a, b) with per-sample min-max."""
    a = x.amin(dim=(1, 2)).view(-1, 1, 1)
    b = (x.amax(dim=(1, 2)).view(-1, 1, 1) - a)
    x01 = (x - a) / b.clamp_min(1e-12)
    return x01.unsqueeze(1), a, b


def ta_output_to_iq_minmax(x01, a, b):
    """Exact inverse: x_iq = x01 * b + a."""
    x = x01.squeeze(1) if x01.dim() == 4 else x01
    return x * b + a


class Model01Wrapper(nn.Module):
    """Maps a [0,1] 4-D tensor back to raw IQ, calls the model, unwraps (logit, regu)."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self._a = None
        self._b = None

    def set_minmax(self, a, b):
        self._a, self._b = a, b

    def clear_minmax(self):
        self._a, self._b = None, None

    def forward(self, x01):
        if self._a is None:
            x_iq = 2.0 * (x01.squeeze(1) if x01.dim() == 4 else x01) - 1.0
        else:
            x_iq = ta_output_to_iq_minmax(x01, self._a, self._b)
        out = self.model(x_iq)
        return out[0] if isinstance(out, (tuple, list)) else out
'''


def ensure_bridge() -> Tuple[bool, str]:
    """(is_real, note). Installs the local stub only if the real bridge is missing."""
    if str(_ADV_RF_ROOT) not in sys.path:
        sys.path.insert(0, str(_ADV_RF_ROOT))
    try:
        from util.adv_attack import Model01Wrapper  # noqa: F401
        return True, f"real bridge from {_ADV_RF_ROOT}/util/adv_attack.py"
    except Exception as exc:  # noqa: BLE001
        tmp = Path(tempfile.mkdtemp(prefix="iq_stress_v2_stub_"))
        pkg = tmp / "util"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "adv_attack.py").write_text(_STUB_ADV_ATTACK)
        sys.path.append(str(tmp))
        return False, (f"*** LOCAL STUB bridge *** (real import failed: {type(exc).__name__}: {exc}); "
                       f"stub at {pkg}")


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def meta_arrays(meta: Dict[str, object]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key, value in meta.items():
        if isinstance(value, np.ndarray):
            out[key] = value
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "external" / "adversarial-rf" / "2016.10a_AWN.pkl"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eps", type=float, default=0.03)
    args = ap.parse_args()

    is_real_bridge, bridge_note = ensure_bridge()
    print("=" * 78)
    print("V2 bit-safety: AttackAdapter(eval_pipeline_v2=True) vs V1")
    print("=" * 78)
    print(f"[bridge] {bridge_note}")

    import torch
    from run_local_verify import load_model

    model, is_real_model, model_note = load_model(args.checkpoint, args.device)
    print(f"[model ] {'REAL checkpoint' if is_real_model else '*** STUB MODEL ***'}: {model_note[:140]}")
    if not (is_real_bridge and is_real_model):
        print("[note  ] stub components in use: this run proves V1 == V2 for the pipeline,")
        print("[note  ] NOT that the real bridge/checkpoint produce these numbers.")

    from src.adapters.attack_adapter import AttackAdapter, _torchattacks, _Model01Wrapper

    if _torchattacks is None or _Model01Wrapper is None:
        print("\nSKIPPED: torchattacks / Model01Wrapper unavailable, so there is no V1 real path "
              "to compare against. Install torchattacks==3.5.1 and provide the bridge.")
        return 0

    rng = np.random.default_rng(7)
    v = rng.standard_normal((args.n, 2, 128)).astype(np.float32)
    x = (v / np.sqrt((v ** 2).sum(axis=(1, 2), keepdims=True) / 128.0)).astype(np.float32)

    v1 = AttackAdapter(awn_model=model, device=args.device, eval_pipeline_v2=False)
    v2 = AttackAdapter(awn_model=model, device=args.device, eval_pipeline_v2=True)
    print(f"[paths ] v1.wrapped_model={type(v1.wrapped_model).__name__} "
          f"v2.wrapped_model={type(v2.wrapped_model).__name__}  status={v1.status}")
    if v1.wrapped_model is None:
        print(f"\nSKIPPED: the real attack path did not construct ({v1.notes[:120]})")
        return 0

    # Deterministic configurations of the existing attacks. pgd gets
    # random_start=False explicitly: with torchattacks' own default (True) it is
    # stochastic call to call, which AttackAdapter.apply already documents.
    cases: List[Tuple[str, dict, dict]] = [
        ("fgsm", {}, {}),
        ("bim", {}, {}),
        ("pgd", {"random_start": False}, {}),
        ("mifgsm", {}, {}),
        ("tpgd", {}, {}),
        ("cw", {}, {"cw_steps": 5}),
        ("deepfool", {"steps": 5}, {}),
        ("ead", {"max_iterations": 5}, {}),
        ("apgd", {"steps": 5, "n_restarts": 1, "seed": 0}, {}),
        ("rfgsm", {"steps": 3}, {}),
        ("fgsm", {}, {"temperature": 8.0}),              # exercises the cached wrapper
        ("fgsm", {}, {"diagnostics": True}),             # exercises the detach change
        ("pgd", {"random_start": False}, {"diagnostics": True, "temperature": 4.0}),
    ]

    fails: List[str] = []
    stochastic: List[str] = []
    fell_back: List[str] = []
    print("\n" + "-" * 104)
    print(f"{'attack':10s} {'extra':30s} {'backend':9s} {'V1 repro':>9s} {'max_diff':>10s} "
          f"{'sha256 eq':>10s} {'meta':>6s}")
    print("-" * 104)
    for attack, params, kwargs in cases:
        label = ", ".join([f"{k}={v}" for k, v in {**params, **kwargs}.items()]) or "-"
        try:
            a1, m1 = v1.apply(x, attack=attack, eps=args.eps, attack_params=params or None, **kwargs)
            a1b, _ = v1.apply(x, attack=attack, eps=args.eps, attack_params=params or None, **kwargs)
            a2, m2 = v2.apply(x, attack=attack, eps=args.eps, attack_params=params or None, **kwargs)
        except Exception as exc:  # noqa: BLE001
            print(f"{attack:10s} {label[:34]:34s} {'ERROR':>13s}   {type(exc).__name__}: {str(exc)[:40]}")
            fails.append(f"{attack}({label}): {type(exc).__name__}")
            continue

        self_repro = float(np.abs(a1.astype(np.float64) - a1b.astype(np.float64)).max()) == 0.0
        max_diff = float(np.abs(a1.astype(np.float64) - a2.astype(np.float64)).max())
        sha_equal = sha(a1) == sha(a2)

        arr1, arr2 = meta_arrays(m1), meta_arrays(m2)
        meta_equal = set(arr1) == set(arr2) and all(
            np.array_equal(arr1[k], arr2[k], equal_nan=True) for k in arr1
        )
        scalar_keys = [k for k in m1 if not isinstance(m1[k], np.ndarray)]
        scalars_equal = all(m1[k] == m2.get(k) or (m1[k] is None and m2.get(k) is None)
                            for k in scalar_keys)
        v2_only = set(m2) - set(m1)

        status = "OK" if meta_equal and scalars_equal else "DIFF"
        backend = "real" if m1["attack_status"] == "ok" else "FALLBACK"
        if backend != "real":
            fell_back.append(f"{attack}({label}): {str(m1['attack_notes'])[:70]}")
        print(f"{attack:10s} {label[:30]:30s} {backend:9s} {str(self_repro):>9s} {max_diff:10.3e} "
              f"{str(sha_equal):>10s} {status:>6s}")

        if not self_repro:
            stochastic.append(f"{attack}({label})")
            continue
        if max_diff != 0.0 or not sha_equal:
            fails.append(f"{attack}({label}): max_diff={max_diff:.3e} sha_equal={sha_equal}")
        if not meta_equal:
            fails.append(f"{attack}({label}): per-sample meta arrays differ")
        if not scalars_equal:
            differing = [k for k in scalar_keys if m1[k] != m2.get(k)]
            fails.append(f"{attack}({label}): scalar meta differs on {differing}")
        if v2_only != {"attack_eval_pipeline"}:
            fails.append(f"{attack}({label}): unexpected V2-only meta keys {sorted(v2_only)}")
    print("-" * 104)

    # the V2 flag must not disturb the state-restoration contract
    print("\n[state ] restoration contract under V2")
    before_training = v2.wrapped_model.training
    before_rg = [p.requires_grad for p in v2.wrapped_model.parameters()]
    v2.apply(x, attack="fgsm", eps=args.eps)
    after_training = v2.wrapped_model.training
    after_rg = [p.requires_grad for p in v2.wrapped_model.parameters()]
    minmax_cleared = getattr(v2.wrapped_model, "_a", None) is None
    ok_state = (before_training == after_training and before_rg == after_rg and minmax_cleared)
    print(f"         training {before_training}->{after_training}, requires_grad preserved="
          f"{before_rg == after_rg}, minmax cleared={minmax_cleared}")
    if not ok_state:
        fails.append("V2 broke the state-restoration contract")

    # the caches must not leak across temperatures
    print("[cache ] TemperatureLogitsWrapper cache")
    v2.apply(x, attack="fgsm", eps=args.eps, temperature=2.0)
    v2.apply(x, attack="fgsm", eps=args.eps, temperature=3.0)
    temps = sorted(v2._v2_tlw_cache)
    cache_ok = all(abs(v2._v2_tlw_cache[t].temperature - t) < 1e-12 for t in temps) \
        if all(hasattr(v2._v2_tlw_cache[t], "temperature") for t in temps) else True
    print(f"         cached temperatures={temps} consistent={cache_ok}")
    if not cache_ok:
        fails.append("TemperatureLogitsWrapper cache holds a wrong temperature")

    # the iq_stress_v2 candidates must be untouched by the V2 flag
    print("[v2cand] the new candidates ignore eval_pipeline_v2")
    c1, cm1 = v1.apply(x, attack="m1", eps=0.0, attack_params={"max_nfe": 12})
    c2, cm2 = v2.apply(x, attack="m1", eps=0.0, attack_params={"max_nfe": 12})
    cand_diff = float(np.abs(c1.astype(np.float64) - c2.astype(np.float64)).max())
    print(f"         m1 max_diff={cand_diff:.3e} status={cm1['attack_status']}/{cm2['attack_status']}")
    if cand_diff != 0.0:
        fails.append(f"m1 differs between adapters (max_diff={cand_diff:.3e})")

    print()
    if stochastic:
        print(f"EXCLUDED as stochastic (V1 does not reproduce itself): {stochastic}")
    if fell_back:
        print("NOT a real-path comparison (both adapters fell back to the numpy dummy identically):")
        for entry in fell_back:
            print(f"  - {entry}")
    if fails:
        print(f"{len(fails)} FAILED:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("ALL BIT-SAFETY CHECKS PASSED (max_diff == 0.0 on every deterministic attack)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
