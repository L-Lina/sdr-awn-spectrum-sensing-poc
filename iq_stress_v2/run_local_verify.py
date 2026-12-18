#!/usr/bin/env python3
"""
One-shot local verification for the iq_stress_v2 candidates (M1 / M2-PGD / M1M2).

Run it after `git pull` on the machine that actually has the real checkpoint and
the RadioML pickle:

    python3 iq_stress_v2/run_local_verify.py
    python3 iq_stress_v2/run_local_verify.py --checkpoint external/adversarial-rf/2016.10a_AWN.pkl
    python3 iq_stress_v2/run_local_verify.py --mod QPSK --snr 10 --n 16
    python3 iq_stress_v2/run_local_verify.py --with-v1v2 pgd --repeats 5

What it does
  1. Loads the real AWN checkpoint through src/adapters/awn_adapter.py. If that
     falls back (no checkpoint, no torch, empty external/), it builds a clearly
     labelled STUB model instead and says so in every line of the report -- a
     stub run verifies the pipeline, never the checkpoint's numbers.
  2. Loads N real RadioML segments for one (modulation, SNR) if the pickle is
     there, else synthesizes unit-average-power IQ with a fixed seed.
  3. Runs every profile in configs/iq_stress_v2_candidates.json through
     AttackAdapter.apply() and prints flip rate, EVM, budget use and wall time.
  4. With --with-v1v2 <attack>, interleaves V1 and V2 adapters on one of the
     EXISTING attacks and checks the outputs are bit-identical while reporting
     both timings.

Exit code 0 only if every candidate reported attack_status == "ok" (or the run
was explicitly a stub run) and any V1/V2 comparison was bit-identical.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG = REPO_ROOT / "configs" / "iq_stress_v2_candidates.json"


def _build_stub_model(n_classes: int = 11):
    """A deliberately labelled stand-in: same I/O contract as the real AWN."""
    import torch
    import torch.nn as nn

    class StubAWN(nn.Module):
        """[N,2,T] -> (logits [N,C], regu_sum) -- the real AWN's contract."""

        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(2, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
                nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(32 * 8, n_classes),
            )

        def forward(self, x):
            return self.net(x), torch.zeros((), device=x.device, dtype=x.dtype)

    torch.manual_seed(0)
    model = StubAWN().eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


def load_model(checkpoint: str, device: str) -> Tuple[object, bool, str]:
    """(model, is_real, note). Falls back to the stub, never silently."""
    try:
        from src.adapters.awn_adapter import AWNModelAdapter
    except Exception as exc:  # noqa: BLE001
        return _build_stub_model(), False, f"awn_adapter import failed ({type(exc).__name__}: {exc})"
    adapter = AWNModelAdapter(checkpoint_path=checkpoint, device=device)
    if adapter.model is not None:
        return adapter.model, True, adapter.notes
    return _build_stub_model(), False, adapter.notes


def load_batch(dataset: Optional[str], mod: str, snr: int, n: int, seed: int) -> Tuple[np.ndarray, str]:
    """(x [N,2,T] float32, provenance). Real RadioML segments when available."""
    if dataset and Path(dataset).exists():
        try:
            from src.sensing.radioml_source import load_radioml_sample
            samples = [load_radioml_sample(dataset, mod, snr, i) for i in range(n)]
            x = np.stack(samples, axis=0).astype(np.float32)
            return x, f"real RadioML {mod} @ {snr} dB, samples 0..{n - 1} from {dataset}"
        except Exception as exc:  # noqa: BLE001
            print(f"[verify] RadioML load failed ({type(exc).__name__}: {exc}); using synthetic IQ")
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, 2, 128)).astype(np.float32)
    power = np.sqrt((v ** 2).sum(axis=(1, 2), keepdims=True) / 128.0)
    return (v / power).astype(np.float32), f"SYNTHETIC unit-average-power IQ (seed={seed})"


def _stats(meta: Dict[str, object], key: str) -> Optional[np.ndarray]:
    value = meta.get(key)
    return None if value is None else np.asarray(value)


def run_candidates(adapter, x: np.ndarray, config: dict, max_nfe: Optional[int]) -> List[dict]:
    rows: List[dict] = []
    for entry in config["attacks"]:
        name = entry["name"]
        for profile in entry["profiles"]:
            params = dict(profile.get("params") or {})
            if max_nfe is not None and "max_nfe" in params:
                params["max_nfe"] = int(max_nfe)
            t0 = time.perf_counter()
            x_adv, meta = adapter.apply(
                x, attack=name, eps=float(profile.get("eps", 0.0)), attack_params=params,
            )
            wall = (time.perf_counter() - t0) * 1000.0

            flipped = _stats(meta, "flipped")
            evm = _stats(meta, "evm_raw")
            nfe = _stats(meta, "nfe_used")
            flip_nfe = _stats(meta, "flip_nfe")
            band_k = _stats(meta, "band_k")
            energy = _stats(meta, "energy_retained")
            got = flipped is not None and bool(flipped.any())
            rows.append({
                "profile": profile.get("id", name),
                "attack": name,
                "status": meta["attack_status"],
                "flip_rate": None if flipped is None else float(flipped.mean()),
                "evm_median": float(np.median(evm[flipped])) if got else None,
                "evm_max": float(evm[flipped].max()) if got else None,
                "flip_nfe_median": float(np.median(flip_nfe[flipped])) if got else None,
                "nfe_mean": None if nfe is None else float(nfe.mean()),
                "call_ms": wall,
                "ms_per_sample": wall / x.shape[0],
                "band_k_median": None if band_k is None else float(np.median(band_k)),
                "energy_retained_min": None if energy is None else float(energy.min()),
                "linf_raw": float(np.abs(x_adv - x).max()),
                "has_nan": bool(meta["attack_output_has_nan"]),
                "notes": str(meta["attack_notes"])[:120],
            })
    return rows


# Configurations in which an existing attack is deterministic call to call.
# Without these, torchattacks' own randomness (PGD's random_start, RFGSM's and
# TPGD's random init, FAB/Square/APGD restarts) makes ANY two calls differ --
# which is not a V1-vs-V2 difference. AttackAdapter.apply's batching notes
# document the PGD case explicitly.
_DETERMINISTIC_PARAMS: Dict[str, dict] = {
    "pgd": {"random_start": False},
    "apgd": {"seed": 0},
    "apgdt": {"seed": 0},
    "fab": {"seed": 0},
    "square": {"seed": 0},
    "difgsm": {"seed": 0},
}


def run_v1_v2(awn_model, x: np.ndarray, attack: str, eps: float, repeats: int, device: str) -> dict:
    """
    Interleave V1 and V2 adapters on an EXISTING attack: bit-identity + timings.

    V1 is first checked against ITSELF. If the attack is stochastic in this
    configuration, the run is reported as such rather than as a V2 failure.
    """
    from src.adapters.attack_adapter import AttackAdapter

    v1 = AttackAdapter(awn_model=awn_model, device=device, eval_pipeline_v2=False)
    v2 = AttackAdapter(awn_model=awn_model, device=device, eval_pipeline_v2=True)
    if v1.wrapped_model is None:
        return {"skipped": "the real torchattacks path is unavailable (Model01Wrapper/torchattacks missing); "
                           "pass --allow-stub-bridge for a pipeline-only measurement"}

    params = _DETERMINISTIC_PARAMS.get(attack)
    kwargs = {"attack": attack, "eps": eps, "attack_params": params}
    probe_a, probe_meta = v1.apply(x, **kwargs)
    probe_b, _ = v1.apply(x, **kwargs)
    self_repro = float(np.abs(probe_a.astype(np.float64) - probe_b.astype(np.float64)).max()) == 0.0

    t_v1: List[float] = []
    t_v2: List[float] = []
    max_diff = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        a1, _ = v1.apply(x, **kwargs)
        t_v1.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        a2, _ = v2.apply(x, **kwargs)
        t_v2.append((time.perf_counter() - t0) * 1000.0)
        max_diff = max(max_diff, float(np.abs(a1.astype(np.float64) - a2.astype(np.float64)).max()))
    return {
        "attack": attack, "repeats": repeats, "deterministic_params": params,
        "v1_self_reproducible": self_repro, "backend_status": probe_meta["attack_status"],
        "max_diff": max_diff,
        "bit_identical": max_diff == 0.0,
        "stochastic": not self_repro,
        "v1_median_ms": statistics.median(t_v1), "v2_median_ms": statistics.median(t_v2),
        "speedup": statistics.median(t_v1) / max(statistics.median(t_v2), 1e-9),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--checkpoint", default=None, help="defaults to the config's checkpoint_path")
    ap.add_argument("--dataset", default=None, help="defaults to the config's dataset_path")
    ap.add_argument("--mod", default="QPSK")
    ap.add_argument("--snr", type=int, default=10)
    ap.add_argument("--n", type=int, default=8, help="batch size")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42, help="synthetic-IQ seed only")
    ap.add_argument("--max-nfe", type=int, default=None, help="override every profile's max_nfe")
    ap.add_argument("--with-v1v2", default=None, metavar="ATTACK",
                    help="also interleave V1/V2 on this EXISTING attack (e.g. pgd)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json-out", default=None, help="write the report as JSON here")
    ap.add_argument("--allow-stub-bridge", action="store_true",
                    help="if external/adversarial-rf/util/adv_attack.py is missing, install "
                         "smoke_v2_bitsafe's local stub so --with-v1v2 can still run. Off by "
                         "default: on a machine that HAS the real bridge nothing changes, and a "
                         "stub run must never be mistaken for a real-path measurement.")
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text())
    checkpoint = args.checkpoint or str(REPO_ROOT / config["checkpoint_path"])
    dataset = args.dataset or str(REPO_ROOT / config["dataset_path"])

    print("=" * 78)
    print(f"iq_stress_v2 local verify -- {config['experiment_name']}")
    print(f"hash_namespace={config['hash_namespace']}  results_subdir={config['results_subdir']}")
    print("=" * 78)

    if args.allow_stub_bridge:
        from smoke_v2_bitsafe import ensure_bridge  # must run before attack_adapter is imported
        is_real_bridge, bridge_note = ensure_bridge()
        print(f"[bridge] {bridge_note}")
        if not is_real_bridge:
            print("[bridge] *** V1/V2 timings below are pipeline-only, not real-bridge numbers ***")

    model, is_real, note = load_model(checkpoint, args.device)
    print(f"[model] {'REAL AWN checkpoint' if is_real else '*** STUB MODEL ***'}: {note[:160]}")
    if not is_real:
        print("[model] *** every number below is a PIPELINE check only, not a checkpoint result ***")

    x, provenance = load_batch(dataset, args.mod, args.snr, args.n, args.seed)
    print(f"[data ] {provenance}")
    print(f"[data ] x{tuple(x.shape)} {x.dtype}  min={x.min():.4f} max={x.max():.4f} "
          f"rms={float(np.sqrt((x ** 2).sum(axis=(1, 2)).mean() / x.shape[2])):.4f}")

    from src.adapters.attack_adapter import AttackAdapter
    adapter = AttackAdapter(awn_model=model, device=args.device)

    rows = run_candidates(adapter, x, config, args.max_nfe)
    print("\n" + "-" * 110)
    print(f"{'profile':12s} {'status':9s} {'flip':>6s} {'evm_med':>10s} {'evm_max':>10s} "
          f"{'flipNFE':>8s} {'nfe':>6s} {'ms/call':>9s} {'ms/smp':>8s} {'band_k':>7s} {'E_ret':>7s}")
    print("-" * 110)
    for r in rows:
        def fmt(v, spec=".3e"):
            return "-" if v is None else format(v, spec)
        print(f"{r['profile']:12s} {r['status']:9s} {fmt(r['flip_rate'], '.2f'):>6s} "
              f"{fmt(r['evm_median']):>10s} {fmt(r['evm_max']):>10s} "
              f"{fmt(r['flip_nfe_median'], '.1f'):>8s} {fmt(r['nfe_mean'], '.1f'):>6s} "
              f"{r['call_ms']:9.2f} {r['ms_per_sample']:8.2f} "
              f"{fmt(r['band_k_median'], '.0f'):>7s} {fmt(r['energy_retained_min'], '.4f'):>7s}")
    print("-" * 110)
    for r in rows:
        if r["status"] != "ok":
            print(f"  ! {r['profile']}: {r['notes']}")

    report = {"experiment_name": config["experiment_name"], "hash_namespace": config["hash_namespace"],
              "model_is_real": is_real, "model_note": note, "data_provenance": provenance,
              "batch_shape": list(x.shape), "candidates": rows}

    v1v2 = None
    if args.with_v1v2:
        print(f"\n[v1v2 ] interleaving V1/V2 on '{args.with_v1v2}' x{args.repeats} ...")
        v1v2 = run_v1_v2(model, x, args.with_v1v2, 0.03, args.repeats, args.device)
        report["v1_vs_v2"] = v1v2
        if "skipped" in v1v2:
            print(f"[v1v2 ] skipped: {v1v2['skipped']}")
        else:
            print(f"[v1v2 ] backend={v1v2['backend_status']} params={v1v2['deterministic_params']}")
            print(f"[v1v2 ] max_diff={v1v2['max_diff']:.3e}  bit_identical={v1v2['bit_identical']}  "
                  f"v1={v1v2['v1_median_ms']:.2f} ms  v2={v1v2['v2_median_ms']:.2f} ms  "
                  f"speedup={v1v2['speedup']:.3f}x")
            if v1v2["stochastic"]:
                print("[v1v2 ] this attack is STOCHASTIC in this configuration (V1 does not reproduce "
                      "itself), so the diff above is torchattacks' own randomness, not a V2 "
                      "regression -- see iq_stress_v2/smoke_v2_bitsafe.py for the deterministic matrix")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, default=str))
        print(f"\n[verify] report written to {args.json_out}")

    failures = [r["profile"] for r in rows if r["status"] != "ok"]
    if failures and is_real:
        print(f"\nFAILED: candidates did not run on the real model: {failures}")
        return 1
    if (v1v2 is not None and "skipped" not in v1v2
            and not v1v2["bit_identical"] and not v1v2["stochastic"]):
        print(f"\nFAILED: V1 and V2 differ on a deterministic attack "
              f"(max_diff={v1v2['max_diff']:.3e})")
        return 1
    print("\nOK" + ("" if is_real else " (stub run: pipeline verified, checkpoint NOT verified)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
