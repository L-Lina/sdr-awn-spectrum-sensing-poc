"""
Real satellite-band RF capture (2026-11-08) -> existing formal real-RF AWN pipeline
-> four selected adversarial attacks (FGSM, PGD, CW, EAD/EADL1).

SCOPE
-----
Extends the existing 2026-11-08 ISS real-RF round (experiments/run_iss_real_rf_awn.py,
results/meeting_20261110/iss_awn/) with the four already-selected attacks. It does NOT
change the research direction, does NOT re-select attacks and does NOT re-run any
reduced-iteration sweep. It is not a RadioML benchmark, not a PGD/BIM MKLDNN validation
and not a Hailo benchmark.

SEGMENT SOURCE (case B: deterministic reconstruction)
-----------------------------------------------------
The previous round saved only per-segment metadata (awn_predictions.csv, including
input_sha256 of the [1, 2, 128] AWN input); it did not save the 128-sample signals.
This script therefore re-creates the identical segments from the read-only raw IQ by
IMPORTING the existing processing path from experiments/run_iss_real_rf_awn.py
(ChannelFrontEnd, windowed_power_median, build_awn_input, infer_one, default_scenarios,
verify_real_awn) and the unmodified src/sensing functions, with the signal-processing
parameters read from the previous manifest (cli_args). Parity gates, all hard:
  * background noise floors equal to the previous manifest values;
  * per-chunk region counts equal to chunk_sensing_timeline.csv;
  * the set of energy-detected segments (scenario, elapsed_sec, region_idx, start/end)
    equal to awn_predictions.csv;
  * input_sha256 of every reconstructed AWN input equal to awn_predictions.csv;
  * clean AWN prediction equal to awn_predictions.csv.
Any parity failure stops the run before any attack is generated.

ATTACKS (selected AMC-only settings; production AttackAdapter interface)
-----------------------------------------------------------------------
  fgsm  eps=0.03 (single step)                                  attack_params={}
  pgd   eps=0.03, attack_params={alpha: 0.0075, steps: 7, random_start: True}
  cw    cw_c=1.0, cw_steps=15, cw_lr=0.01, attack_params={kappa: 0.0}
  ead   attack_params={binary_search_steps: 5, max_iterations: 10, lr: 0.01,
        initial_const: 1e-3, beta: 1e-3, kappa: 0, abort_early: True}
        (torchattacks.EADL1; eps is passed but not accepted by EADL1 and therefore ignored)
These are byte-for-byte the profile builders of experiments/benchmark_reduced_iteration_attacks_vm.py
(imported, not retyped) and are cross-checked against
results/reduced_iteration_attacks_pi5_20261106/profile_summary.csv and manifest.json.
AttackAdapter is constructed with its production defaults
(b1_pgd_bim_mkldnn_off=False, b1_mkldnn_off_extended=False); no backend toggle.

LABELS
------
Because reliable modulation ground truth is unavailable for the real-RF recording, the
clean AWN prediction is used only as the attack-generation label. Prediction change is
reported descriptively and is not treated as formal attack success.
(AttackAdapter.apply() takes no label argument: it computes
y_pred = argmax Model01Wrapper(minmax(x)) internally and uses it as the untargeted label.
This script recomputes that label outside the adapter with the same functions and checks
that it equals the clean AWN prediction for every segment.)

SEEDS
-----
attack_seed = run_cpu_full_matrix.derive_seed(base_seed, scenario, int(elapsed_sec),
region_idx, f"iss_real_rf|{attack}|{profile}") with base_seed from
configs/hailo_full_matrix.json; torch.manual_seed(attack_seed) before every attack call
(timed or warm-up). No wall-clock seeding.

READ-ONLY
---------
Raw IQ via np.memmap(mode="r") (through ChannelFrontEnd). Never writes outside
--output-dir, refuses an existing --output-dir.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as _dt
import hashlib
import io
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "experiments", REPO_ROOT / "external" / "adversarial-rf"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PREV_DIR = REPO_ROOT / "results" / "meeting_20261110" / "iss_awn"
PI5_ATTACK_DIR = REPO_ROOT / "results" / "reduced_iteration_attacks_pi5_20261106"
FORMAL_CONFIG = REPO_ROOT / "configs" / "hailo_full_matrix.json"
EXPECTED_CHECKPOINT_SHA256 = "8af0458f2570c465b5bb0ebad00817944f8171d888cd7cff1324ecb258820695"
EXPECTED_ADV_RF_COMMIT = "ced705ed861bde352841b0b8bd038a6449e0fa4d"
EXPECTED_AWN_COMMIT = "0b3d2b2d3d5d4761e73eb91e223844b4b8585b53"
CANDIDATE_SCENARIOS = ("drift_candidate", "burst_candidate")
SELECTED = (  # (group in the pi5 sweep, attack, profile id)
    ("fgsm", "fgsm", "eps0.03"),
    ("pgd", "pgd", "eps0.03_steps7"),
    ("cw", "cw", "c1_steps15_lr0.01"),
    ("ead_phase2", "ead", "bss5_maxit10"),
)
ALLOWED_ATTACKS = {"fgsm", "pgd", "cw", "ead"}
LABEL_STATEMENT = (
    "Because reliable modulation ground truth is unavailable for the real-RF recording, the clean "
    "AWN prediction is used only as the attack-generation label. Prediction change is reported "
    "descriptively and is not treated as formal attack success."
)

RESULT_FIELDS = [
    "scenario", "candidate_center_hz", "source_elapsed_sec", "chunk_index", "region_index",
    "segment_index", "stable_segment_id", "prev_segment_id", "selection_mode",
    "segment_start", "segment_end", "segment_start_elapsed_sec", "input_sha256",
    "clean_pred", "clean_pred_index", "clean_confidence",
    "attack", "attack_profile", "attack_group", "attack_generation_label", "attack_generation_label_index",
    "attack_generation_label_equals_clean_pred",
    "attacked_pred", "attacked_pred_index", "attacked_confidence", "attacked_prob_of_clean_pred",
    "confidence_delta", "pred_changed",
    "linf", "l2", "attack_iq_linf_normalized", "attack_latency_ms", "attack_latency_ns",
    "awn_backend", "attack_backend", "fallback_used", "finite", "status",
    "x_adv_shape", "x_adv_sha256", "original_unchanged", "mkldnn_enabled_after_call",
    "seed", "eps", "alpha", "steps", "random_start", "cw_c", "cw_kappa", "cw_lr",
    "ead_binary_search_steps", "ead_max_iterations", "ead_lr", "ead_initial_const", "ead_beta",
    "ead_kappa", "ead_abort_early",
]

_NULL = io.StringIO()
_LOG_FH = None


def log(msg: str) -> None:
    line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(_NULL):
        yield
    _NULL.seek(0)
    _NULL.truncate(0)


def sha256_bytes_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def run_cmd(cmd: List[str], cwd: Path = REPO_ROOT) -> str:
    try:
        return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # noqa: BLE001
        return f"<error: {exc}>"


def tree_hashes(root: Path, exclude: Optional[Path]) -> Dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and (exclude is None or exclude not in p.parents):
            out[str(p.relative_to(REPO_ROOT))] = sha256_bytes_file(p)
    return out


def protected_state(out_dir: Optional[Path]) -> dict:
    ckpt = REPO_ROOT / "external" / "adversarial-rf" / "2016.10a_AWN.pkl"
    return {
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "git_branch": run_cmd(["git", "branch", "--show-current"]),
        "git_status_short": run_cmd(["git", "status", "--short"]),
        "git_diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "diff"], cwd=REPO_ROOT)).hexdigest(),
        "git_diff_name_only": run_cmd(["git", "diff", "--name-only"]),
        "awn_submodule_head": run_cmd(["git", "-C", "external/AWN", "rev-parse", "HEAD"]),
        "awn_submodule_status": run_cmd(["git", "-C", "external/AWN", "status", "--porcelain"]),
        "adversarial_rf_head": run_cmd(["git", "-C", "external/adversarial-rf", "rev-parse", "HEAD"]),
        "adversarial_rf_status": run_cmd(["git", "-C", "external/adversarial-rf", "status", "--porcelain"]),
        "checkpoint_sha256": sha256_bytes_file(ckpt),
        "run_iss_real_rf_awn_py_sha256": sha256_bytes_file(REPO_ROOT / "experiments" / "run_iss_real_rf_awn.py"),
        "results_tree_sha256": tree_hashes(REPO_ROOT / "results", out_dir),
    }


def pctl(vals: List[float], q: float) -> Optional[float]:
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q)) if vals else None


def med(vals: List[float]) -> Optional[float]:
    return float(np.median(np.asarray(vals, dtype=np.float64))) if vals else None


def write_csv(path: Path, rows: List[dict], fields: List[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- profiles
def selected_profiles(bri) -> List[dict]:
    pool = (bri.fgsm_profiles() + bri.pgd_profiles() + bri.cw_profiles() + bri.ead_phase1_profiles()
            + bri.ead_phase2_profiles(10))
    out = []
    for group, attack, prof_id in SELECTED:
        hits = [p for p in pool if p["group"] == group and p["attack"] == attack and p["profile"] == prof_id]
        if len(hits) != 1:
            raise RuntimeError(f"selected profile {group}/{attack}/{prof_id} not found exactly once")
        out.append(hits[0])
    return out


def profile_param_columns(p: dict) -> dict:
    ap = p["attack_params"]
    a = p["attack"]
    return {
        "eps": p["eps"] if a in ("fgsm", "pgd") else None,
        "alpha": ap.get("alpha") if a == "pgd" else None,
        "steps": ap.get("steps") if a == "pgd" else (p["cw_steps"] if a == "cw" else (1 if a == "fgsm" else None)),
        "random_start": ap.get("random_start") if a == "pgd" else None,
        "cw_c": p["cw_c"] if a == "cw" else None,
        "cw_kappa": ap.get("kappa") if a == "cw" else None,
        "cw_lr": p["cw_lr"] if a == "cw" else None,
        "ead_binary_search_steps": ap.get("binary_search_steps") if a == "ead" else None,
        "ead_max_iterations": ap.get("max_iterations") if a == "ead" else None,
        "ead_lr": ap.get("lr") if a == "ead" else None,
        "ead_initial_const": ap.get("initial_const") if a == "ead" else None,
        "ead_beta": ap.get("beta") if a == "ead" else None,
        "ead_kappa": ap.get("kappa") if a == "ead" else None,
        "ead_abort_early": ap.get("abort_early") if a == "ead" else None,
    }


def check_profiles_against_pi5(profiles: List[dict]) -> Tuple[bool, List[dict]]:
    """Cross-check the imported profile builders against the pi5 reduced-iteration run outputs."""
    rows = {(r["group"], r["attack"], r["profile"]): r
            for r in csv.DictReader(open(PI5_ATTACK_DIR / "profile_summary.csv"))}
    mani = json.loads((PI5_ATTACK_DIR / "manifest.json").read_text())
    mat = mani["matrix"]
    expect = {
        "fgsm": {"eps": 0.03},
        "pgd": {"eps": 0.03, "alpha": 0.0075, "steps": 7, "random_start": True},
        "cw": {"c": 1.0, "kappa": 0.0, "lr": 0.01, "steps": 15},
        "ead": {"lr": 0.01, "initial_const": 1e-3, "beta": 1e-3, "kappa": 0, "abort_early": True,
                "binary_search_steps": 5, "max_iterations": 10},
    }
    report, ok = [], True
    for p in profiles:
        a, ap = p["attack"], p["attack_params"]
        r = rows.get((p["group"], a, p["profile"]))
        if a == "fgsm":
            actual = {"eps": p["eps"]}
        elif a == "pgd":
            actual = {"eps": p["eps"], "alpha": ap["alpha"], "steps": ap["steps"], "random_start": ap["random_start"]}
        elif a == "cw":
            actual = {"c": p["cw_c"], "kappa": ap["kappa"], "lr": p["cw_lr"], "steps": p["cw_steps"]}
        else:
            actual = {k: ap.get(k) for k in expect["ead"]}
        match_expected = actual == expect[a]
        in_pi5 = r is not None and r["status"] == "COMPLETE"
        pi5_cols_ok = in_pi5
        if in_pi5:
            if a in ("fgsm", "pgd"):
                pi5_cols_ok &= math.isclose(float(r["eps"]), p["eps"])
            if a == "pgd":
                pi5_cols_ok &= math.isclose(float(r["alpha"]), ap["alpha"]) and int(r["steps"]) == ap["steps"]
                pi5_cols_ok &= mat["pgd"]["random_start"] is True and math.isclose(mat["pgd"]["alpha"], ap["alpha"])
            if a == "cw":
                pi5_cols_ok &= (int(r["steps"]) == p["cw_steps"] and math.isclose(float(r["cw_c"]), p["cw_c"])
                                and math.isclose(float(r["cw_lr"]), p["cw_lr"]) and mat["cw"]["kappa"] == ap["kappa"])
            if a == "ead":
                pi5_cols_ok &= (int(r["binary_search_steps"]) == ap["binary_search_steps"]
                                and int(r["max_iterations"]) == ap["max_iterations"])
                for k in ("lr", "initial_const", "beta", "kappa", "abort_early"):
                    pi5_cols_ok &= mat["ead_phase2"][k] == ap[k]
        ok &= bool(match_expected and pi5_cols_ok)
        report.append({"group": p["group"], "attack": a, "profile": p["profile"], "params": actual,
                       "matches_research_selection": match_expected, "present_in_pi5_sweep": in_pi5,
                       "matches_pi5_profile_summary_and_manifest": bool(pi5_cols_ok)})
    return ok, report


# --------------------------------------------------------------------------- reconstruction
def reconstruct_scenario(rf, frontend, sc, cli, chunk_times: List[float]) -> Tuple[List[dict], List[dict]]:
    """Same per-chunk detection/alignment calls, in the same order and with the same arguments, as
    run_iss_real_rf_awn.process_chunk; returns energy-detected segments (complex) and chunk records."""
    from src.sensing.energy_detection import energy_detect, filter_by_min_length, mask_to_regions, merge_close_regions
    from src.sensing.segmentation import select_aligned_segments

    segs, chunks = [], []
    for t in chunk_times:
        chunk_index = int(round(t - sc.t_start))
        z, cmeta = frontend.chunk(t, sc.candidate_hz)
        mask = energy_detect(z, window=cli["sensing_window"], threshold_factor=cli["threshold_factor"],
                             noise_floor=sc.noise_floor)
        regions_raw = merge_close_regions(mask_to_regions(mask), cli["merge_gap"])
        try:
            kept = filter_by_min_length(regions_raw, cli["min_region_len"])
        except RuntimeError:
            kept = []
        n_seg = 0
        if kept:
            segments, sel_meta = select_aligned_segments(z, kept, rf.AWN_SEG_LEN, policy=cli["alignment_policy"],
                                                         hop=cli["segment_hop"])
            n_seg = int(segments.shape[0])
            for si in range(n_seg):
                m = sel_meta[si]
                segs.append({"scenario": sc.name, "elapsed_sec": float(t), "chunk_index": chunk_index,
                             "region_idx": int(m["region_idx"]),
                             "segment_start": int(m["selected_segment_start"]),
                             "segment_end": int(m["selected_segment_end"]),
                             "seg": np.array(segments[si], dtype=np.complex64)})
        chunks.append({"scenario": sc.name, "elapsed_sec": float(t), "occupied_samples": int(mask.sum()),
                       "region_count_raw": len(regions_raw), "region_count_kept": len(kept),
                       "segment_count_detected": n_seg})
        log(f"[reconstruct] {sc.name} t={t:.0f}s regions_kept={len(kept)} segs={n_seg}")
    return segs, chunks


# --------------------------------------------------------------------------- main
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--smoke-only", action="store_true",
                    help="Reconstruct only the first previously-detected chunk of each candidate scenario, run "
                         "the smoke gates and time all four attacks on up to --smoke-timing-segments segments.")
    ap.add_argument("--smoke-timing-segments", type=int, default=5)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--interop-threads", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=1, help="untimed attack calls per scenario x profile")
    ap.add_argument("--confidence-parity-tol", type=float, default=1e-6)
    ap.add_argument("--skip-raw-hash", action="store_true", help="(smoke aid) skip the streamed raw IQ hash")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    global _LOG_FH
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; refusing to reuse or overwrite an output directory")
    out_dir_preexisted = False
    out_dir.mkdir(parents=True)
    _LOG_FH = open(out_dir / "run.log", "w")
    t_run0 = time.perf_counter()
    started_at = _dt.datetime.now().isoformat()

    import torch
    import torchattacks as ta
    torch.set_num_interop_threads(args.interop_threads)
    torch.set_num_threads(args.torch_threads)

    import run_iss_real_rf_awn as rf
    import benchmark_reduced_iteration_attacks_vm as bri
    import run_cpu_full_matrix as formal
    from src.adapters import attack_adapter as am
    from src.adapters.attack_adapter import AttackAdapter
    from src.adapters.awn_adapter import AWNModelAdapter

    checks: Dict[str, bool] = {}
    info: Dict[str, object] = {}
    fatal: Optional[str] = None

    log(f"mode={'smoke-only' if args.smoke_only else 'full'} out_dir={out_dir}")
    log("snapshotting protected state ...")
    prot_before = protected_state(out_dir)

    prev_manifest = json.loads((PREV_DIR / "manifest.json").read_text())
    cli = prev_manifest["cli_args"]
    prev_rows = list(csv.DictReader(open(PREV_DIR / "awn_predictions.csv")))
    prev_chunks = list(csv.DictReader(open(PREV_DIR / "chunk_sensing_timeline.csv")))
    prev_calib = prev_manifest["sensing"]["calibration"]

    # ---- signal-processing parameters: previous manifest values, compared with script defaults
    rf_defaults = vars(rf.build_arg_parser().parse_args(["--output-dir", "x"]))
    sp_keys = ["iq_path", "capture_center_hz", "sample_rate_in", "sample_rate_out", "passband_hz", "fir_numtaps",
               "sensing_window", "threshold_factor", "min_region_len", "merge_gap", "alignment_policy",
               "segment_hop", "awn_preprocess", "checkpoint"]
    sp_used = {k: cli[k] for k in sp_keys}
    sp_diff = {k: {"manifest": cli[k], "script_default": rf_defaults[k]} for k in sp_keys if cli[k] != rf_defaults[k]}
    checks["signal_processing_params_from_previous_manifest"] = not sp_diff
    info["signal_processing_params"] = sp_used
    info["signal_processing_param_differences_manifest_vs_script_default"] = sp_diff
    log(f"signal-processing params (from previous manifest): {sp_used}")

    iq_path = REPO_ROOT / cli["iq_path"]
    checks["real_raw_iq_exists"] = iq_path.is_file()
    iq_stat_before = os.stat(iq_path)
    ckpt = REPO_ROOT / cli["checkpoint"]

    # ---- environment / backends
    env = {
        "hostname": platform.node(), "platform": platform.platform(), "machine": platform.machine(),
        "python": sys.version, "python_executable": sys.executable, "numpy": np.__version__,
        "torch": torch.__version__, "torchattacks": getattr(ta, "__version__", None),
        "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
        "mkldnn_enabled_default": bool(torch._C._get_mkldnn_enabled()),
        "loadavg_at_start": open("/proc/loadavg").read().strip(),
    }
    try:
        import scipy
        env["scipy"] = scipy.__version__
    except Exception:  # noqa: BLE001
        env["scipy"] = None
    try:
        env["cpu_temp_at_start"] = run_cmd(["vcgencmd", "measure_temp"])
    except Exception:  # noqa: BLE001
        pass
    log(f"env: torch {env['torch']} threads {env['torch_num_threads']}/{env['torch_num_interop_threads']} "
        f"torchattacks {env['torchattacks']} mkldnn_enabled={env['mkldnn_enabled_default']}")

    checks["checkpoint_hash_match"] = prot_before["checkpoint_sha256"] == EXPECTED_CHECKPOINT_SHA256
    checks["adversarial_rf_at_pin"] = prot_before["adversarial_rf_head"] == EXPECTED_ADV_RF_COMMIT
    checks["awn_submodule_at_pin"] = prot_before["awn_submodule_head"] == EXPECTED_AWN_COMMIT
    checks["torchattacks_3_5_1"] = env["torchattacks"] == "3.5.1"

    awn = AWNModelAdapter(str(ckpt), device="cpu")
    try:
        awn_info = rf.verify_real_awn(awn, ckpt)
        checks["real_awn_loaded"] = True
    except Exception as exc:  # noqa: BLE001
        awn_info = {"error": str(exc)}
        checks["real_awn_loaded"] = False
    with quiet():
        adapter = AttackAdapter(awn_model=awn.model, device="cpu")
    checks["real_attack_backend"] = (adapter.status == "ok" and adapter.backend_name == am._REAL_ATTACK_SOURCE
                                     and am._import_error is None)
    checks["mkldnn_toggles_default_false"] = (adapter.b1_pgd_bim_mkldnn_off is False
                                              and adapter.b1_mkldnn_off_extended is False)
    info["attack_adapter"] = {"backend": adapter.backend_name, "status": adapter.status,
                              "b1_pgd_bim_mkldnn_off": adapter.b1_pgd_bim_mkldnn_off,
                              "b1_mkldnn_off_extended": adapter.b1_mkldnn_off_extended,
                              "legacy_backend_toggle_used": False,
                              "constructor_call": "AttackAdapter(awn_model=awn.model, device='cpu')"}

    profiles = selected_profiles(bri)
    checks["four_attacks_present"] = sorted(p["attack"] for p in profiles) == sorted(ALLOWED_ATTACKS)
    checks["only_four_selected_attacks"] = {p["attack"] for p in profiles} <= ALLOWED_ATTACKS and len(profiles) == 4
    params_ok, params_report = check_profiles_against_pi5(profiles)
    checks["attack_params_match_selected_profiles"] = params_ok
    info["attack_profiles"] = params_report

    cfg = json.loads(FORMAL_CONFIG.read_text())
    base_seed = int(cfg["sensing"]["base_seed"])

    core_pre = ["real_raw_iq_exists", "checkpoint_hash_match", "real_awn_loaded", "real_attack_backend",
                "mkldnn_toggles_default_false", "four_attacks_present", "only_four_selected_attacks",
                "attack_params_match_selected_profiles", "signal_processing_params_from_previous_manifest",
                "adversarial_rf_at_pin", "awn_submodule_at_pin", "torchattacks_3_5_1"]
    if not all(checks[k] for k in core_pre):
        fatal = f"pre-run gate failed: {[k for k in core_pre if not checks[k]]}"

    # ---- stage 1: background noise-floor calibration (same method, same channels)
    scenarios = {s.name: s for s in rf.default_scenarios()}
    frontend = None
    if fatal is None:
        with quiet():
            frontend = rf.ChannelFrontEnd(iq_path=iq_path, fs_in=cli["sample_rate_in"], fc_hz=cli["capture_center_hz"],
                                          fs_out=cli["sample_rate_out"], passband_hz=cli["passband_hz"],
                                          numtaps=cli["fir_numtaps"])
        calib = {}
        for name in ("background_drift_candidate", "background_burst_candidate"):
            sc = scenarios[name]
            floors = []
            for k in range(int(round(sc.t_end - sc.t_start))):
                z, _ = frontend.chunk(sc.t_start + k, sc.candidate_hz)
                floors.append(rf.windowed_power_median(z, cli["sensing_window"]))
            calib[name] = float(np.median(floors))
            log(f"[calibrate] {name}: {calib[name]:.12e} (previous {prev_calib[name]['noise_floor_linear_power']:.12e})")
        for sc in scenarios.values():
            sc.noise_floor = calib[sc.noise_floor_from]
        checks["noise_floor_parity_with_previous_run"] = all(
            calib[n] == prev_calib[n]["noise_floor_linear_power"] for n in calib)
        info["noise_floor_calibration"] = {
            n: {"recomputed": calib[n], "previous_manifest": prev_calib[n]["noise_floor_linear_power"],
                "method": "median over 1-s chunks of rf.windowed_power_median (same as previous round)",
                "background_window_sec": [scenarios[n].t_start, scenarios[n].t_end]} for n in calib}
        info["noise_floor_assignment"] = {n: scenarios[n].noise_floor_from for n in CANDIDATE_SCENARIOS}
        if not checks["noise_floor_parity_with_previous_run"]:
            fatal = "noise-floor parity failed"

    # ---- stage 2: reconstruct candidate segments + clean inference + parity
    prev_by_key = {}
    for r in prev_rows:
        if r["scenario"] in CANDIDATE_SCENARIOS and r["selection_mode"] == "energy_detected":
            prev_by_key[(r["scenario"], float(r["elapsed_sec"]), int(r["region_idx"]))] = r
    segments: List[dict] = []
    chunk_recs: List[dict] = []
    if fatal is None:
        for name in CANDIDATE_SCENARIOS:
            sc = scenarios[name]
            all_t = [sc.t_start + k for k in range(int(round(sc.t_end - sc.t_start)))]
            if args.smoke_only:
                det_t = sorted({k[1] for k in prev_by_key if k[0] == name})
                all_t = det_t[:1]
            s, c = reconstruct_scenario(rf, frontend, sc, cli, all_t)
            segments += s
            chunk_recs += c

        prev_chunk_map = {(r["scenario"], float(r["elapsed_sec"])): r for r in prev_chunks}
        chunk_mismatch = [c for c in chunk_recs if (
            int(prev_chunk_map[(c["scenario"], c["elapsed_sec"])]["region_count_kept"]) != c["region_count_kept"]
            or int(prev_chunk_map[(c["scenario"], c["elapsed_sec"])]["occupied_samples"]) != c["occupied_samples"]
            or int(prev_chunk_map[(c["scenario"], c["elapsed_sec"])]["segment_count_detected"]) != c["segment_count_detected"])]
        checks["chunk_sensing_parity_with_previous_run"] = not chunk_mismatch

        conf_diffs, n_sha_mismatch, n_pred_mismatch, missing = [], 0, 0, 0
        for s in segments:
            x = rf.build_awn_input(s["seg"], cli["awn_preprocess"])
            s["x"] = x
            pred, conf, probs, meta, _ms = rf.infer_one(awn, x)
            s.update(clean_pred_index=pred, clean_pred=rf.CLASS_NAMES[pred], clean_confidence=conf,
                     clean_probs=probs, awn_backend=meta["awn_backend"], awn_status=meta["awn_status"],
                     input_sha256=rf.sha256_array(x))
            p = prev_by_key.get((s["scenario"], s["elapsed_sec"], s["region_idx"]))
            if p is None:
                missing += 1
                s["parity"] = False
                continue
            sha_ok = p["input_sha256"] == s["input_sha256"]
            pos_ok = int(p["segment_start"]) == s["segment_start"] and int(p["segment_end"]) == s["segment_end"]
            pred_ok = p["predicted_modulation"] == s["clean_pred"]
            cd = abs(float(p["confidence"]) - conf)
            conf_diffs.append(cd)
            n_sha_mismatch += (not sha_ok) or (not pos_ok)
            n_pred_mismatch += not pred_ok
            s.update(prev_segment_id=int(p["segment_id"]), prev_confidence=float(p["confidence"]),
                     prev_input_sha256=p["input_sha256"], input_sha256_match=sha_ok, segment_position_match=pos_ok,
                     clean_pred_match=pred_ok, clean_confidence_abs_diff=cd,
                     parity=bool(sha_ok and pos_ok and pred_ok and cd <= args.confidence_parity_tol))
        expected_keys = {k for k in prev_by_key if (not args.smoke_only)
                         or k[1] in {c["elapsed_sec"] for c in chunk_recs if c["scenario"] == k[0]}}
        got_keys = {(s["scenario"], s["elapsed_sec"], s["region_idx"]) for s in segments}
        checks["deterministic_selection"] = got_keys == expected_keys and missing == 0
        checks["clean_prediction_parity_with_previous_run"] = (
            bool(segments) and all(s.get("parity") for s in segments) and missing == 0)
        checks["input_shape_all_1x2x128"] = all(tuple(s["x"].shape) == (1, 2, 128) for s in segments)
        info["clean_parity"] = {
            "segments_reconstructed": len(segments),
            "segments_expected_from_previous_csv": len(expected_keys),
            "input_sha256_or_position_mismatch": n_sha_mismatch,
            "clean_pred_mismatch": n_pred_mismatch,
            "missing_in_previous_csv": missing,
            "clean_confidence_max_abs_diff": max(conf_diffs) if conf_diffs else None,
            "confidence_tolerance": args.confidence_parity_tol,
            "chunk_level_mismatches": len(chunk_mismatch),
            "chunks_compared": len(chunk_recs),
        }
        log(f"[parity] {info['clean_parity']}")
        if not (checks["clean_prediction_parity_with_previous_run"] and checks["deterministic_selection"]
                and checks["chunk_sensing_parity_with_previous_run"] and checks["input_shape_all_1x2x128"]):
            fatal = "clean parity with the previous run failed; no attack generated"

    # ---- attack-generation label (recomputed with the adapter's own functions, outside the adapter)
    def attack_generation_label(x: np.ndarray) -> int:
        wm = adapter.wrapped_model
        try:
            x_ta, a, b = am._iq_to_ta_input_minmax(torch.from_numpy(x))
            wm.set_minmax(a, b)
            with torch.no_grad():
                return int(wm(x_ta).argmax(dim=1).item())
        finally:
            wm.eval()
            wm.clear_minmax()

    def seed_for(s: dict, prof: dict) -> int:
        return formal.derive_seed(base_seed, s["scenario"], int(s["elapsed_sec"]), s["region_idx"],
                                  f"iss_real_rf|{prof['attack']}|{prof['profile']}")

    mk_default = env["mkldnn_enabled_default"]

    def attack_call(s: dict, prof: dict) -> dict:
        seed = seed_for(s, prof)
        x = s["x"]
        x_before_sha = rf.sha256_array(x)
        torch.manual_seed(seed)
        with quiet():
            t0 = time.perf_counter_ns()
            x_adv, meta = adapter.apply(x, attack=prof["attack"], eps=prof["eps"], temperature=1.0, seed=seed,
                                        diagnostics=False, cw_c=prof["cw_c"], cw_steps=prof["cw_steps"],
                                        cw_lr=prof["cw_lr"], attack_params=dict(prof["attack_params"]))
            dt = time.perf_counter_ns() - t0
        mk_after = bool(torch._C._get_mkldnn_enabled())
        fallback = meta.get("attack_status") != "ok" or meta.get("attack_backend") != am._REAL_ATTACK_SOURCE
        finite = bool(np.isfinite(x_adv).all())
        status = "ok"
        if fallback:
            status = "fallback"
        elif not finite:
            status = "nonfinite"
        elif tuple(x_adv.shape) != tuple(x.shape):
            status = "bad_shape"
        att_pred = att_conf = att_prob_clean = None
        att_backend = None
        if status == "ok":
            att_pred, att_conf, att_probs, ameta, _ = rf.infer_one(awn, x_adv)
            att_prob_clean = float(att_probs[s["clean_pred_index"]])
            att_backend = ameta["awn_backend"]
        delta = (x_adv - x).astype(np.float64)
        lin = meta.get("attack_iq_linf_normalized")
        return {
            "seed": seed, "x_adv": x_adv, "latency_ns": dt, "fallback": fallback, "finite": finite, "status": status,
            "attacked_pred_index": att_pred, "attacked_confidence": att_conf, "attacked_prob_of_clean_pred": att_prob_clean,
            "attacked_awn_backend": att_backend,
            "attack_backend": meta.get("attack_backend"), "linf": float(np.max(np.abs(delta))),
            "l2": float(np.linalg.norm(delta)),
            "attack_iq_linf_normalized": float(lin[0]) if lin is not None else None,
            "original_unchanged": rf.sha256_array(x) == x_before_sha == s["input_sha256"],
            "mk_after": mk_after, "mk_restored": mk_after == mk_default,
            "x_adv_sha256": rf.sha256_array(x_adv), "x_adv_shape": list(x_adv.shape),
        }

    # ---- stage 3: smoke gates (first segment of each candidate scenario, all four attacks)
    smoke = {"rows": []}
    if fatal is None:
        for name in CANDIDATE_SCENARIOS:
            seg_s = [s for s in segments if s["scenario"] == name]
            if not seg_s:
                fatal = f"smoke: no segment for {name}"
                break
            s = seg_s[0]
            lab = attack_generation_label(s["x"])
            for prof in profiles:
                r = attack_call(s, prof)
                smoke["rows"].append({
                    "scenario": name, "elapsed_sec": s["elapsed_sec"], "region_idx": s["region_idx"],
                    "attack": prof["attack"], "profile": prof["profile"], "status": r["status"],
                    "fallback": r["fallback"], "finite": r["finite"], "x_adv_shape": r["x_adv_shape"],
                    "original_unchanged": r["original_unchanged"], "mkldnn_restored": r["mk_restored"],
                    "attack_backend": r["attack_backend"], "attacked_awn_backend": r["attacked_awn_backend"],
                    "attack_generation_label": rf.CLASS_NAMES[lab], "clean_pred": s["clean_pred"],
                    "label_equals_clean_pred": lab == s["clean_pred_index"],
                    "clean_pred_reproducible": rf.infer_one(awn, s["x"])[0] == s["clean_pred_index"],
                    "latency_ms": r["latency_ns"] / 1e6,
                    "pred_changed": (r["attacked_pred_index"] != s["clean_pred_index"]) if r["status"] == "ok" else None,
                    "linf": r["linf"], "l2": r["l2"]})
                log(f"[smoke] {name} {prof['attack']}/{prof['profile']} status={r['status']} "
                    f"lat={r['latency_ns']/1e6:.2f}ms linf={r['linf']:.3e}")
        sr = smoke["rows"]
        smoke_ok = (fatal is None and len(sr) == 8
                    and all(r["status"] == "ok" and not r["fallback"] and r["finite"] and r["x_adv_shape"] == [1, 2, 128]
                            and r["original_unchanged"] and r["mkldnn_restored"] and r["label_equals_clean_pred"]
                            and r["clean_pred_reproducible"]
                            and r["attack_backend"] == am._REAL_ATTACK_SOURCE
                            and r["attacked_awn_backend"] == rf._REAL_MODEL_SOURCE for r in sr)
                    and {r["attack"] for r in sr} == ALLOWED_ATTACKS)
        checks["smoke_passed"] = bool(smoke_ok)
        if not smoke_ok and fatal is None:
            fatal = "smoke gate failed"

    # ---- smoke-only timing estimate
    if args.smoke_only and fatal is None:
        timing = {}
        for name in CANDIDATE_SCENARIOS:
            seg_s = [s for s in segments if s["scenario"] == name][: args.smoke_timing_segments]
            for prof in profiles:
                lats = [attack_call(s, prof)["latency_ns"] / 1e6 for s in seg_s]
                timing.setdefault(prof["attack"], []).extend(lats)
        n_prev = {n: sum(1 for k in prev_by_key if k[0] == n) for n in CANDIDATE_SCENARIOS}
        n_total = sum(n_prev.values())
        est = {a: {"median_ms": med(v), "max_ms": max(v), "n_timed": len(v),
                   "estimated_full_run_s": med(v) * n_total / 1000.0} for a, v in timing.items()}
        smoke["timing"] = est
        smoke["eligible_segments_previous_run"] = n_prev
        smoke["estimated_total_attack_time_s"] = sum(e["estimated_full_run_s"] for e in est.values())
        log(f"[smoke-timing] eligible={n_prev} estimate={json.dumps(est)}")

    # ---- stage 4: formal run (all eligible segments, all four attacks)
    results: List[dict] = []
    adv_store: Dict[str, List[np.ndarray]] = {p["attack"]: [] for p in profiles}
    label_mismatch = 0
    if fatal is None and not args.smoke_only:
        for s in segments:
            s["attack_generation_label_index"] = attack_generation_label(s["x"])
            label_mismatch += s["attack_generation_label_index"] != s["clean_pred_index"]
        checks["attack_generation_label_equals_clean_pred"] = label_mismatch == 0
        for name in CANDIDATE_SCENARIOS:
            seg_s = [s for s in segments if s["scenario"] == name]
            for prof in profiles:
                for _ in range(args.warmup):
                    attack_call(seg_s[0], prof)  # untimed warm-up, discarded
                t_prof = time.perf_counter()
                for i, s in enumerate(seg_s):
                    r = attack_call(s, prof)
                    adv_store[prof["attack"]].append(r["x_adv"][0])
                    ok = r["status"] == "ok"
                    results.append({
                        "scenario": name, "candidate_center_hz": scenarios[name].candidate_hz,
                        "source_elapsed_sec": s["elapsed_sec"], "chunk_index": s["chunk_index"],
                        "region_index": s["region_idx"], "segment_index": i,
                        "stable_segment_id": f"{name}|t{int(s['elapsed_sec']):04d}|r{s['region_idx']:03d}",
                        "prev_segment_id": s["prev_segment_id"], "selection_mode": "energy_detected",
                        "segment_start": s["segment_start"], "segment_end": s["segment_end"],
                        "segment_start_elapsed_sec": s["elapsed_sec"] + s["segment_start"] / float(cli["sample_rate_out"]),
                        "input_sha256": s["input_sha256"],
                        "clean_pred": s["clean_pred"], "clean_pred_index": s["clean_pred_index"],
                        "clean_confidence": s["clean_confidence"],
                        "attack": prof["attack"], "attack_profile": prof["profile"], "attack_group": prof["group"],
                        "attack_generation_label": rf.CLASS_NAMES[s["attack_generation_label_index"]],
                        "attack_generation_label_index": s["attack_generation_label_index"],
                        "attack_generation_label_equals_clean_pred": s["attack_generation_label_index"] == s["clean_pred_index"],
                        "attacked_pred": rf.CLASS_NAMES[r["attacked_pred_index"]] if ok else None,
                        "attacked_pred_index": r["attacked_pred_index"],
                        "attacked_confidence": r["attacked_confidence"],
                        "attacked_prob_of_clean_pred": r["attacked_prob_of_clean_pred"],
                        "confidence_delta": (r["attacked_confidence"] - s["clean_confidence"]) if ok else None,
                        "pred_changed": (r["attacked_pred_index"] != s["clean_pred_index"]) if ok else None,
                        "linf": r["linf"], "l2": r["l2"], "attack_iq_linf_normalized": r["attack_iq_linf_normalized"],
                        "attack_latency_ms": r["latency_ns"] / 1e6, "attack_latency_ns": r["latency_ns"],
                        "awn_backend": r["attacked_awn_backend"] if ok else s["awn_backend"],
                        "attack_backend": r["attack_backend"], "fallback_used": r["fallback"], "finite": r["finite"],
                        "status": r["status"], "x_adv_shape": str(r["x_adv_shape"]), "x_adv_sha256": r["x_adv_sha256"],
                        "original_unchanged": r["original_unchanged"], "mkldnn_enabled_after_call": r["mk_after"],
                        "seed": r["seed"], **profile_param_columns(prof),
                    })
                log(f"[attack] {name} {prof['attack']}/{prof['profile']}: {len(seg_s)} segments "
                    f"({time.perf_counter() - t_prof:.1f}s)")

    # ---- outputs
    def summarize() -> List[dict]:
        out = []
        for name in CANDIDATE_SCENARIOS:
            for prof in profiles:
                rs = [r for r in results if r["scenario"] == name and r["attack"] == prof["attack"]]
                ok = [r for r in rs if r["status"] == "ok"]
                nseg = len({r["stable_segment_id"] for r in rs})
                n_ch = sum(1 for r in ok if r["pred_changed"])
                out.append({
                    "scenario": name, "candidate_center_hz": scenarios[name].candidate_hz,
                    "attack": prof["attack"], "attack_profile": prof["profile"],
                    "n_segments": nseg, "n_attack_calls": len(rs), "n_ok": len(ok), "n_failed": len(rs) - len(ok),
                    "n_pred_changed": n_ch, "pred_changed_pct": (100.0 * n_ch / len(ok)) if ok else None,
                    "clean_confidence_median": med([r["clean_confidence"] for r in ok]),
                    "attacked_confidence_median": med([r["attacked_confidence"] for r in ok]),
                    "confidence_delta_median": med([r["confidence_delta"] for r in ok]),
                    "attacked_prob_of_clean_pred_median": med([r["attacked_prob_of_clean_pred"] for r in ok]),
                    "linf_median": med([r["linf"] for r in ok]), "linf_p95": pctl([r["linf"] for r in ok], 95),
                    "l2_median": med([r["l2"] for r in ok]), "l2_p95": pctl([r["l2"] for r in ok], 95),
                    "latency_median_ms": med([r["attack_latency_ms"] for r in rs]),
                    "latency_p95_ms": pctl([r["attack_latency_ms"] for r in rs], 95),
                    "latency_mean_ms": float(np.mean([r["attack_latency_ms"] for r in rs])) if rs else None,
                    "fallback_count": sum(1 for r in rs if r["fallback_used"]),
                    "invalid_or_nonfinite_count": sum(1 for r in rs if (not r["finite"]) or r["status"] in ("nonfinite", "bad_shape")),
                    "attacked_pred_distribution": json.dumps(dict(sorted(
                        {c: sum(1 for r in ok if r["attacked_pred"] == c) for c in {r["attacked_pred"] for r in ok}}.items(),
                        key=lambda kv: (-kv[1], kv[0])))),
                })
        return out

    summary_rows = summarize() if results else []
    if results:
        write_csv(out_dir / "attack_results.csv", results, RESULT_FIELDS)
        write_csv(out_dir / "attack_summary.csv", summary_rows, list(summary_rows[0].keys()))
    seg_fields = ["scenario", "candidate_center_hz", "stable_segment_id", "source_elapsed_sec", "chunk_index",
                  "region_index", "segment_start", "segment_end", "selection_mode", "noise_floor_from",
                  "external_noise_floor", "input_sha256", "prev_input_sha256", "input_sha256_match",
                  "segment_position_match", "prev_segment_id", "clean_pred", "prev_clean_pred", "clean_pred_match",
                  "clean_confidence", "prev_confidence", "clean_confidence_abs_diff", "parity",
                  "attack_generation_label", "awn_backend", "awn_input_shape"]
    seg_rows = []
    for s in segments:
        p = prev_by_key.get((s["scenario"], s["elapsed_sec"], s["region_idx"]), {})
        seg_rows.append({
            "scenario": s["scenario"], "candidate_center_hz": scenarios[s["scenario"]].candidate_hz,
            "stable_segment_id": f"{s['scenario']}|t{int(s['elapsed_sec']):04d}|r{s['region_idx']:03d}",
            "source_elapsed_sec": s["elapsed_sec"], "chunk_index": s["chunk_index"], "region_index": s["region_idx"],
            "segment_start": s["segment_start"], "segment_end": s["segment_end"], "selection_mode": "energy_detected",
            "noise_floor_from": scenarios[s["scenario"]].noise_floor_from,
            "external_noise_floor": scenarios[s["scenario"]].noise_floor,
            "input_sha256": s.get("input_sha256"), "prev_input_sha256": s.get("prev_input_sha256"),
            "input_sha256_match": s.get("input_sha256_match"), "segment_position_match": s.get("segment_position_match"),
            "prev_segment_id": s.get("prev_segment_id"), "clean_pred": s.get("clean_pred"),
            "prev_clean_pred": p.get("predicted_modulation"), "clean_pred_match": s.get("clean_pred_match"),
            "clean_confidence": s.get("clean_confidence"), "prev_confidence": s.get("prev_confidence"),
            "clean_confidence_abs_diff": s.get("clean_confidence_abs_diff"), "parity": s.get("parity"),
            "attack_generation_label": (rf.CLASS_NAMES[s["attack_generation_label_index"]]
                                        if "attack_generation_label_index" in s else None),
            "awn_backend": s.get("awn_backend"), "awn_input_shape": str(list(s["x"].shape)) if "x" in s else None,
        })
    write_csv(out_dir / "segment_manifest.csv", seg_rows, seg_fields)

    if results:
        keys = np.array([f"{s['scenario']}|t{int(s['elapsed_sec']):04d}|r{s['region_idx']:03d}" for s in segments])
        order_check = [r["stable_segment_id"] for r in results if r["attack"] == "fgsm"]
        if list(keys) != order_check:
            raise RuntimeError("segment order mismatch while writing selected_segments.npz")
        np.savez_compressed(out_dir / "selected_segments.npz", stable_segment_id=keys,
                            x_clean=np.stack([s["x"][0] for s in segments]).astype(np.float32),
                            **{f"x_adv_{a}": np.stack(v).astype(np.float32) for a, v in adv_store.items()})

    # clean control: read-only summary of the previous round's background clean predictions
    clean_ctrl = []
    for name in ("background_drift_candidate", "background_burst_candidate") + CANDIDATE_SCENARIOS:
        for mode in ("energy_detected", "fixed_reference"):
            rs = [r for r in prev_rows if r["scenario"] == name and r["selection_mode"] == mode]
            dist = {}
            for r in rs:
                dist[r["predicted_modulation"]] = dist.get(r["predicted_modulation"], 0) + 1
            clean_ctrl.append({"scenario": name, "selection_mode": mode, "n_segments": len(rs),
                               "predicted_class_distribution": json.dumps(dict(sorted(dist.items(), key=lambda kv: (-kv[1], kv[0])))),
                               "confidence_median": med([float(r["confidence"]) for r in rs]),
                               "attacked_this_round": name in CANDIDATE_SCENARIOS and mode == "energy_detected",
                               "source": "results/meeting_20261110/iss_awn/awn_predictions.csv (read-only)"})
    write_csv(out_dir / "clean_control_summary.csv", clean_ctrl, list(clean_ctrl[0].keys()))

    # ---- validation
    if results:
        checks["fallback_count_zero"] = all(not r["fallback_used"] for r in results)
        checks["no_nan_inf"] = all(r["finite"] for r in results)
        checks["attacked_shape_unchanged"] = all(r["x_adv_shape"] == "[1, 2, 128]" for r in results)
        checks["original_segment_unchanged"] = all(r["original_unchanged"] for r in results)
        checks["mkldnn_state_restored_every_call"] = all(r["mkldnn_enabled_after_call"] == mk_default for r in results)
        checks["all_calls_ok"] = all(r["status"] == "ok" for r in results)
        expect_calls = len(segments) * len(profiles)
        checks["result_matrix_complete"] = len(results) == expect_calls
        checks["deterministic_seed_strategy"] = all(
            r["seed"] == formal.derive_seed(base_seed, r["scenario"], int(r["source_elapsed_sec"]), r["region_index"],
                                            f"iss_real_rf|{r['attack']}|{r['attack_profile']}") for r in results)
        hdrs = [h.lower() for h in RESULT_FIELDS] + [h.lower() for h in (summary_rows[0].keys() if summary_rows else [])]
        checks["no_true_label_claim"] = not any(("true_label" in h) or ("accuracy" in h) or (h == "attack_success")
                                                or ("clean_correct" in h) for h in hdrs)
        checks["no_asr_claim"] = not any("asr" in h.split("_") or h.startswith("asr") for h in hdrs)
    else:
        for k in ("fallback_count_zero", "no_nan_inf", "deterministic_seed_strategy", "no_true_label_claim",
                  "no_asr_claim"):
            checks.setdefault(k, False if not args.smoke_only else checks.get("smoke_passed", False))

    iq_stat_after = os.stat(iq_path)
    raw_sha = None
    if not args.skip_raw_hash:
        log("streaming SHA-256 of the raw IQ (read-only) ...")
        raw_sha = sha256_bytes_file(iq_path)
    checks["raw_iq_unchanged"] = (iq_stat_before.st_size == iq_stat_after.st_size
                                  and iq_stat_before.st_mtime_ns == iq_stat_after.st_mtime_ns
                                  and (raw_sha is None or raw_sha == prev_manifest["capture"]["file_sha256_streamed"]))
    prot_after = protected_state(out_dir)
    prot_keys = ["git_head", "git_branch", "git_diff_sha256", "git_diff_name_only", "awn_submodule_head",
                 "awn_submodule_status", "adversarial_rf_head", "adversarial_rf_status", "checkpoint_sha256",
                 "run_iss_real_rf_awn_py_sha256"]
    checks["protected_paths_unchanged"] = all(prot_before[k] == prot_after[k] for k in prot_keys)
    checks["existing_results_not_overwritten"] = (not out_dir_preexisted
                                                  and prot_before["results_tree_sha256"] == prot_after["results_tree_sha256"])

    core = ["real_raw_iq_exists", "raw_iq_unchanged", "real_awn_loaded", "checkpoint_hash_match", "real_attack_backend",
            "four_attacks_present", "only_four_selected_attacks", "fallback_count_zero", "no_nan_inf",
            "input_shape_all_1x2x128", "clean_prediction_parity_with_previous_run", "deterministic_selection",
            "deterministic_seed_strategy", "no_true_label_claim", "no_asr_claim", "protected_paths_unchanged",
            "existing_results_not_overwritten", "mkldnn_toggles_default_false", "attack_params_match_selected_profiles",
            "noise_floor_parity_with_previous_run", "chunk_sensing_parity_with_previous_run", "smoke_passed",
            "signal_processing_params_from_previous_manifest"]
    if not args.smoke_only:
        core += ["attack_generation_label_equals_clean_pred", "attacked_shape_unchanged", "original_segment_unchanged",
                 "mkldnn_state_restored_every_call", "all_calls_ok", "result_matrix_complete"]
    failed = [k for k in core if not checks.get(k, False)]
    validation = {
        "overall": "PASS" if (not failed and fatal is None) else "FAIL",
        "failed_checks": failed,
        "fatal": fatal,
        "mode": "smoke-only" if args.smoke_only else "full",
        **{k: checks.get(k) for k in core},
        "all_checks": checks,
        "clean_parity": info.get("clean_parity"),
        "smoke": smoke,
        "raw_iq_sha256_streamed": raw_sha,
        "raw_iq_sha256_previous_manifest": prev_manifest["capture"]["file_sha256_streamed"],
    }
    (out_dir / "validation.json").write_text(json.dumps(validation, indent=2, default=str))

    manifest = {
        "experiment": "iss_real_rf_four_attacks",
        "script": "experiments/run_iss_real_rf_four_attacks.py",
        "script_sha256": sha256_bytes_file(Path(__file__)),
        "mode": validation["mode"],
        "command": [sys.executable] + sys.argv,
        "started_at": started_at, "finished_at": _dt.datetime.now().isoformat(),
        "wall_clock_s": time.perf_counter() - t_run0,
        "research_question": ("Behaviour of the four already-selected attacks (FGSM, PGD, CW, EAD/EADL1) applied to "
                              "real RF-derived AWN inputs of the 2026-11-08 capture: prediction change, confidence "
                              "change, perturbation magnitude, attack-generation latency, per candidate scenario."),
        "label_statement": LABEL_STATEMENT,
        "metrics_not_computed": ["classification accuracy", "formal attack success", "conditional attack success rate",
                                 "true-label attack success", "attack accuracy"],
        "prediction_change_definition": "pred_changed = attacked_pred != clean_pred (descriptive only)",
        "formal_attack_success_definition_not_applicable": "clean_correct AND attacked_pred != true_label (needs true_label; unavailable)",
        "attack_terminology": ("CW and EAD are described as attacks designed to reduce perturbation "
                               "(non-fixed-budget optimisation / boundary-search attacks); no minimum-perturbation claim."),
        "source_previous_round": {
            "directory": "results/meeting_20261110/iss_awn",
            "manifest_sha256": sha256_bytes_file(PREV_DIR / "manifest.json"),
            "awn_predictions_sha256": sha256_bytes_file(PREV_DIR / "awn_predictions.csv"),
            "chunk_sensing_timeline_sha256": sha256_bytes_file(PREV_DIR / "chunk_sensing_timeline.csv"),
            "segment_source": "case B: deterministic reconstruction from raw IQ via imported run_iss_real_rf_awn functions",
            "awn_ready_segments_saved_previously": False,
        },
        "capture": {k: prev_manifest["capture"][k] for k in ("path", "receiver", "center_frequency_hz", "sample_rate_hz",
                                                             "gain_db", "format", "file_sha256_streamed",
                                                             "duration_sec_from_file")},
        "raw_iq_access": "np.memmap(mode='r') per-chunk byte-range slice via run_iss_real_rf_awn.ChannelFrontEnd; streamed SHA-256",
        "candidate_frequencies_note": prev_manifest["candidate_frequencies"]["naming_note"],
        "signal_processing_params": info.get("signal_processing_params"),
        "signal_processing_param_differences_manifest_vs_script_default":
            info.get("signal_processing_param_differences_manifest_vs_script_default"),
        "signal_chain": frontend.describe() if frontend is not None else None,
        "noise_floor_calibration": info.get("noise_floor_calibration"),
        "noise_floor_assignment": info.get("noise_floor_assignment"),
        "scenarios": [{"name": n, "t_start_sec": scenarios[n].t_start, "t_end_sec": scenarios[n].t_end,
                       "candidate_center_hz": scenarios[n].candidate_hz, "noise_floor_from": scenarios[n].noise_floor_from}
                      for n in CANDIDATE_SCENARIOS],
        "selection_rule": ("ALL energy_detected segments of scenarios drift_candidate and burst_candidate (no subset); "
                           "independent of clean prediction, confidence and attack outcome; identical segment set for "
                           "all four attacks; background scenarios kept as clean control only (not attacked)."),
        "segment_counts": {n: sum(1 for s in segments if s["scenario"] == n) for n in CANDIDATE_SCENARIOS},
        "attack_profiles": info.get("attack_profiles"),
        "attack_call": ("AttackAdapter.apply(x, attack, eps, temperature=1.0, seed=attack_seed, diagnostics=False, "
                        "cw_c, cw_steps, cw_lr, attack_params) with profiles imported from "
                        "experiments/benchmark_reduced_iteration_attacks_vm.py"),
        "attack_adapter": info.get("attack_adapter"),
        "seed_strategy": {"base_seed": base_seed, "base_seed_source": "configs/hailo_full_matrix.json:sensing.base_seed",
                          "formula": ("run_cpu_full_matrix.derive_seed(base_seed, scenario, int(elapsed_sec), region_idx, "
                                      "'iss_real_rf|<attack>|<profile>') = int(sha256('base|scenario|t|region|salt')[:4]) % 2**31"),
                          "usage": "torch.manual_seed(attack_seed) immediately before every AttackAdapter.apply call; also passed as apply(seed=)"},
        "latency_protocol": {"timer": "time.perf_counter_ns around AttackAdapter.apply() only (adapter stdout to null sink)",
                             "warmup_untimed_calls_per_scenario_profile": args.warmup,
                             "order": "scenario -> attack profile (fgsm, pgd, cw, ead) -> segments in time order",
                             "platform_note": "Raspberry Pi 5 CPU, no thermal gate / governor change / cooldown"},
        "perturbation_metrics": "linf = max|x_adv - x|, l2 = ||x_adv - x||_2, on the [1,2,128] AWN input (float64 delta)",
        "environment": env,
        "awn": awn_info,
        "protected_state_before": {k: v for k, v in prot_before.items() if k != "results_tree_sha256"},
        "protected_state_after": {k: v for k, v in prot_after.items() if k != "results_tree_sha256"},
        "results_tree_files_checked": len(prot_before["results_tree_sha256"]),
        "outputs": sorted(p.name for p in out_dir.iterdir()) + ["manifest.json", "meeting_summary.md"],
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "validation_overall": validation["overall"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log(f"validation overall={validation['overall']} failed={failed} fatal={fatal}")
    if not args.smoke_only and results:
        finalize_summary(out_dir)
        validation = json.loads((out_dir / "validation.json").read_text())
        log(f"meeting_summary.md written; final validation overall={validation['overall']} "
            f"failed={validation['failed_checks']}")
    log(f"wall clock {time.perf_counter() - t_run0:.1f}s")
    _LOG_FH.close()
    return 0 if validation["overall"] == "PASS" else 1


# --------------------------------------------------------------------------- meeting summary
BANNED_TERMS = ["顯示", "確認", "命中", "掌握", "綜合測試結果", "證明", "證實", "最佳", "優於", "最小擾動",
                "ASR", "攻擊成功率", "—", "数据", "信息", "默认", "软件", "质量", "视频", "网络", "數據",
                "Claude", "Anthropic", "OpenAI", "ChatGPT", "AI generated", "Co-authored-by"]
ATTACK_LABEL = {"fgsm": "FGSM", "pgd": "PGD", "cw": "CW", "ead": "EAD（EADL1）"}
SCEN_LABEL = {"drift_candidate": "Drift candidate", "burst_candidate": "Burst candidate"}


def _f(v, nd=4, sci=False) -> str:
    if v in (None, "", "None"):
        return "N/A"
    v = float(v)
    if sci:
        return f"{v:.3e}"
    return f"{v:.{nd}f}"


def build_meeting_summary(out_dir: Path) -> str:
    man = json.loads((out_dir / "manifest.json").read_text())
    val = json.loads((out_dir / "validation.json").read_text())
    summ = list(csv.DictReader(open(out_dir / "attack_summary.csv")))
    segs = list(csv.DictReader(open(out_dir / "segment_manifest.csv")))
    ctrl = list(csv.DictReader(open(out_dir / "clean_control_summary.csv")))
    res = list(csv.DictReader(open(out_dir / "attack_results.csv")))
    cap, sp, env = man["capture"], man["signal_processing_params"], man["environment"]
    nf = man["noise_floor_calibration"]
    cp = val["clean_parity"]
    L: List[str] = []
    a = L.append
    a("# 真實衛星頻段 RF 錄波之四種對抗攻擊評估")
    a("")
    a(f"> 本文件所有數值由 `{man['script']}` 於執行結束時直接讀取本目錄之 `attack_summary.csv`、"
      "`attack_results.csv`、`segment_manifest.csv`、`clean_control_summary.csv`、`manifest.json` 與 "
      "`validation.json` 產生，未經人工轉錄。")
    a(f"> 驗證結果為 **{val['overall']}**（failed_checks：{val['failed_checks'] or '無'}）。")
    a("")
    a("## 1. 實驗目的")
    a("")
    a("本實驗將 2026-11-08 真實衛星頻段候選 RF 錄波送入既有正式 real-RF pipeline，"
      "並於 AWN 輸入端接上研究中已選定之四種對抗攻擊（FGSM、PGD、CW、EAD／EADL1），"
      "觀察攻擊作用於真實 RF 衍生之 AWN 輸入時，AWN prediction 是否改變、confidence 之變化、"
      "擾動量大小、attack-generation latency，以及兩個候選場景之差異。")
    a("本實驗不是 RadioML benchmark，不是 MKLDNN B=1 integration validation，不是 Hailo benchmark，也不重新進行攻擊挑選或 reduced-iteration sweep。")
    a("")
    a("真實空中錄波沒有可信之調變 ground truth，因此本實驗不計算分類正確率，也不計算正式攻擊成功指標"
      "（正式定義為 clean_correct AND attacked_pred ≠ true_label，需要 true_label）。")
    a("")
    a(f"> {man['label_statement']}")
    a("")
    a("本文件中之 prediction change 定義為 attacked_pred ≠ clean_pred，僅作描述性統計，名稱為 prediction change 與 prediction-change rate。")
    a("")
    a("## 2. 2026-11-08 RF 錄波與候選頻率")
    a("")
    a("| 項目 | 值 |")
    a("|---|---|")
    a(f"| 檔案 | `{cap['path']}` |")
    a(f"| 接收機 | {cap['receiver']} |")
    a(f"| 中心頻率 | {cap['center_frequency_hz'] / 1e6:.6f} MHz |")
    a(f"| 取樣率 | {cap['sample_rate_hz'] / 1e6:.3f} MS/s |")
    a(f"| Gain | {cap['gain_db']} dB |")
    a(f"| 格式 | {cap['format']} |")
    a(f"| 由檔案推得時長 | {cap['duration_sec_from_file']} s |")
    a(f"| SHA-256（串流計算） | `{val['raw_iq_sha256_streamed']}` |")
    a(f"| 與前一輪 manifest 之 SHA-256 一致 | {val['raw_iq_sha256_streamed'] == val['raw_iq_sha256_previous_manifest']} |")
    a("")
    a("原始 IQ 以 `np.memmap(mode=\"r\")` 唯讀開啟，每次僅讀取單一 1 秒 chunk 及其 guard band，未整檔載入記憶體。")
    a("")
    a("| 場景 | 時間窗（s） | candidate centre frequency | 使用之 background noise floor |")
    a("|---|---|---|---|")
    for s in man["scenarios"]:
        a(f"| {SCEN_LABEL[s['name']]} | {s['t_start_sec']:.0f}–{s['t_end_sec']:.0f} | "
          f"{s['candidate_center_hz'] / 1e6:.6f} MHz | {s['noise_floor_from']} |")
    a("")
    a("437.805125 MHz 與 437.821250 MHz 僅稱為 candidate centre frequency；本實驗未辨識任何衛星、發射機或通訊協定。")
    a("")
    a("| Background noise floor | 重新計算值 | 前一輪 manifest 值 |")
    a("|---|---|---|")
    for n, v in nf.items():
        a(f"| {n} | {v['recomputed']:.6e} | {v['previous_manifest']:.6e} |")
    a("")
    a("## 3. Real-RF → sensing → segmentation → AWN → attack pipeline")
    a("")
    a("```")
    a("real RTL-SDR IQ（uint8 interleaved, memmap 唯讀）→ DDC 至 candidate centre frequency → FIR channel filtering")
    a("→ 1.024 MS/s → 1.000 MS/s polyphase resampling → energy_detect（external background noise floor）")
    a("→ occupied region → max-energy segmentation → 128 complex samples → apply_awn_preprocess → to_awn_input [1,2,128]")
    a("→ clean AWN inference → AttackAdapter（FGSM／PGD／CW／EAD）→ attacked AWN inference")
    a("```")
    a("")
    a("訊號處理參數由前一輪 `results/meeting_20261110/iss_awn/manifest.json` 之 `cli_args` 原樣讀取：")
    a("")
    a("| 參數 | 值 |")
    a("|---|---|")
    for k in ("passband_hz", "fir_numtaps", "sample_rate_in", "sample_rate_out", "sensing_window", "threshold_factor",
              "min_region_len", "merge_gap", "alignment_policy", "segment_hop", "awn_preprocess"):
        a(f"| {k} | {sp[k]} |")
    a(f"| low-pass cutoff | {man['signal_chain']['fir_cutoff_hz']} Hz |")
    a("")
    diffs = man.get("signal_processing_param_differences_manifest_vs_script_default") or {}
    a(f"前一輪 manifest 與既有 script 預設值之差異：{'無' if not diffs else json.dumps(diffs, ensure_ascii=False)}。")
    a("")
    a("前一輪僅保存逐段 metadata（含 AWN 輸入之 input_sha256），未保存 128-sample 訊號，因此本實驗採用 deterministic "
      "reconstruction：直接匯入 `experiments/run_iss_real_rf_awn.py` 既有函式（ChannelFrontEnd、windowed_power_median、"
      "build_awn_input、infer_one）與未修改之 `src/sensing` 函式，自原始 IQ 重建相同 segment。Parity 結果如下：")
    a("")
    a("| Parity 項目 | 結果 |")
    a("|---|---|")
    a(f"| 重建 segment 數／前一輪 energy-detected segment 數 | {cp['segments_reconstructed']}／{cp['segments_expected_from_previous_csv']} |")
    a(f"| input_sha256 或位置不一致 | {cp['input_sha256_or_position_mismatch']} |")
    a(f"| clean prediction 不一致 | {cp['clean_pred_mismatch']} |")
    a(f"| clean confidence 最大絕對差 | {cp['clean_confidence_max_abs_diff']} |")
    a(f"| chunk 層級 sensing 不一致（比對 chunk 數） | {cp['chunk_level_mismatches']}（{cp['chunks_compared']}） |")
    a("")
    a("## 4. 四種攻擊與固定設定")
    a("")
    a("攻擊參數與 `experiments/benchmark_reduced_iteration_attacks_vm.py` 之 profile 定義相同（直接匯入），並與 "
      "`results/reduced_iteration_attacks_pi5_20261106/profile_summary.csv`、`manifest.json` 逐項比對。")
    a("")
    a("| 攻擊 | Profile | 參數 | 與研究選定設定一致 | 與 pi5 sweep 紀錄一致 |")
    a("|---|---|---|---|---|")
    for p in man["attack_profiles"]:
        params = "、".join(f"{k} = {v}" for k, v in p["params"].items())
        a(f"| {ATTACK_LABEL[p['attack']]} | {p['profile']} | {params} | {p['matches_research_selection']} | "
          f"{p['matches_pi5_profile_summary_and_manifest']} |")
    a("")
    aa = man["attack_adapter"]
    a(f"AttackAdapter 以 production 預設行為建構（`{aa['constructor_call']}`）：b1_pgd_bim_mkldnn_off = "
      f"{aa['b1_pgd_bim_mkldnn_off']}，b1_mkldnn_off_extended = {aa['b1_mkldnn_off_extended']}，未使用 legacy backend toggle。"
      "每次呼叫 temperature = 1.0、diagnostics = False，B = 1。")
    a("")
    a("AttackAdapter.apply() 不接受外部 label，而是於內部以 Model01Wrapper 對 min-max 映射後之輸入取 argmax 作為 "
      "untargeted label。本實驗於 adapter 外以相同函式重新計算此 label，並逐段比對其與 clean AWN prediction 是否相同"
      f"（attack_generation_label_equals_clean_pred = {val.get('attack_generation_label_equals_clean_pred')}）。")
    a("")
    ss = man["seed_strategy"]
    a(f"Seed：base_seed = {ss['base_seed']}（{ss['base_seed_source']}），公式為 `{ss['formula']}`；"
      f"{ss['usage']}。")
    a("")
    a("CW 與 EAD 屬於以降低擾動為設計目標的攻擊；本實驗不對其擾動量作任何全域極小性主張。")
    a("")
    a("## 5. Clean AWN prediction")
    a("")
    a("| 場景 | selection_mode | n | clean prediction 分布 | confidence 中位數 | 本實驗是否施加攻擊 |")
    a("|---|---|---|---|---|---|")
    for r in ctrl:
        a(f"| {r['scenario']} | {r['selection_mode']} | {r['n_segments']} | {r['predicted_class_distribution']} | "
          f"{_f(r['confidence_median'], 6)} | {r['attacked_this_round']} |")
    a("")
    a("上表由前一輪 `awn_predictions.csv` 唯讀彙整；background 場景僅作 clean control，未施加攻擊。"
      "Drift 與 Burst candidate 之 energy-detected segment 經重建後之 clean prediction 與前一輪逐段一致（見第 3 節）。")
    a("")
    a("## 6. 四攻擊 prediction change")
    a("")
    a("| 場景 | 攻擊 | n_segments | n_ok | n_failed | prediction change n | prediction-change rate（%） | "
      "attacked prediction 分布 | clean confidence 中位數 | attacked confidence 中位數 | confidence_delta 中位數 |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in summ:
        a(f"| {SCEN_LABEL[r['scenario']]} | {ATTACK_LABEL[r['attack']]} | {r['n_segments']} | {r['n_ok']} | "
          f"{r['n_failed']} | {r['n_pred_changed']} | {_f(r['pred_changed_pct'], 2)} | {r['attacked_pred_distribution']} | "
          f"{_f(r['clean_confidence_median'], 6)} | {_f(r['attacked_confidence_median'], 6)} | "
          f"{_f(r['confidence_delta_median'], sci=True)} |")
    a("")
    tot_ch = sum(int(r["n_pred_changed"]) for r in summ)
    tot_ok = sum(int(r["n_ok"]) for r in summ)
    a(f"四種攻擊、兩個場景合計 {tot_ok} 次成功執行之攻擊呼叫中，prediction change 共 {tot_ch} 次。")
    # confidence statistics over all rows
    cd = [float(r["confidence_delta"]) for r in res if r["status"] == "ok"]
    cc = [float(r["clean_confidence"]) for r in res if r["status"] == "ok"]
    a(f"全部攻擊呼叫之 clean confidence 範圍為 {min(cc):.6f}–{max(cc):.6f}，confidence_delta 範圍為 "
      f"{min(cd):.3e}–{max(cd):.3e}。")
    a("")
    a("## 7. Perturbation magnitude")
    a("")
    a("L∞ 與 L2 於 [1, 2, 128] AWN 輸入上計算（x_adv − x，float64）。")
    a("")
    a("| 場景 | 攻擊 | L∞ 中位數 | L∞ p95 | L2 中位數 | L2 p95 |")
    a("|---|---|---|---|---|---|")
    for r in summ:
        a(f"| {SCEN_LABEL[r['scenario']]} | {ATTACK_LABEL[r['attack']]} | {_f(r['linf_median'], sci=True)} | "
          f"{_f(r['linf_p95'], sci=True)} | {_f(r['l2_median'], sci=True)} | {_f(r['l2_p95'], sci=True)} |")
    a("")
    a("AttackAdapter 使用逐段 min-max 映射，eps = 0.03 定義於 [0, 1] 映射空間；radioml-native 前處理"
      "不做 unit-power 正規化（依 run_iss_real_rf_awn.py 之 --awn-preprocess 說明），因此 IQ 域之 L∞ 依各段之振幅範圍縮放。")
    a("依 torchattacks 3.5.1 之 CW 與 EADL1 實作，輸出僅於候選樣本使預測改變時才更新，否則回傳輸入之副本；"
      "因此 CW 與 EAD 在無 prediction change 之樣本上，其 L∞ 與 L2 僅反映 min-max 映射往返之數值誤差，不代表施加之擾動。")
    a("")
    a("## 8. Attack-generation latency")
    a("")
    lp = man["latency_protocol"]
    a(f"Latency 為 {lp['timer']}；每個場景 × profile 先執行 {lp['warmup_untimed_calls_per_scenario_profile']} 次不計時 warm-up。"
      f"平台：{env['platform']}，torch {env['torch']}，intra-op threads {env['torch_num_threads']}、"
      f"inter-op threads {env['torch_num_interop_threads']}。{lp['platform_note']}。")
    a("")
    a("| 場景 | 攻擊 | n_attack_calls | latency 中位數（ms） | latency p95（ms） | latency 平均（ms） |")
    a("|---|---|---|---|---|---|")
    for r in summ:
        a(f"| {SCEN_LABEL[r['scenario']]} | {ATTACK_LABEL[r['attack']]} | {r['n_attack_calls']} | "
          f"{_f(r['latency_median_ms'], 2)} | {_f(r['latency_p95_ms'], 2)} | {_f(r['latency_mean_ms'], 2)} |")
    a("")
    a("## 9. Drift / Burst comparison")
    a("")
    by = {(r["scenario"], r["attack"]): r for r in summ}
    a("| 攻擊 | 指標 | Drift candidate | Burst candidate |")
    a("|---|---|---|---|")
    for att in ("fgsm", "pgd", "cw", "ead"):
        d, b = by[("drift_candidate", att)], by[("burst_candidate", att)]
        a(f"| {ATTACK_LABEL[att]} | n_segments | {d['n_segments']} | {b['n_segments']} |")
        a(f"| {ATTACK_LABEL[att]} | prediction-change rate（%） | {_f(d['pred_changed_pct'], 2)} | {_f(b['pred_changed_pct'], 2)} |")
        a(f"| {ATTACK_LABEL[att]} | L∞ 中位數 | {_f(d['linf_median'], sci=True)} | {_f(b['linf_median'], sci=True)} |")
        a(f"| {ATTACK_LABEL[att]} | latency 中位數（ms） | {_f(d['latency_median_ms'], 2)} | {_f(b['latency_median_ms'], 2)} |")
    a("")
    seg_by = {}
    for s in segs:
        seg_by.setdefault(s["scenario"], []).append(float(s["clean_confidence"]))
    a("兩個場景之 energy-detected segment 數量差異大（Drift "
      f"{len(seg_by.get('drift_candidate', []))}、Burst {len(seg_by.get('burst_candidate', []))}），"
      "Burst 場景之比例估計不確定度較高。兩場景使用各自 candidate channel 之 background noise floor。")
    a("")
    a("## 10. 限制")
    a("")
    a("1. 真實錄波沒有調變 ground truth；本實驗僅報告 prediction change，不計算分類正確率或正式攻擊成功指標。")
    clean_classes = sorted({s["clean_pred"] for s in segs})
    if len(clean_classes) == 1:
        a(f"2. 本輪受攻擊之 {len(segs)} 個 energy-detected segment，其 clean AWN prediction 均為 {clean_classes[0]}"
          "（見第 5 節），prediction change 之觀察僅涵蓋此一 clean 類別。")
    else:
        a(f"2. 本輪受攻擊之 energy-detected segment 之 clean AWN prediction 涵蓋 {len(clean_classes)} 個類別"
          f"（{'、'.join(clean_classes)}），各類別樣本數不均。")
    a("3. 四種攻擊之 profile 係於 RadioML 2016.10a AMC-only 資料域選定，本實驗沿用而未針對真實 RF 輸入重新選定。")
    a("4. 擾動施加於 AWN 輸入張量，未經空中傳輸、接收機或通道效應；結果不代表 over-the-air 攻擊效果。")
    a("5. 單一錄波、單一接收機與兩個候選時間窗；437.805125 MHz 與 437.821250 MHz 僅為 candidate centre frequency。")
    a("6. Latency 為 Raspberry Pi 5 CPU 單次執行之量測，未設 thermal gate、governor 調整或 cooldown。")
    a("7. CW 與 EAD 為以降低擾動為設計目標的攻擊，本實驗不主張其擾動量為全域極小。")
    a("")
    a("## 11. 下一步")
    a("")
    a("1. 檢視 FGSM 與 PGD 使 confidence 下降但未改變 prediction 之樣本，其 AWN logit margin 分布與 eps 在 min-max 映射空間之實際尺度。")
    a("2. 若研究需要，另案以描述性方式記錄 fixed-budget 攻擊於不同 eps 之 prediction change，不更動本輪已選定之 profile。")
    a("3. 取得具可信調變標註之真實錄波後，再評估正式攻擊成功指標。")
    a("")
    a("## 附錄：檔案")
    a("")
    for fn in ("attack_results.csv", "attack_summary.csv", "segment_manifest.csv", "clean_control_summary.csv",
               "selected_segments.npz", "validation.json", "manifest.json", "run.log", "meeting_summary.md"):
        a(f"- `{fn}`")
    a("")
    return "\n".join(L)


def lint_summary(text: str) -> List[str]:
    return [t for t in BANNED_TERMS if t in text]


def finalize_summary(out_dir: Path) -> None:
    text = build_meeting_summary(out_dir)
    hits = lint_summary(text)
    val = json.loads((out_dir / "validation.json").read_text())
    val["meeting_summary_wording_check"] = not hits
    val["meeting_summary_banned_terms_found"] = hits
    hdr_ok = val.get("all_checks", {}).get("no_asr_claim", val.get("no_asr_claim"))
    val["no_asr_claim"] = bool(hdr_ok) and ("ASR" not in text)
    failed = [k for k in val["failed_checks"] if k not in ("meeting_summary_wording_check", "no_asr_claim")]
    for k in ("meeting_summary_wording_check", "no_asr_claim"):
        if not val[k]:
            failed.append(k)
    val["failed_checks"] = failed
    val["overall"] = "PASS" if (not failed and val.get("fatal") is None) else "FAIL"
    hist = val.setdefault("meeting_summary_generation_history", [])
    hist.append({"at": _dt.datetime.now().isoformat(), "script_sha256": sha256_bytes_file(Path(__file__)),
                 "banned_terms_found": hits, "overall_after": val["overall"]})
    (out_dir / "validation.json").write_text(json.dumps(val, indent=2, default=str))
    man = json.loads((out_dir / "manifest.json").read_text())
    man["validation_overall"] = val["overall"]
    man["meeting_summary_generation"] = {
        "note": ("meeting_summary.md is generated from this directory's CSV/JSON by finalize_summary(); "
                 "experiment data were produced by the script version in script_sha256. If the summary was "
                 "regenerated with --summary-only, the generating script version is listed here."),
        "history": hist}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2, default=str))
    text = build_meeting_summary(out_dir)  # rebuilt so the header reflects the final validation
    (out_dir / "meeting_summary.md").write_text(text)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary-only":
        finalize_summary(Path(sys.argv[2]))
        raise SystemExit(0)
    raise SystemExit(main())
