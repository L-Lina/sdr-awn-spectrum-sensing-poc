"""
Characteristic-rate (symbol-rate candidate) estimation and target-SPS alignment diagnostic for the
2026-11-08 real-RF candidates. Diagnostic only: no attack, no defense, no retraining, no model
adaptation, no modulation or transmitter identity claim, no true-symbol-rate claim.

Repo search (symbol rate / baud / clock or timing recovery / cyclostationary / spectral correlation /
Gardner / Mueller-Muller / envelope spectrum / phase-difference spectrum): no existing symbol-rate
estimator found. Existing helpers assume a KNOWN sps (external/adversarial-rf/util/utils.py:
recover_constellation offset search; util/synth_txrx.py demodulation) or estimate CFO
(plot_iq_distribution.py:cfo_correct_frame); none estimates an unknown rate. This script therefore adds
standalone diagnostic estimators (numpy/scipy only); nothing is added to a production module.

Observables (independent):
  env   : |x|^2 with linear detrend -> Welch PSD        (power-envelope periodicity)
  pdiff : angle(x[n] conj x[n-1]) mean removed -> Welch  (phase-difference periodicity)
  sq    : x^2 two-sided Welch PSD (diagnostic only; line positions reflect carrier offset, not rate)

Analysis families (candidate and noise-only use identical processing):
  F1 chunk-level : whole 1-s chunk, channel stream decimated 1 MS/s -> 31.25 kS/s (resample_poly, the
                   rate admitted by the previous round's anti-alias plan); Welch nperseg 2048/4096/8192.
                   candidate units = candidate-scenario chunks with >= 1 kept region; noise-only units =
                   candidate-scenario chunks with 0 kept regions (previous run's chunk_sensing_timeline).
  F2 region-gated: detected regions >= 8192 samples at 1 MS/s; Welch nperseg 4096/8192. Noise-only
                   counterpart: equal-length slice centred in noise-only chunk (i mod N), deterministic.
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
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PREV_DIR = REPO_ROOT / "results" / "meeting_20261110" / "iss_awn"
ATTACK_RUN_DIR = REPO_ROOT / "results" / "iss_real_rf_four_attacks_20261110_104429"
DA_RUN_DIR = REPO_ROOT / "results" / "iss_real_rf_domain_alignment_20261110_112958"
RADIOML_PATH = REPO_ROOT / "data" / "RML2016.10a_dict.pkl"
EXPECTED_RADIOML_SHA256 = "b29ccc25b00d0718cd3b70ffa9158662ec83f6d9b63ffd845c7bcbe3b3096e8c"
EXPECTED_CHECKPOINT_SHA256 = "8af0458f2570c465b5bb0ebad00817944f8171d888cd7cff1324ecb258820695"
PROTECTED_SCRIPTS = ("run_iss_real_rf_awn.py", "run_iss_real_rf_four_attacks.py",
                     "diagnose_real_rf_awn_domain_alignment.py")
SCENARIOS = ("drift_candidate", "burst_candidate")
RADIOML_SNRS = (-20, -6, 6, 18)
RADIOML_INDICES = tuple(range(50))
POLICY = "radioml-native"
F1_DECIMATION = 32
F1_NPERSEG = (2048, 4096, 8192)
F2_MIN_REGION = 8192
F2_NPERSEG = (4096, 8192)
ESTIMATORS = ("env", "pdiff", "pdiff2", "dpdiff", "sq")
RATE_ESTIMATORS = ("env", "pdiff", "pdiff2", "dpdiff")   # sq is diagnostic only (carrier-offset lines)
# dpdiff (|difference of the phase difference|, a frequency-transition detector) was added after the second
# scratch trial: the synthetic MSK control showed env/pdiff/pdiff2 have no rate line for constant-envelope
# CPFSK at 1200-4800 Bd. Decided from synthetic controls only.
# pdiff2 was added after the first scratch trial: the synthetic positive control showed that the linear
# phase-difference spectrum (pdiff) carries no discrete line at the rate for random-data BPSK; the squared,
# mean-removed phase difference is the standard nonlinearity that restores a cyclic line. Disclosed in manifest.
SEARCH_HZ = (100.0, 12400.0)
TARGET_SPS = (4, 8, 16)
SENSITIVITY_RATES = (62500.0, 31250.0, 15625.0)   # previous round: rates where predictions moved
MAX_ACCEPTED_RATES_PER_SCENARIO = 5
POSCTRL_RATES = (1200.0, 2400.0, 4800.0, 9600.0)
POSCTRL_SNR_DB = (5.0, 10.0)          # in-channel SNR; candidate segments are ~4.7-5.3 dB above floor (median)
POSCTRL_REALIZATIONS = 6
POSCTRL_MODS = ("bpsk_rrc", "msk")   # msk = binary CPFSK, h = 0.5, rectangular frequency pulse

# ---- pre-registered thresholds (written into manifest before any data is analysed)
RATE_RULE = {
    "peak_min_ptb_db": 6.0,                 # per-unit peak validity: peak / running-median background
    "background_median_bins": 31,
    "cluster_rel_tol": 0.03,
    "artifact_rel_tol": 0.01,
    "artifact_min_bins": 3,
    "accept_min_support_candidate": 0.5,
    "accept_min_units": 5,
    "accept_max_support_noise": 0.2,
    "accept_min_support_gap": 0.3,
    "accept_min_median_ptb_db": 10.0,
    "accept_min_fft_lengths_F1": 2,
    "accept_min_fft_lengths_F2": 2,
    "harmonic_ratios": [2, 3, 4],
}
SEPARATION_RULE = {
    "tv_increase_over_1MSps_baseline": 0.2,
    "js_must_increase": True,
    "single_class_collapse_share": 0.95,
    "representation_min_abs_cliffs_delta": 0.33,
    "representation_min_features": 2,
    "per_scenario_tv_increase": 0.1,          # also used for the deterministic chunk-split consistency check
    "representation_features": ["autocorr_lag1", "occupied_bw_90_norm", "phase_diff_std"],
}
BANNED_TERMS = ["證明", "證實", "最佳", "優於", "命中", "掌握", "最小擾動", "—", "顯示", "確認", "ASR",
                "攻擊成功率", "true symbol rate", "真實 symbol rate", "调", "数据", "信息", "默认", "Claude",
                "Anthropic", "OpenAI", "ChatGPT", "AI generated", "Co-authored-by"]

_NULL = io.StringIO()
_LOG = None


def log(msg: str) -> None:
    line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(_NULL):
        yield
    _NULL.seek(0)
    _NULL.truncate(0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def run_cmd(cmd: List[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # noqa: BLE001
        return f"<error: {exc}>"


def protected_state(out_dir: Path) -> dict:
    tree = {}
    for p in sorted((REPO_ROOT / "results").rglob("*")):
        if p.is_file() and out_dir not in p.parents:
            tree[str(p.relative_to(REPO_ROOT))] = sha256_file(p)
    return {
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "git_branch": run_cmd(["git", "branch", "--show-current"]),
        "git_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff"], cwd=REPO_ROOT)).hexdigest(),
        "git_diff_name_only": run_cmd(["git", "diff", "--name-only"]),
        "awn_submodule_head": run_cmd(["git", "-C", "external/AWN", "rev-parse", "HEAD"]),
        "awn_submodule_status": run_cmd(["git", "-C", "external/AWN", "status", "--porcelain"]),
        "adversarial_rf_head": run_cmd(["git", "-C", "external/adversarial-rf", "rev-parse", "HEAD"]),
        "adversarial_rf_status": run_cmd(["git", "-C", "external/adversarial-rf", "status", "--porcelain"]),
        "checkpoint_sha256": sha256_file(REPO_ROOT / "external" / "adversarial-rf" / "2016.10a_AWN.pkl"),
        "existing_script_sha256": {s: sha256_file(REPO_ROOT / "experiments" / s) for s in PROTECTED_SCRIPTS},
        "results_tree": tree,
    }


def write_csv(path: Path, rows: List[dict], fields: Optional[List[str]] = None) -> None:
    if not rows:
        path.write_text(",".join(fields or ["empty"]) + "\n")
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def med(v) -> Optional[float]:
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


# --------------------------------------------------------------------------- observables / spectra
def observable(z: np.ndarray, name: str) -> np.ndarray:
    z = z.astype(np.complex128)
    if name == "env":
        return np.abs(z) ** 2
    if name == "pdiff":
        d = np.angle(z[1:] * np.conj(z[:-1]))
        return d - d.mean()
    if name == "pdiff2":
        d = np.angle(z[1:] * np.conj(z[:-1]))
        d = d - d.mean()
        return d ** 2
    if name == "dpdiff":
        d = np.angle(z[1:] * np.conj(z[:-1]))
        return np.abs(np.diff(d))
    if name == "sq":
        return z ** 2
    raise ValueError(name)


def spectrum(obs: np.ndarray, fs: float, nperseg: int) -> Tuple[np.ndarray, np.ndarray]:
    from scipy.signal import welch
    complex_obs = np.iscomplexobj(obs)
    f, P = welch(obs, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="linear",
                 return_onesided=not complex_obs, scaling="density")
    if complex_obs:
        o = np.argsort(f)
        f, P = f[o], P[o]
    return f, P


def rel_background_db(P: np.ndarray, width: int) -> np.ndarray:
    from scipy.ndimage import median_filter
    lp = 10 * np.log10(np.maximum(P, 1e-300))
    return lp - median_filter(lp, size=width, mode="nearest")


def known_artifacts() -> List[Tuple[str, float]]:
    return ([("channel_cutoff_6250Hz", 6250.0), ("channel_passband_12500Hz", 12500.0),
             ("resample_125_128_cycle_8000Hz", 8000.0), ("resample_125_128_cycle_16000Hz", 16000.0),
             ("f1_decimated_nyquist_15625Hz", 15625.0), ("dc", 0.0)]
            + [(f"mains_{60 * k}Hz", 60.0 * k) for k in range(1, 6)])


def artifact_hit(freq: float, df: float) -> Optional[str]:
    for name, fa in known_artifacts():
        tol = max(RATE_RULE["artifact_min_bins"] * df, RATE_RULE["artifact_rel_tol"] * max(fa, 1.0))
        if abs(abs(freq) - fa) <= tol:
            return name
    return None


def top_peaks(f: np.ndarray, rdb: np.ndarray, two_sided: bool) -> List[dict]:
    from scipy.signal import find_peaks
    af = np.abs(f)
    m = (af >= SEARCH_HZ[0]) & (af <= SEARCH_HZ[1])
    idx = np.where(m)[0]
    if idx.size < 3:
        return []
    pk, prop = find_peaks(rdb[idx], prominence=0.0)
    out = []
    for j, p in enumerate(pk):
        k = idx[p]
        out.append({"freq_hz": float(f[k]), "ptb_db": float(rdb[k]), "prominence_db": float(prop["prominences"][j])})
    out.sort(key=lambda d: -d["ptb_db"])
    return out[:2]


def harmonic_relation(f1: float, f2: float) -> str:
    if not f1 or not f2:
        return ""
    r = max(abs(f1), abs(f2)) / max(min(abs(f1), abs(f2)), 1e-9)
    for h in RATE_RULE["harmonic_ratios"]:
        if abs(r - h) <= RATE_RULE["cluster_rel_tol"] * h:
            return f"x{h}"
    return "none"


# --------------------------------------------------------------------------- separation metrics
def dist_counts(preds: List[str]) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for p in preds:
        c[p] = c.get(p, 0) + 1
    return c


def tv(c1: Dict[str, int], c2: Dict[str, int]) -> Optional[float]:
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return None
    return 0.5 * sum(abs(c1.get(k, 0) / n1 - c2.get(k, 0) / n2) for k in set(c1) | set(c2))


def js(c1: Dict[str, int], c2: Dict[str, int]) -> Optional[float]:
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return None
    ks = sorted(set(c1) | set(c2))
    p = np.array([c1.get(k, 0) / n1 for k in ks])
    q = np.array([c2.get(k, 0) / n2 for k in ks])
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def cliffs_delta(a: List[float], b: List[float]) -> Optional[float]:
    a = np.asarray([x for x in a if np.isfinite(x)])
    b = np.asarray([x for x in b if np.isfinite(x)])
    if a.size == 0 or b.size == 0:
        return None
    bs = np.sort(b)
    gt = np.searchsorted(bs, a, side="left").sum()
    lt = (b.size - np.searchsorted(bs, a, side="right")).sum()
    return float((gt - lt) / (a.size * b.size))


def ks_stat(a: List[float], b: List[float]) -> Optional[float]:
    from scipy.stats import ks_2samp
    a = [x for x in a if np.isfinite(x)]
    b = [x for x in b if np.isfinite(x)]
    if not a or not b:
        return None
    return float(ks_2samp(a, b).statistic)


# --------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> int:
    global _LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--interop-threads", type=int, default=1)
    args = ap.parse_args(argv)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; refusing to reuse")
    out_dir.mkdir(parents=True)
    (out_dir / "figures").mkdir()
    _LOG = open(out_dir / "run.log", "w")
    t0 = time.perf_counter()
    started = _dt.datetime.now().isoformat()

    # pre-registered rules are written before any analysis
    (out_dir / "manifest.json").write_text(json.dumps({
        "status": "pre-registration (overwritten at end of run)", "rate_rule": RATE_RULE,
        "separation_rule": SEPARATION_RULE, "written_at": started}, indent=2))

    import torch
    torch.set_num_interop_threads(args.interop_threads)
    torch.set_num_threads(args.torch_threads)
    from scipy.signal import resample_poly, firwin, freqz
    import run_iss_real_rf_awn as rf
    import diagnose_real_rf_awn_domain_alignment as da   # reused: features(), svg helpers (read-only import)
    from src.adapters.awn_adapter import AWNModelAdapter
    from src.sensing.normalize import apply_awn_preprocess, to_awn_input
    from src.sensing.radioml_source import RML2016_10A_CLASSES, load_radioml_dict

    checks: Dict[str, object] = {}
    log("protected-state snapshot ...")
    prot0 = protected_state(out_dir)
    prev_man = json.loads((PREV_DIR / "manifest.json").read_text())
    cli = prev_man["cli_args"]
    iq_path = REPO_ROOT / cli["iq_path"]
    iq_stat0 = os.stat(iq_path)
    awn = AWNModelAdapter(str(REPO_ROOT / cli["checkpoint"]), device="cpu")
    with quiet():
        awn_info = rf.verify_real_awn(awn, REPO_ROOT / cli["checkpoint"])
    checks["real_awn_backend"] = awn.status == "ok" and awn.backend_name == rf._REAL_MODEL_SOURCE
    classes = list(rf.CLASS_NAMES)

    def infer(seg: np.ndarray) -> Tuple[str, float, float, bool]:
        with quiet():
            x = to_awn_input(apply_awn_preprocess(seg[np.newaxis, :].astype(np.complex64), policy=POLICY), seg_len=128)
            pred, conf, probs, meta, _ = rf.infer_one(awn, x)
        if meta["awn_status"] != "ok":
            raise RuntimeError(f"AWN fallback {meta}")
        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-300, None))))
        return classes[pred], conf, ent, bool(np.isfinite(x).all() and np.isfinite(probs).all())

    with quiet():
        fe = rf.ChannelFrontEnd(iq_path=iq_path, fs_in=cli["sample_rate_in"], fc_hz=cli["capture_center_hz"],
                                fs_out=cli["sample_rate_out"], passband_hz=cli["passband_hz"], numtaps=cli["fir_numtaps"])
    fs1 = float(fe.fs_out)

    # ---- units and segments (provenance: previous validated runs)
    chunk_tl = list(csv.DictReader(open(PREV_DIR / "chunk_sensing_timeline.csv")))
    preds_prev = list(csv.DictReader(open(PREV_DIR / "awn_predictions.csv")))
    cand_hz = {s.name: s.candidate_hz for s in rf.default_scenarios()}
    units = {sc: {"candidate": sorted(float(r["elapsed_sec"]) for r in chunk_tl if r["scenario"] == sc and int(r["region_count_kept"]) > 0),
                  "noise_only": sorted(float(r["elapsed_sec"]) for r in chunk_tl if r["scenario"] == sc and int(r["region_count_kept"]) == 0)}
             for sc in SCENARIOS}
    segman = list(csv.DictReader(open(ATTACK_RUN_DIR / "segment_manifest.csv")))
    elig = [{"set": "candidate", "scenario": r["scenario"], "t": float(r["source_elapsed_sec"]),
             "start": int(r["segment_start"]), "sha": r["input_sha256"], "id": r["stable_segment_id"]} for r in segman]
    noise_segs = [{"set": "noise_only", "scenario": r["scenario"], "t": float(r["elapsed_sec"]),
                   "start": int(r["segment_start"]), "sha": r["input_sha256"],
                   "id": f"{r['scenario']}|t{int(float(r['elapsed_sec'])):04d}|fixed_reference"}
                  for r in preds_prev if r["selection_mode"] == "fixed_reference" and r["scenario"] in SCENARIOS
                  and float(r["elapsed_sec"]) in units[r["scenario"]]["noise_only"]]
    regions = [{"scenario": r["scenario"], "t": float(r["elapsed_sec"]), "rs": int(r["detected_region_start"]),
                "re": int(r["detected_region_end"]), "region_idx": int(r["region_idx"])}
               for r in preds_prev if r["selection_mode"] == "energy_detected" and r["scenario"] in SCENARIOS
               and int(r["detected_region_len"]) >= F2_MIN_REGION]
    checks["noise_only_control_included"] = len(noise_segs) > 0 and all(len(units[s]["noise_only"]) > 0 for s in SCENARIOS)
    log(f"units: { {s: {k: len(v) for k, v in units[s].items()} for s in SCENARIOS} } eligible={len(elig)} "
        f"noise_segs={len(noise_segs)} F2 regions={len(regions)}")

    cache: Dict[Tuple[str, float], np.ndarray] = {}

    def chunk(sc: str, t: float) -> np.ndarray:
        k = (sc, t)
        if k not in cache:
            if len(cache) > 12:
                cache.pop(next(iter(cache)))
            cache[k] = fe.chunk(t, cand_hz[sc])[0]
        return cache[k]

    # ---- F1 / F2 rate estimation
    cand_rows: List[dict] = []
    spec_acc: Dict[Tuple, List[np.ndarray]] = {}
    spec_f: Dict[Tuple, np.ndarray] = {}
    fs_f1 = fs1 / F1_DECIMATION
    for sc in SCENARIOS:
        for uset in ("candidate", "noise_only"):
            for t in units[sc][uset]:
                zd = resample_poly(chunk(sc, t), 1, F1_DECIMATION)
                for est in ESTIMATORS:
                    obs = observable(zd, est)
                    for L in F1_NPERSEG:
                        f, P = spectrum(obs, fs_f1, L)
                        rdb = rel_background_db(P, RATE_RULE["background_median_bins"])
                        key = ("F1", sc, uset, est, L)
                        spec_acc.setdefault(key, []).append(rdb)
                        spec_f[key] = f
                        pk = top_peaks(f, rdb, est == "sq")
                        df = float(f[1] - f[0])
                        row = {"family": "F1_chunk", "scenario": sc, "unit_set": uset, "unit_id": f"{sc}|t{int(t):04d}",
                               "source_elapsed_sec": t, "estimator": est, "nperseg": L, "fs_hz": fs_f1,
                               "freq_resolution_hz": df, "rate_estimator_role": "rate" if est in RATE_ESTIMATORS else "diagnostic_carrier_lines"}
                        for i, name in enumerate(("strongest", "second")):
                            p = pk[i] if i < len(pk) else {}
                            row[f"{name}_freq_hz"] = p.get("freq_hz")
                            row[f"{name}_ptb_db"] = p.get("ptb_db")
                            row[f"{name}_prominence_db"] = p.get("prominence_db")
                        s1 = row["strongest_freq_hz"]
                        art = artifact_hit(s1, df) if s1 is not None else None
                        reason = []
                        if s1 is None:
                            reason.append("no peak in search range")
                        else:
                            if row["strongest_ptb_db"] < RATE_RULE["peak_min_ptb_db"]:
                                reason.append(f"ptb {row['strongest_ptb_db']:.1f} dB < {RATE_RULE['peak_min_ptb_db']}")
                            if art:
                                reason.append(f"known processing frequency: {art}")
                            if est not in RATE_ESTIMATORS:
                                reason.append("sq observable is diagnostic only")
                        row["harmonic_relation_second_vs_strongest"] = harmonic_relation(s1, row["second_freq_hz"])
                        row["artifact_match"] = art
                        row["valid"] = not reason
                        row["invalid_reason"] = "; ".join(reason)
                        cand_rows.append(row)
            log(f"[F1] {sc} {uset}: {len(units[sc][uset])} chunks")
    # F2: region-gated at 1 MS/s, noise counterpart = equal-length slice from noise-only chunk (i mod N)
    for sc in SCENARIOS:
        regs = [r for r in regions if r["scenario"] == sc]
        nlist = units[sc]["noise_only"]
        for i, r in enumerate(regs):
            n = r["re"] - r["rs"]
            tn = nlist[i % len(nlist)]
            off = (int(fs1) - n) // 2
            for uset, z in (("candidate", chunk(sc, r["t"])[r["rs"]:r["re"]]), ("noise_only", chunk(sc, tn)[off:off + n])):
                for est in ESTIMATORS:
                    obs = observable(z, est)
                    for L in F2_NPERSEG:
                        if obs.size < L:
                            continue
                        f, P = spectrum(obs, fs1, L)
                        rdb = rel_background_db(P, RATE_RULE["background_median_bins"])
                        key = ("F2", sc, uset, est, L)
                        spec_acc.setdefault(key, []).append(rdb)
                        spec_f[key] = f
                        pk = top_peaks(f, rdb, est == "sq")
                        df = float(f[1] - f[0])
                        row = {"family": "F2_region", "scenario": sc, "unit_set": uset,
                               "unit_id": (f"{sc}|t{int(r['t']):04d}|r{r['region_idx']:03d}" if uset == "candidate"
                                           else f"{sc}|t{int(tn):04d}|noise_slice_for_r{r['region_idx']:03d}_t{int(r['t']):04d}"),
                               "source_elapsed_sec": r["t"] if uset == "candidate" else tn, "estimator": est, "nperseg": L,
                               "fs_hz": fs1, "freq_resolution_hz": df, "slice_len": n,
                               "rate_estimator_role": "rate" if est in RATE_ESTIMATORS else "diagnostic_carrier_lines"}
                        for j, name in enumerate(("strongest", "second")):
                            p = pk[j] if j < len(pk) else {}
                            row[f"{name}_freq_hz"] = p.get("freq_hz")
                            row[f"{name}_ptb_db"] = p.get("ptb_db")
                            row[f"{name}_prominence_db"] = p.get("prominence_db")
                        s1 = row["strongest_freq_hz"]
                        art = artifact_hit(s1, df) if s1 is not None else None
                        reason = []
                        if s1 is None:
                            reason.append("no peak in search range")
                        else:
                            if row["strongest_ptb_db"] < RATE_RULE["peak_min_ptb_db"]:
                                reason.append(f"ptb {row['strongest_ptb_db']:.1f} dB < {RATE_RULE['peak_min_ptb_db']}")
                            if art:
                                reason.append(f"known processing frequency: {art}")
                            if est not in RATE_ESTIMATORS:
                                reason.append("sq observable is diagnostic only")
                        row["harmonic_relation_second_vs_strongest"] = harmonic_relation(s1, row["second_freq_hz"])
                        row["artifact_match"] = art
                        row["valid"] = not reason
                        row["invalid_reason"] = "; ".join(reason)
                        cand_rows.append(row)
        log(f"[F2] {sc}: {len(regs)} regions >= {F2_MIN_REGION}")
    write_csv(out_dir / "symbol_rate_candidates.csv", cand_rows)

    # ---- spectra summary (median relative-background dB across units) for figures
    spec_rows = []
    for key, arrs in spec_acc.items():
        fam, sc, uset, est, L = key
        if L not in (4096,):
            continue
        A = np.median(np.stack(arrs), axis=0)
        f = spec_f[key]
        for k in range(f.size):
            if SEARCH_HZ[0] <= abs(f[k]) <= SEARCH_HZ[1]:
                spec_rows.append({"family": fam, "scenario": sc, "unit_set": uset, "estimator": est, "nperseg": L,
                                  "freq_hz": float(f[k]), "median_rel_background_db": float(A[k]), "n_units": len(arrs)})
    write_csv(out_dir / "characteristic_rate_spectra.csv", spec_rows)

    # ---- clustering / acceptance (symbol_rate_summary.csv)
    summary = []
    for fam, Ls, min_L in (("F1_chunk", F1_NPERSEG, RATE_RULE["accept_min_fft_lengths_F1"]),
                           ("F2_region", F2_NPERSEG, RATE_RULE["accept_min_fft_lengths_F2"])):
        for sc in SCENARIOS:
            for est in RATE_ESTIMATORS:
                rows = [r for r in cand_rows if r["family"] == fam and r["scenario"] == sc and r["estimator"] == est]
                cu = sorted({r["unit_id"] for r in rows if r["unit_set"] == "candidate"})
                nu = sorted({r["unit_id"] for r in rows if r["unit_set"] == "noise_only"})
                # valid peak frequencies (strongest + second when second also clears ptb threshold and artifacts)
                def valid_peaks(r):
                    out = []
                    if r["valid"]:
                        out.append((abs(r["strongest_freq_hz"]), r["strongest_ptb_db"]))
                        if (r["second_freq_hz"] is not None and r["second_ptb_db"] >= RATE_RULE["peak_min_ptb_db"]
                                and not artifact_hit(r["second_freq_hz"], r["freq_resolution_hz"])):
                            out.append((abs(r["second_freq_hz"]), r["second_ptb_db"]))
                    return out
                freqs = sorted(fp for r in rows if r["unit_set"] == "candidate" for fp, _ in valid_peaks(r))
                clusters: List[List[float]] = []
                for fq in freqs:
                    if clusters and abs(fq - np.median(clusters[-1])) <= RATE_RULE["cluster_rel_tol"] * fq:
                        clusters[-1].append(fq)
                    else:
                        clusters.append([fq])
                for cl in clusters:
                    c = float(np.median(cl))
                    tol = RATE_RULE["cluster_rel_tol"] * c

                    def support(uset, L=None):
                        us = cu if uset == "candidate" else nu
                        hit, ptbs = set(), []
                        for r in rows:
                            if r["unit_set"] != uset or (L is not None and r["nperseg"] != L):
                                continue
                            for fp, pdb in valid_peaks(r):
                                if abs(fp - c) <= max(tol, 2 * r["freq_resolution_hz"]):
                                    hit.add(r["unit_id"])
                                    ptbs.append(pdb)
                        return (len(hit) / len(us) if us else 0.0), len(hit), ptbs
                    sc_all, nc, ptbs = support("candidate")
                    sn_all, nn, _ = support("noise_only")
                    per_L = {L: support("candidate", L)[0] for L in Ls}
                    n_L = sum(1 for L in Ls if per_L[L] >= RATE_RULE["accept_min_support_candidate"])
                    art = artifact_hit(c, 0.0)
                    crit = {
                        "cross_unit_support": sc_all >= RATE_RULE["accept_min_support_candidate"] and nc >= RATE_RULE["accept_min_units"],
                        "noise_support_low": sn_all <= RATE_RULE["accept_max_support_noise"],
                        "support_gap": (sc_all - sn_all) >= RATE_RULE["accept_min_support_gap"],
                        "not_artifact": art is None,
                        "prominence": (med(ptbs) or -1e9) >= RATE_RULE["accept_min_median_ptb_db"],
                        "fft_length_stable": n_L >= min_L,
                    }
                    summary.append({"family": fam, "scenario": sc, "estimator": est, "cluster_center_hz": c,
                                    "n_peaks_in_cluster": len(cl), "candidate_units": len(cu), "noise_units": len(nu),
                                    "candidate_support": sc_all, "candidate_units_hit": nc, "noise_support": sn_all,
                                    "noise_units_hit": nn, "support_gap": sc_all - sn_all, "median_ptb_db": med(ptbs),
                                    "fft_lengths_meeting_support": n_L,
                                    "per_fft_length_support": json.dumps({str(k): round(v, 4) for k, v in per_L.items()}),
                                    "artifact_match": art, **{f"crit_{k}": v for k, v in crit.items()},
                                    "accepted_candidate_characteristic_rate": all(crit.values())})
    # harmonic families + corroboration across estimators
    acc = [s for s in summary if s["accepted_candidate_characteristic_rate"]]
    for s in summary:
        fam_members = [o for o in acc if o is not s and o["scenario"] == s["scenario"] and harmonic_relation(o["cluster_center_hz"], s["cluster_center_hz"]) not in ("", "none")]
        s["harmonic_family_with_accepted"] = "|".join(f"{o['estimator']}:{o['cluster_center_hz']:.1f}" for o in fam_members)
        s["corroborated_by_other_estimator_or_family"] = any(
            o is not s and o["scenario"] == s["scenario"] and (o["estimator"] != s["estimator"] or o["family"] != s["family"])
            and abs(o["cluster_center_hz"] - s["cluster_center_hz"]) <= RATE_RULE["cluster_rel_tol"] * s["cluster_center_hz"] for o in acc)
    summary.sort(key=lambda s: (s["scenario"], s["family"], s["estimator"], -s["candidate_support"]))
    write_csv(out_dir / "symbol_rate_summary.csv", summary)
    accepted: Dict[str, List[float]] = {}
    for sc in SCENARIOS:
        a = sorted([s for s in acc if s["scenario"] == sc], key=lambda s: (-s["support_gap"], s["cluster_center_hz"]))
        rates = []
        for s in a:
            if not any(abs(s["cluster_center_hz"] - r) <= RATE_RULE["cluster_rel_tol"] * r for r in rates):
                rates.append(s["cluster_center_hz"])
        accepted[sc] = rates[:MAX_ACCEPTED_RATES_PER_SCENARIO]
    status = {sc: ("resolved_candidate_characteristic_rate" if accepted[sc] else "unresolved") for sc in SCENARIOS}
    log(f"symbol_rate_status={status} accepted={accepted}")
    checks["symbol_rate_claims_require_cross_chunk_evidence"] = all(
        s["crit_cross_unit_support"] and s["crit_support_gap"] for s in acc)

    # ---- artifact controls
    art_rows = []
    for name, fa in known_artifacts():
        art_rows.append({"control": "known_processing_frequency", "name": name, "freq_hz": fa,
                         "in_search_range": SEARCH_HZ[0] <= fa <= SEARCH_HZ[1],
                         "excluded_from_acceptance": True, "detail": "peaks within max(3 bins, 1%) are invalidated"})
    for fam, Ls in (("F1_chunk", F1_NPERSEG), ("F2_region", F2_NPERSEG)):
        for sc in SCENARIOS:
            for est in RATE_ESTIMATORS:
                for uset in ("candidate", "noise_only"):
                    rs = [r for r in cand_rows if r["family"] == fam and r["scenario"] == sc and r["estimator"] == est and r["unit_set"] == uset]
                    for L in Ls:
                        rl = [r for r in rs if r["nperseg"] == L]
                        if not rl:
                            continue
                        n_art = sum(1 for r in rl if r["artifact_match"])
                        art_names = dist_counts([r["artifact_match"] for r in rl if r["artifact_match"]])
                        sf = [abs(r["strongest_freq_hz"]) for r in rl if r["strongest_freq_hz"] is not None]
                        art_rows.append({"control": "fft_length_and_artifact_hits", "family": fam, "scenario": sc,
                                         "estimator": est, "unit_set": uset, "nperseg": L, "n_units": len(rl),
                                         "n_valid": sum(1 for r in rl if r["valid"]),
                                         "n_strongest_peak_on_known_artifact": n_art,
                                         "artifact_hits": json.dumps(art_names),
                                         "strongest_freq_median_hz": med(sf),
                                         "strongest_ptb_median_db": med([r["strongest_ptb_db"] for r in rl if r["strongest_ptb_db"] is not None])})
    # chunk-boundary control: F1 spectra are computed within single 1-s chunks (no boundary inside);
    # F2 slices lie inside one chunk by construction.
    art_rows.append({"control": "chunk_boundary", "name": "1-s chunk boundary", "freq_hz": 1.0,
                     "in_search_range": False, "excluded_from_acceptance": True,
                     "detail": "all spectra are computed inside a single chunk; 1 Hz lies below the 100 Hz search floor"})
    # resampler response control for the F1 decimation (same criteria as previous round)
    h = firwin(2 * 10 * F1_DECIMATION + 1, 1.0 / F1_DECIMATION, window=("kaiser", 5.0))
    grid = np.linspace(0, fs1 / 2, 100001)
    _, H = freqz(h, worN=grid, fs=fs1)
    g = np.abs(H) / abs(H[0])
    art_rows.append({"control": "f1_decimation_response", "name": f"resample_poly(1,{F1_DECIMATION})",
                     "gain_at_6250Hz_db": float(20 * np.log10(np.interp(6250.0, grid, g))),
                     "gain_at_12400Hz_db": float(20 * np.log10(np.interp(12400.0, grid, g))),
                     "detail": "envelope/phase-difference rates up to 12.4 kHz are inside the decimated band "
                               "(Nyquist 15.625 kHz)"})
    # estimator positive control: synthetic RRC BPSK (beta 0.35, external/adversarial-rf util.utils.rrc_filter,
    # read-only import) at known rates, through a 6.25 kHz-cutoff channel FIR at 1 MS/s, complex WGN at a set
    # in-channel SNR, 1-s length, then the identical F1 decimation / Welch / peak-validity rule.
    sys.path.insert(0, str(REPO_ROOT / "external" / "adversarial-rf"))
    from util.utils import rrc_filter
    from scipy.signal import fftconvolve
    taps_c = firwin(cli["fir_numtaps"], cli["passband_hz"] / 2.0, fs=fs1, window="hamming")
    for R, pmod in [(r_, m_) for r_ in POSCTRL_RATES for m_ in POSCTRL_MODS]:
        q = int(round(fs1 / R))
        r_eff = fs1 / q
        h_rrc = rrc_filter(0.35, q, num_taps=8 * q + 1)
        for snr in POSCTRL_SNR_DB:
            for est in RATE_ESTIMATORS:
                det = {L: 0 for L in F1_NPERSEG}
                for i in range(POSCTRL_REALIZATIONS):
                    seed = int.from_bytes(hashlib.sha256(f"posctrl|{pmod}|{R}|{snr}|{i}".encode()).digest()[:4], "big")
                    rng = np.random.default_rng(seed)
                    nsym = int(fs1 // q) + 16
                    bits = rng.choice([-1.0, 1.0], size=nsym)
                    if pmod == "bpsk_rrc":
                        up = np.zeros(nsym * q, dtype=np.complex128)
                        up[::q] = bits
                        sig = fftconvolve(up, h_rrc, mode="same")[: int(fs1)]
                    else:
                        fdev = 0.25 * r_eff
                        inst_f = np.repeat(bits, q)[: int(fs1)] * fdev
                        sig = np.exp(1j * 2 * np.pi * np.cumsum(inst_f) / fs1)
                    sig = fftconvolve(sig, taps_c, mode="same")
                    sig /= math.sqrt(np.mean(np.abs(sig) ** 2))
                    nz = (rng.standard_normal(int(fs1)) + 1j * rng.standard_normal(int(fs1))) / math.sqrt(2)
                    nz = fftconvolve(nz, taps_c, mode="same")
                    nz *= math.sqrt(10 ** (-snr / 10.0) / np.mean(np.abs(nz) ** 2))
                    zd = resample_poly(sig + nz, 1, F1_DECIMATION)
                    obs = observable(zd, est)
                    for L in F1_NPERSEG:
                        f, P = spectrum(obs, fs_f1, L)
                        rdb = rel_background_db(P, RATE_RULE["background_median_bins"])
                        df = float(f[1] - f[0])
                        ok = False
                        for pk in top_peaks(f, rdb, False):
                            if (pk["ptb_db"] >= RATE_RULE["peak_min_ptb_db"] and not artifact_hit(pk["freq_hz"], df)
                                    and abs(abs(pk["freq_hz"]) - r_eff) <= max(RATE_RULE["cluster_rel_tol"] * r_eff, 2 * df)):
                                ok = True
                        det[L] += ok
                for L in F1_NPERSEG:
                    art_rows.append({"control": "estimator_positive_control",
                                     "name": "synthetic RRC BPSK, beta 0.35" if pmod == "bpsk_rrc" else "synthetic MSK (CPFSK h=0.5)",
                                     "modulation_of_synthetic_control": pmod,
                                     "freq_hz": r_eff, "estimator": est, "nperseg": L, "snr_db": snr,
                                     "n_realizations": POSCTRL_REALIZATIONS, "n_detected": det[L],
                                     "detection_fraction": det[L] / POSCTRL_REALIZATIONS,
                                     "detail": "detected = a valid strongest/second peak within the cluster tolerance of the known rate"})
        log(f"[posctrl] {pmod} rate {r_eff:.1f} Hz done")
    write_csv(out_dir / "artifact_controls.csv", art_rows)
    checks["artifact_controls_executed"] = (len({r["nperseg"] for r in cand_rows if r["family"] == "F1_chunk"}) == len(F1_NPERSEG)
                                            and any(r["control"] == "known_processing_frequency" for r in art_rows))

    # ---- conditions for AWN evaluation
    conditions = [{"condition_id": "baseline_1MSps", "condition_type": "baseline", "scenario_scope": "all",
                   "characteristic_rate_hz": None, "target_sps": None, "target_fs_hz": fs1}]
    for sc in SCENARIOS:
        for i, R in enumerate(accepted[sc], 1):
            for k in TARGET_SPS:
                conditions.append({"condition_id": f"{sc}_rate{i}_{k}sps", "condition_type": "sps_aligned",
                                   "scenario_scope": sc, "characteristic_rate_hz": R, "target_sps": k,
                                   "target_fs_hz": k * R})
        if not accepted[sc]:
            for fsr in SENSITIVITY_RATES:
                conditions.append({"condition_id": f"{sc}_timescale_{fsr/1e3:g}kSps", "condition_type": "time_scale_sensitivity",
                                   "scenario_scope": sc, "characteristic_rate_hz": None,
                                   "equivalent_rate_if_8sps_hz": fsr / 8.0, "target_sps": None, "target_fs_hz": fsr})
    for c in conditions:
        fr = Fraction(c["target_fs_hz"] / fs1).limit_denominator(2000)
        c["resample_up"], c["resample_down"] = fr.numerator, fr.denominator
        c["realized_fs_hz"] = fs1 * fr.numerator / fr.denominator
        c["window_duration_s"] = 128.0 / c["realized_fs_hz"]
        c["anti_alias"] = ("none (baseline)" if c["condition_type"] == "baseline" else
                           f"resample_poly(up={fr.numerator}, down={fr.denominator}) kaiser(5.0) polyphase FIR")
        c["channel_passband_truncated"] = c["realized_fs_hz"] / 2 < 6250.0
        c["valid"] = c["realized_fs_hz"] <= fs1 and c["window_duration_s"] * 0.5 < 0.9  # half window fits in neighbour chunk
        c["invalid_reason"] = "" if c["valid"] else "window longer than available context"

    # ---- windows: same 128-sample event centres for every condition
    def windows_for(entries: List[dict]) -> Dict[Tuple[str, str], np.ndarray]:
        out = {}
        by_chunk: Dict[Tuple[str, float], List[dict]] = {}
        for e in entries:
            by_chunk.setdefault((e["scenario"], e["t"]), []).append(e)
        for (sc, t), es in sorted(by_chunk.items()):
            zc = chunk(sc, t)
            stream = np.concatenate([chunk(sc, t - 1), zc, chunk(sc, t + 1)])
            off = int(fs1)
            for c in conditions:
                if not c["valid"] or c["scenario_scope"] not in ("all", sc):
                    continue
                if c["condition_type"] == "baseline":
                    for e in es:
                        out[(e["id"], c["condition_id"])] = zc[e["start"]:e["start"] + 128]
                    continue
                y = resample_poly(stream, c["resample_up"], c["resample_down"]).astype(np.complex64)
                ratio = c["resample_up"] / c["resample_down"]
                for e in es:
                    centre = (off + e["start"] + 64) * ratio
                    m0 = int(round(centre)) - 64
                    w = y[m0:m0 + 128]
                    if w.size == 128:
                        out[(e["id"], c["condition_id"])] = w
        return out
    log("building condition windows ...")
    W = windows_for(elig + noise_segs)
    sha_ok = all(rf.sha256_array(to_awn_input(apply_awn_preprocess(W[(e["id"], "baseline_1MSps")][np.newaxis, :].astype(np.complex64), policy=POLICY), seg_len=128)) == e["sha"]
                 for e in elig + noise_segs) if True else False
    checks["deterministic_event_selection"] = sha_ok and len(elig) == 1436

    # ---- AWN clean inference + representation stats
    res_rows = []
    for c in conditions:
        if not c["valid"]:
            continue
        for e in elig + noise_segs:
            w = W.get((e["id"], c["condition_id"]))
            if w is None:
                continue
            pred, conf, ent, fin = infer(w)
            ft = da.features(w)
            res_rows.append({"condition_id": c["condition_id"], "condition_type": c["condition_type"],
                             "scenario": e["scenario"], "source_segment": e["id"], "source_elapsed_sec": e["t"],
                             "candidate_noise_status": e["set"],
                             "rate_estimator": "env/pdiff cluster" if c["condition_type"] == "sps_aligned" else None,
                             "candidate_characteristic_rate_hz": c["characteristic_rate_hz"], "target_sps": c["target_sps"],
                             "target_sample_rate_hz": c["realized_fs_hz"], "window_duration_s": c["window_duration_s"],
                             "prediction": pred, "confidence": conf, "entropy_nats": ent, "input_rms": ft["rms"],
                             "autocorr_lag1": ft["autocorr_lag1"], "occupied_bw_90_norm": ft["occupied_bw_90_norm"],
                             "occupied_bw_99_norm": ft["occupied_bw_99_norm"], "phase_diff_std": ft["phase_diff_std"],
                             "dc_power_fraction": ft["dc_power_fraction"], "finite": fin})
        log(f"[awn] {c['condition_id']}: {sum(1 for r in res_rows if r['condition_id'] == c['condition_id'])} windows")
    write_csv(out_dir / "sps_alignment_results.csv", res_rows)
    write_csv(out_dir / "sps_conditions.csv", conditions)

    # ---- prediction distributions + separation
    dist_rows, sep_rows = [], []
    base = {}
    for c in conditions:
        if not c["valid"]:
            continue
        for sc in (SCENARIOS + ("all_candidates",) if c["scenario_scope"] == "all" else (c["scenario_scope"],)):
            rs = [r for r in res_rows if r["condition_id"] == c["condition_id"] and (sc == "all_candidates" or r["scenario"] == sc)]
            if not rs:
                continue
            ca = [r for r in rs if r["candidate_noise_status"] == "candidate"]
            no = [r for r in rs if r["candidate_noise_status"] == "noise_only"]
            cc, cn = dist_counts([r["prediction"] for r in ca]), dist_counts([r["prediction"] for r in no])
            for st, cnt, grp in (("candidate", cc, ca), ("noise_only", cn, no)):
                n = sum(cnt.values())
                dist_rows.append({"condition_id": c["condition_id"], "condition_type": c["condition_type"], "scenario": sc,
                                  "candidate_noise_status": st, "target_sps": c["target_sps"],
                                  "target_sample_rate_hz": c["realized_fs_hz"], "n": n,
                                  "prediction_counts": json.dumps(dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])))),
                                  **{f"frac_{k}": (cnt.get(k, 0) / n if n else None) for k in classes},
                                  "confidence_median": med([r["confidence"] for r in grp]),
                                  "entropy_median_nats": med([r["entropy_nats"] for r in grp])})
            row = {"condition_id": c["condition_id"], "condition_type": c["condition_type"], "scenario": sc,
                   "target_sps": c["target_sps"], "characteristic_rate_hz": c["characteristic_rate_hz"],
                   "target_sample_rate_hz": c["realized_fs_hz"], "n_candidate": len(ca), "n_noise_only": len(no),
                   "tv_distance": tv(cc, cn), "js_divergence_bits": js(cc, cn),
                   "candidate_top_share": (max(cc.values()) / len(ca)) if ca else None,
                   "noise_top_share": (max(cn.values()) / len(no)) if no else None,
                   "confidence_ks": ks_stat([r["confidence"] for r in ca], [r["confidence"] for r in no]),
                   "confidence_cliffs_delta": cliffs_delta([r["confidence"] for r in ca], [r["confidence"] for r in no]),
                   "entropy_ks": ks_stat([r["entropy_nats"] for r in ca], [r["entropy_nats"] for r in no]),
                   "entropy_cliffs_delta": cliffs_delta([r["entropy_nats"] for r in ca], [r["entropy_nats"] for r in no])}
            for f in SEPARATION_RULE["representation_features"] + ["dc_power_fraction", "input_rms"]:
                row[f"{f}_cliffs_delta"] = cliffs_delta([r[f] for r in ca], [r[f] for r in no])
                row[f"{f}_candidate_median"] = med([r[f] for r in ca])
                row[f"{f}_noise_median"] = med([r[f] for r in no])
            # deterministic chunk split of candidate windows (even / odd position in sorted source chunks)
            tch = sorted({r["source_elapsed_sec"] for r in ca})
            for half, sel_i in (("A", 0), ("B", 1)):
                keep = {t for i, t in enumerate(tch) if i % 2 == sel_i}
                ch = dist_counts([r["prediction"] for r in ca if r["source_elapsed_sec"] in keep])
                row[f"tv_distance_chunk_half_{half}"] = tv(ch, cn)
                row[f"n_candidate_chunk_half_{half}"] = sum(ch.values())
            sep_rows.append(row)
            if c["condition_type"] == "baseline":
                base[sc] = row
    for row in sep_rows:
        b = base.get(row["scenario"])
        if row["condition_type"] == "baseline" or b is None:
            row["improved_candidate_noise_separation"] = None
            continue
        rep = sum(1 for f in SEPARATION_RULE["representation_features"]
                  if row[f"{f}_cliffs_delta"] is not None and abs(row[f"{f}_cliffs_delta"]) >= SEPARATION_RULE["representation_min_abs_cliffs_delta"])
        collapse = ((row["candidate_top_share"] or 0) >= SEPARATION_RULE["single_class_collapse_share"]
                    and (row["noise_top_share"] or 0) >= SEPARATION_RULE["single_class_collapse_share"])
        crit = {
            "tv_increase": row["tv_distance"] is not None and row["tv_distance"] >= b["tv_distance"] + SEPARATION_RULE["tv_increase_over_1MSps_baseline"],
            "js_increase": row["js_divergence_bits"] is not None and row["js_divergence_bits"] > b["js_divergence_bits"],
            "not_single_class_collapse": not collapse,
            "representation_difference": rep >= SEPARATION_RULE["representation_min_features"],
            "chunk_split_consistency": all(
                row[f"tv_distance_chunk_half_{h}"] is not None and b[f"tv_distance_chunk_half_{h}"] is not None
                and row[f"tv_distance_chunk_half_{h}"] >= b[f"tv_distance_chunk_half_{h}"] + SEPARATION_RULE["per_scenario_tv_increase"]
                for h in ("A", "B")),
        }
        row.update({f"crit_{k}": v for k, v in crit.items()})
        row["tv_increase_over_baseline"] = (row["tv_distance"] - b["tv_distance"]) if row["tv_distance"] is not None else None
        row["improved_candidate_noise_separation"] = all(crit.values())
    # per-scenario consistency for all_candidates rows of conditions spanning both scenarios
    for row in sep_rows:
        if row["scenario"] == "all_candidates" and row.get("improved_candidate_noise_separation"):
            per = [r for r in sep_rows if r["condition_id"] == row["condition_id"] and r["scenario"] in SCENARIOS]
            ok = all(r["tv_distance"] is not None and base.get(r["scenario"]) and
                     r["tv_distance"] >= base[r["scenario"]]["tv_distance"] + SEPARATION_RULE["per_scenario_tv_increase"] for r in per)
            row["crit_per_scenario_consistency"] = ok
            row["improved_candidate_noise_separation"] = ok
    write_csv(out_dir / "sps_prediction_distribution.csv", dist_rows)
    write_csv(out_dir / "candidate_noise_separation.csv", sep_rows)

    # ---- RadioML reference (8 SPS per repo convention)
    log("RadioML reference ...")
    rml_sha = sha256_file(RADIOML_PATH)
    checks["radioml_dataset_hash_match"] = rml_sha == EXPECTED_RADIOML_SHA256
    with quiet():
        data = load_radioml_dict(str(RADIOML_PATH))
    rml_rows = []
    rml_raw = []
    for mod in sorted(RML2016_10A_CLASSES, key=RML2016_10A_CLASSES.get):
        for snr in RADIOML_SNRS:
            preds, fts = [], []
            for idx in RADIOML_INDICES:
                smp = data[(mod, snr)][idx].astype(np.float32)
                z = (smp[0] + 1j * smp[1]).astype(np.complex64)
                p, cf, en, fin = infer(z)
                ft = da.features(z)
                preds.append(p)
                fts.append(ft)
                rml_raw.append({"mod": mod, "snr": snr, "finite": fin})
            cnt = dist_counts(preds)
            row = {"radioml_modulation": mod, "snr_db": snr, "n": len(preds), "representation_sps_convention": 8,
                   "prediction_counts": json.dumps(dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))))}
            for f in ("rms", "autocorr_lag1", "occupied_bw_90_norm", "phase_diff_std", "dc_power_fraction", "spectral_flatness"):
                row[f"{f}_median"] = med([x[f] for x in fts])
            rml_rows.append(row)
    del data
    # descriptive distance from each real-RF condition (median stats) to RadioML class x SNR (median stats)
    feats_d = ("autocorr_lag1", "occupied_bw_90_norm", "phase_diff_std", "dc_power_fraction")
    rml_class_rows = list(rml_rows)
    spread = {f: max(float(np.percentile([r[f + "_median"] for r in rml_class_rows], 95) - np.percentile([r[f + "_median"] for r in rml_class_rows], 5)), 1e-9) for f in feats_d}
    dist_ref_rows = []
    for c in conditions:
        if not c["valid"]:
            continue
        for sc in SCENARIOS:
            for st in ("candidate", "noise_only"):
                rs = [r for r in res_rows if r["condition_id"] == c["condition_id"] and r["scenario"] == sc and r["candidate_noise_status"] == st]
                if not rs:
                    continue
                mvec = {f: med([r[f] for r in rs]) for f in feats_d}
                ds = sorted(((math.sqrt(sum(((mvec[f] - h[f + "_median"]) / spread[f]) ** 2 for f in feats_d)), h) for h in rml_class_rows),
                            key=lambda dh: dh[0])
                for rank, (d, h) in enumerate(ds[:3], 1):
                    dist_ref_rows.append({"radioml_modulation": None, "snr_db": None, "distance_from_condition": c["condition_id"],
                                     "distance_from_scenario": sc, "distance_from_status": st, "rank": rank,
                                     "nearest_radioml": f"{h['radioml_modulation']} SNR{h['snr_db']}", "standardized_distance": d,
                                     "note": "descriptive representation distance only; not a modulation identity"})
    write_csv(out_dir / "radioml_reference.csv", rml_class_rows + dist_ref_rows)

    # ---- figures (SVG from CSV)
    figs = make_figures(out_dir, da)

    # ---- validation
    iq_stat1 = os.stat(iq_path)
    log("streaming SHA-256 of raw IQ ...")
    raw_sha = sha256_file(iq_path)
    prot1 = protected_state(out_dir)
    checks["raw_iq_unchanged"] = (raw_sha == prev_man["capture"]["file_sha256_streamed"] and
                                  iq_stat0.st_size == iq_stat1.st_size and iq_stat0.st_mtime_ns == iq_stat1.st_mtime_ns)
    checks["existing_results_unchanged"] = prot0["results_tree"] == prot1["results_tree"]
    checks["original_experiment_scripts_unchanged"] = prot0["existing_script_sha256"] == prot1["existing_script_sha256"]
    checks["external_awn_unchanged"] = (prot0["awn_submodule_head"] == prot1["awn_submodule_head"] and prot1["awn_submodule_status"] == "")
    checks["external_adversarial_rf_unchanged"] = (prot0["adversarial_rf_head"] == prot1["adversarial_rf_head"] and prot1["adversarial_rf_status"] == "")
    checks["checkpoint_unchanged"] = prot0["checkpoint_sha256"] == prot1["checkpoint_sha256"] == EXPECTED_CHECKPOINT_SHA256
    checks["tracked_modifications_preserved"] = prot0["git_diff_sha256"] == prot1["git_diff_sha256"]
    checks["no_attack_invoked"] = not any(m in sys.modules for m in ("src.adapters.attack_adapter", "torchattacks", "src.adapters.iq_difgsm"))
    checks["no_defense_invoked"] = not any(m in sys.modules for m in ("src.adapters.topk_adapter", "util.defense"))
    checks["no_retraining"] = (not awn.model.training) and not any(m in sys.modules for m in ("util.training", "util.adv_training"))
    hdrs = set()
    for r in res_rows[:1] + dist_rows[:1] + sep_rows[:1] + cand_rows[:1]:
        hdrs |= set(r)
    checks["no_fabricated_true_label"] = not any(("true_label" in h) or ("accuracy" in h) or (h == "label") for h in hdrs)
    checks["no_nan_inf"] = all(r["finite"] for r in res_rows) and all(r["finite"] for r in rml_raw)
    core = ["raw_iq_unchanged", "existing_results_unchanged", "original_experiment_scripts_unchanged", "external_awn_unchanged",
            "external_adversarial_rf_unchanged", "checkpoint_unchanged", "real_awn_backend", "deterministic_event_selection",
            "noise_only_control_included", "symbol_rate_claims_require_cross_chunk_evidence", "artifact_controls_executed",
            "no_attack_invoked", "no_defense_invoked", "no_retraining", "no_fabricated_true_label", "no_nan_inf",
            "radioml_dataset_hash_match", "tracked_modifications_preserved"]
    failed = [k for k in core if not checks.get(k)]
    val = {"overall": "PASS" if not failed else "FAIL", "failed_checks": failed, **{k: bool(checks.get(k)) for k in core},
           "symbol_rate_status": status, "accepted_candidate_characteristic_rates_hz": accepted,
           "n_conditions_evaluated": sum(1 for c in conditions if c["valid"]),
           "raw_iq_sha256_streamed": raw_sha, "n_candidate_segments": len(elig), "n_noise_only_segments": len(noise_segs)}
    (out_dir / "validation.json").write_text(json.dumps(val, indent=2, default=str))
    man = {
        "experiment": "iss_symbol_rate_sps_alignment",
        "script": "experiments/diagnose_iss_symbol_rate_sps_alignment.py", "script_sha256": sha256_file(Path(__file__)),
        "command": [sys.executable] + sys.argv, "started_at": started, "finished_at": _dt.datetime.now().isoformat(),
        "wall_clock_s": time.perf_counter() - t0,
        "scope": "diagnostic only; no attack, defense, retraining, model adaptation, modulation identity or true-symbol-rate claim",
        "existing_estimator_search": {
            "terms": ["symbol rate", "baud", "clock recovery", "timing recovery", "cyclostationary", "spectral correlation",
                      "autocorrelation", "Gardner", "Mueller and Muller", "envelope spectrum", "phase-difference spectrum"],
            "result": "no existing symbol-rate estimator found",
            "nearest_existing": {"external/adversarial-rf/util/utils.py:recover_constellation": "timing-offset search at KNOWN sps",
                                 "external/adversarial-rf/util/synth_txrx.py": "demodulation at KNOWN sps",
                                 "external/adversarial-rf/plot_iq_distribution.py:cfo_correct_frame": "CFO estimate, not rate",
                                 "external/adversarial-rf/util/analog_demod.py": "phase-difference FM discriminator, not rate"}},
        "sources": {"previous_round_manifest_sha256": sha256_file(PREV_DIR / "manifest.json"),
                    "awn_predictions_sha256": sha256_file(PREV_DIR / "awn_predictions.csv"),
                    "chunk_sensing_timeline_sha256": sha256_file(PREV_DIR / "chunk_sensing_timeline.csv"),
                    "segment_manifest_sha256": sha256_file(ATTACK_RUN_DIR / "segment_manifest.csv"),
                    "domain_alignment_run": str(DA_RUN_DIR.relative_to(REPO_ROOT)),
                    "radioml_dataset_sha256": rml_sha},
        "signal_processing_params_from_previous_manifest": {k: cli[k] for k in (
            "capture_center_hz", "sample_rate_in", "sample_rate_out", "passband_hz", "fir_numtaps", "awn_preprocess")},
        "units": {sc: {k: len(v) for k, v in units[sc].items()} for sc in SCENARIOS},
        "unit_rules": {"candidate_chunk": "candidate-scenario chunk with region_count_kept > 0",
                       "noise_only_chunk": "candidate-scenario chunk with region_count_kept == 0",
                       "F2_region": f"energy-detected region length >= {F2_MIN_REGION} samples",
                       "F2_noise_slice": "equal-length slice centred in noise-only chunk index (i mod N)",
                       "noise_only_awn_windows": "previous run fixed_reference windows of noise-only chunks"},
        "estimators": {"env": "|x|^2, Welch, linear detrend", "pdiff": "angle(x[n]conj x[n-1]) mean removed, Welch",
                       "pdiff2": "(angle(x[n]conj x[n-1]) - mean)^2, Welch, linear detrend",
                       "dpdiff": "|diff(angle(x[n]conj x[n-1]))| (frequency-transition detector), Welch, linear detrend",
                       "sq": "x^2 two-sided Welch (diagnostic only)"},
        "families": {"F1_chunk": {"decimation": F1_DECIMATION, "fs_hz": fs_f1, "nperseg": list(F1_NPERSEG)},
                     "F2_region": {"fs_hz": fs1, "nperseg": list(F2_NPERSEG), "min_region_len": F2_MIN_REGION}},
        "development_disclosure": ("pdiff2 and dpdiff observables and the synthetic positive control (BPSK RRC, MSK) were "
                                   "added after scratch trials in which the synthetic controls showed the linear pdiff "
                                   "spectrum has no discrete rate line (BPSK) and env/pdiff/pdiff2 miss low-rate MSK; "
                                   "thresholds in rate_rule / separation_rule were not changed after viewing real-RF results"),
        "positive_control": {"rates_hz": list(POSCTRL_RATES), "snr_db": list(POSCTRL_SNR_DB),
                             "realizations": POSCTRL_REALIZATIONS, "modulations": list(POSCTRL_MODS)},
        "search_range_hz": list(SEARCH_HZ), "known_artifact_frequencies": known_artifacts(),
        "rate_rule": RATE_RULE, "separation_rule": SEPARATION_RULE, "target_sps": list(TARGET_SPS),
        "sps_reference_convention": "RML2016.10a: 128 samples = 16 symbols x 8 samples-per-symbol "
                                    "(external/adversarial-rf/paper/latex/sections/system_model.tex:11-12)",
        "unresolved_fallback": {"condition_type": "time_scale_sensitivity", "rates_hz": list(SENSITIVITY_RATES),
                                "source": "previous round sample_rate_sweep.csv (rates where predictions moved)",
                                "note": "not a symbol-aligned experiment"},
        "symbol_rate_status": status, "accepted_candidate_characteristic_rates_hz": accepted,
        "conditions": conditions, "awn": awn_info, "preprocessing": POLICY,
        "environment": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
                        "platform": platform.platform(), "torch_threads": torch.get_num_threads()},
        "figures": figs,
        "protected_state_before": {k: v for k, v in prot0.items() if k != "results_tree"},
        "protected_state_after": {k: v for k, v in prot1.items() if k != "results_tree"},
        "results_tree_files_checked": len(prot0["results_tree"]),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "validation_overall": val["overall"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2, default=str))
    log(f"validation overall={val['overall']} failed={failed}")
    finalize_summary(out_dir)
    val = json.loads((out_dir / "validation.json").read_text())
    log(f"meeting_summary.md written; final overall={val['overall']} failed={val['failed_checks']}")
    _LOG.close()
    return 0 if val["overall"] == "PASS" else 1


# --------------------------------------------------------------------------- figures
def make_figures(out_dir: Path, da) -> List[str]:
    fig = out_dir / "figures"
    spec = list(csv.DictReader(open(out_dir / "characteristic_rate_spectra.csv")))
    for fam in ("F1", "F2"):
        for est in RATE_ESTIMATORS:
            series = []
            for sc in SCENARIOS:
                for st in ("candidate", "noise_only"):
                    rs = [r for r in spec if r["family"] == fam and r["estimator"] == est and r["scenario"] == sc and r["unit_set"] == st]
                    if rs:
                        series.append((f"{sc[:5]} {st}",
                                       [float(r["freq_hz"]) for r in rs], [float(r["median_rel_background_db"]) for r in rs]))
            if series:
                da.svg_lines(fig / f"fig1_rate_spectrum_{fam}_{est}.svg",
                             f"{fam} {est}: median dB above running-median background, nperseg 4096",
                             "frequency (Hz)", "median relative dB", series)
    summ = list(csv.DictReader(open(out_dir / "symbol_rate_summary.csv")))
    series = []
    for sc in SCENARIOS:
        for est in RATE_ESTIMATORS:
            rs = sorted([r for r in summ if r["family"] == "F1_chunk" and r["scenario"] == sc and r["estimator"] == est],
                        key=lambda r: float(r["cluster_center_hz"]))
            if rs:
                series.append((f"{sc[:5]} {est} candidate", [float(r["cluster_center_hz"]) for r in rs], [float(r["candidate_support"]) for r in rs]))
                series.append((f"{sc[:5]} {est} noise", [float(r["cluster_center_hz"]) for r in rs], [float(r["noise_support"]) for r in rs]))
    if series:
        da.svg_lines(fig / "fig2_rate_candidate_support_candidate_vs_noise.svg",
                     "F1 cluster support: candidate vs noise-only (from symbol_rate_summary.csv)",
                     "cluster centre (Hz)", "fraction of units", series)
    dist = list(csv.DictReader(open(out_dir / "sps_prediction_distribution.csv")))
    from run_iss_real_rf_awn import CLASS_NAMES
    bars = [(f"{r['condition_id'][:28]} | {r['scenario'][:5]} | {r['candidate_noise_status'][:5]}",
             {c: float(r[f"frac_{c}"] or 0) for c in CLASS_NAMES}) for r in dist if r["scenario"] in SCENARIOS]
    da.svg_stacked(fig / "fig3_condition_vs_prediction_distribution.svg",
                   "Prediction distribution by condition (from sps_prediction_distribution.csv)", bars, CLASS_NAMES)
    sep = list(csv.DictReader(open(out_dir / "candidate_noise_separation.csv")))
    for metric, fname, yl in (("tv_distance", "fig4_condition_vs_tv_distance.svg", "TV distance"),
                              ("autocorr_lag1_cliffs_delta", "fig5_condition_vs_lag1_cliffs_delta.svg", "Cliff's delta lag-1"),
                              ("occupied_bw_90_norm_candidate_median", "fig6_condition_vs_occupied_bw.svg", "occupied bw 90% (candidate median)")):
        series = []
        for sc in SCENARIOS:
            rs = sorted([r for r in sep if r["scenario"] == sc and r[metric] not in ("", "None")],
                        key=lambda r: float(r["target_sample_rate_hz"]))
            if rs:
                series.append((sc[:5], [math.log10(float(r["target_sample_rate_hz"])) for r in rs], [float(r[metric]) for r in rs]))
        if series:
            da.svg_lines(fig / fname, f"{yl} vs log10 sample rate (from candidate_noise_separation.csv)",
                         "log10 target sample rate (Hz)", yl, series)
    return sorted(p.name for p in fig.iterdir())


# --------------------------------------------------------------------------- meeting summary
def _rd(p: Path) -> List[dict]:
    return list(csv.DictReader(open(p)))


def _f(v):
    return None if v in (None, "", "None") else float(v)


def _g(v, nd=3) -> str:
    return "N/A" if v is None else f"{v:.{nd}g}"


def _p(v) -> str:
    return "N/A" if v is None else f"{100 * v:.1f}%"


def build_summary(out_dir: Path) -> str:
    man = json.loads((out_dir / "manifest.json").read_text())
    val = json.loads((out_dir / "validation.json").read_text())
    summ = _rd(out_dir / "symbol_rate_summary.csv")
    cands = _rd(out_dir / "symbol_rate_candidates.csv")
    arts = _rd(out_dir / "artifact_controls.csv")
    sep = _rd(out_dir / "candidate_noise_separation.csv")
    dist = _rd(out_dir / "sps_prediction_distribution.csv")
    rml = _rd(out_dir / "radioml_reference.csv")
    st = man["symbol_rate_status"]
    acc = man["accepted_candidate_characteristic_rates_hz"]
    L: List[str] = []
    a = L.append
    a("# 真實 RF candidate 之 characteristic rate 估計與 SPS 對齊診斷（2026-11-08 錄波）")
    a("")
    a(f"> 本文件數值由 `{man['script']}` 讀取本目錄 CSV／JSON 產生。驗證結果為 **{val['overall']}**（failed_checks：{val['failed_checks'] or '無'}）。")
    a("> 本輪為 diagnostic：未執行對抗攻擊、Top-K defense、retraining 或 model adaptation；不推論調變類型、發射機或通訊協定，"
      "也不將任何頻譜峰值稱為真實符號率。")
    a("")
    a("## 1. 既有工具核對與方法")
    a("")
    a(f"- repo 搜尋結果：{man['existing_estimator_search']['result']}。最接近之既有程式均假設已知 sps 或僅估計 CFO：")
    for k, v in man["existing_estimator_search"]["nearest_existing"].items():
        a(f"  - `{k}`：{v}")
    a("- 本輪新增獨立 diagnostic script，未寫入 production module。")
    a("- 彼此獨立之 observable：power envelope |x|²（env）、phase difference（pdiff）與去均值後平方之 phase difference（pdiff2）；"
      "以及 phase difference 之一階差分絕對值（dpdiff，頻率轉換偵測）；x² 譜（sq）僅作 diagnostic，不納入 rate 判定。"
      "pdiff2 與 dpdiff 係於 scratch 試跑後加入：合成 BPSK positive control 中線性 pdiff 譜在已知 rate 上沒有離散譜線，"
      "合成 MSK 於 1200–4800 Bd 時 env、pdiff、pdiff2 均無法偵測；兩項修改皆依合成訊號決定，預先登錄之門檻未依真實資料調整。")
    a(f"- F1（chunk 層級）：整個 1 秒 chunk，降取樣至 {_g(man['families']['F1_chunk']['fs_hz'], 6)} S/s，Welch nperseg "
      f"{man['families']['F1_chunk']['nperseg']}。Candidate unit：有偵測 region 之 chunk；noise-only unit：無偵測 region 之 chunk。")
    a(f"- F2（region 層級）：長度 ≥ {man['families']['F2_region']['min_region_len']} samples 之偵測 region，1 MS/s，Welch nperseg "
      f"{man['families']['F2_region']['nperseg']}；noise-only 對照為等長之 noise-only chunk 片段。")
    a(f"- Unit 數：{json.dumps(man['units'], ensure_ascii=False)}。")
    a(f"- 預先登錄之接受條件（寫入 manifest，分析前建立）：{json.dumps(man['rate_rule'], ensure_ascii=False)}。")
    a("")
    pc_all = [r for r in arts if r["control"] == "estimator_positive_control"]
    blind = []
    for key in sorted({(r["modulation_of_synthetic_control"], float(r["freq_hz"]), float(r["snr_db"])) for r in pc_all}):
        rs = [r for r in pc_all if (r["modulation_of_synthetic_control"], float(r["freq_hz"]), float(r["snr_db"])) == key]
        if max(_f(r["detection_fraction"]) for r in rs) < RATE_RULE["accept_min_support_candidate"]:
            blind.append(key)
    covered = [k for k in sorted({(r["modulation_of_synthetic_control"], float(r["freq_hz"]), float(r["snr_db"])) for r in pc_all}) if k not in blind]
    a("## 2. 問題一：Drift／Burst 是否存在可重現的 candidate characteristic rate？")
    a("")
    for sc in SCENARIOS:
        a(f"- {sc}：symbol_rate_status = **{st[sc]}**" + (f"，接受之 candidate characteristic rate：{', '.join(_g(r, 6) + ' Hz' for r in acc[sc])}。" if acc[sc] else "。"))
    a("")
    if pc_all:
        a(f"- Estimator 涵蓋範圍（第 3 節 positive control）：至少一個 rate estimator 偵測比例 ≥ {RATE_RULE['accept_min_support_candidate']} 之合成條件為 "
          + "、".join(f"{m} {_g(fr, 5)} Hz／{_g(sn)} dB" for m, fr, sn in covered) + "；"
          + ("所有 estimator 均未達此比例之合成條件為 " + "、".join(f"{m} {_g(fr, 5)} Hz／{_g(sn)} dB" for m, fr, sn in blind) + "。"
             if blind else "所有合成條件均至少有一個 estimator 達此比例。"))
        if blind and not any(acc[sc] for sc in SCENARIOS):
            a("  因此 unresolved 代表真實 candidate 在上述可偵測之條件類型中，未出現跨 chunk 穩定之週期性；"
              "對於 positive control 亦無法偵測之條件類型，本輪結果不能排除其存在。")
    a("")
    a("各 scenario × family × estimator 中 candidate support 最高之前 3 個 cluster（`symbol_rate_summary.csv`）：")
    a("")
    a("| scenario | family | estimator | cluster 中心（Hz） | candidate support | noise-only support | 差距 | median ptb（dB） | 符合支持度之 FFT 長度數 | artifact | 接受 |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for sc in SCENARIOS:
        for fam in ("F1_chunk", "F2_region"):
            for est in RATE_ESTIMATORS:
                rs = sorted([r for r in summ if r["scenario"] == sc and r["family"] == fam and r["estimator"] == est],
                            key=lambda r: -_f(r["candidate_support"]))[:3]
                for r in rs:
                    a(f"| {sc} | {fam} | {est} | {_g(_f(r['cluster_center_hz']), 6)} | {_p(_f(r['candidate_support']))}（{r['candidate_units_hit']}/{r['candidate_units']}） | "
                      f"{_p(_f(r['noise_support']))}（{r['noise_units_hit']}/{r['noise_units']}） | {_g(_f(r['support_gap']))} | {_g(_f(r['median_ptb_db']))} | "
                      f"{r['fft_lengths_meeting_support']} | {r['artifact_match'] or '無'} | {r['accepted_candidate_characteristic_rate']} |")
    a("")
    vcount = {}
    for r in cands:
        if r["estimator"] in RATE_ESTIMATORS:
            k = (r["family"], r["scenario"], r["unit_set"])
            v = vcount.setdefault(k, [0, 0])
            v[0] += 1
            v[1] += r["valid"] == "True"
    a("單一 unit 層級之有效峰值比例（env、pdiff、pdiff2、dpdiff 合計，所有 FFT 長度；`symbol_rate_candidates.csv`）：")
    a("")
    a("| family | scenario | unit set | 有效峰值比例 |")
    a("|---|---|---|---|")
    for (fam, sc, us), (n, v) in sorted(vcount.items()):
        a(f"| {fam} | {sc} | {us} | {_p(v / n if n else None)}（{v}/{n}） |")
    a("")
    a("## 3. 問題二：該 rate 是否與 noise-only 有區別？")
    a("")
    any_acc = any(acc[sc] for sc in SCENARIOS)
    best_gap = {}
    for sc in SCENARIOS:
        rs = [r for r in summ if r["scenario"] == sc]
        if rs:
            best_gap[sc] = max(rs, key=lambda r: _f(r["support_gap"]))
    for sc, r in best_gap.items():
        a(f"- {sc}：所有 cluster 中 candidate 與 noise-only support 差距最大者為 {_g(_f(r['cluster_center_hz']), 6)} Hz（{r['family']}／{r['estimator']}），"
          f"candidate {_p(_f(r['candidate_support']))}、noise-only {_p(_f(r['noise_support']))}，差距 {_g(_f(r['support_gap']))}；"
          f"未符合之條件：{', '.join(k[5:] for k, v in r.items() if k.startswith('crit_') and v == 'False') or '無'}。")
    a("")
    a("Artifact controls（`artifact_controls.csv`）：已知處理頻率（6250、12500、8000 Hz 之 125/128 重取樣週期、DC、60 Hz 前 5 次諧波）"
      "附近之峰值一律判為無效；F1 以三種 FFT 長度、F2 以兩種 FFT 長度重算；所有頻譜均於單一 chunk 內計算，不跨越 1 秒 chunk 邊界。")
    hit_rows = [r for r in arts if r["control"] == "fft_length_and_artifact_hits" and r.get("n_strongest_peak_on_known_artifact") not in (None, "", "0")]
    if hit_rows:
        a("")
        a("最強峰值落在已知處理頻率之情形：")
        a("")
        a("| family | scenario | estimator | unit set | nperseg | 落在已知頻率之 unit 數／總數 | 已知頻率 |")
        a("|---|---|---|---|---|---|---|")
        for r in hit_rows:
            a(f"| {r['family']} | {r['scenario']} | {r['estimator']} | {r['unit_set']} | {r['nperseg']} | {r['n_strongest_peak_on_known_artifact']}／{r['n_units']} | {r['artifact_hits']} |")
    pc = [r for r in arts if r["control"] == "estimator_positive_control"]
    if pc:
        a("")
        a("Estimator positive control（合成 RRC BPSK，已知 rate，通過相同之 6.25 kHz 通道濾波、F1 降取樣與峰值有效性規則；"
          f"每組 {pc[0]['n_realizations']} 次實現；`artifact_controls.csv`）：")
        a("")
        a("| 合成訊號 | 已知 rate（Hz） | in-channel SNR（dB） | estimator | 偵測比例（nperseg 2048／4096／8192） |")
        a("|---|---|---|---|---|")
        keys = sorted({(r["modulation_of_synthetic_control"], float(r["freq_hz"]), float(r["snr_db"]), r["estimator"]) for r in pc})
        for md_, fr_, sn_, es_ in keys:
            fr = [r for r in pc if r["modulation_of_synthetic_control"] == md_ and float(r["freq_hz"]) == fr_
                  and float(r["snr_db"]) == sn_ and r["estimator"] == es_]
            fr.sort(key=lambda r: int(r["nperseg"]))
            a(f"| {md_} | {_g(fr_, 6)} | {_g(sn_)} | {es_} | " + "／".join(_p(_f(r["detection_fraction"])) for r in fr) + " |")
        pc_any = [r for r in pc if _f(r["detection_fraction"]) >= RATE_RULE["accept_min_support_candidate"]]
        a("")
        a(f"Positive control 中，偵測比例 ≥ {RATE_RULE['accept_min_support_candidate']} 之組合數為 {len(pc_any)}／{len(pc)}。"
          "此結果用於判讀 unresolved 是否來自 estimator 本身無法偵測已知週期。")
    a("")
    a("## 4. 問題三：4／8／16 SPS 如何改變 real-RF representation？")
    a("")
    sps_rows = [r for r in sep if r["condition_type"] == "sps_aligned"]
    if not sps_rows:
        a("由於兩個 scenario 之 symbol_rate_status 均為 unresolved，本輪未建立 4／8／16 SPS 對齊條件，也不宣稱已完成 SPS alignment。"
          "以下改以 time-scale sensitivity analysis（沿用上一輪 prediction 有變化之取樣率 62.5、31.25、15.625 kS/s）呈現，"
          "此部分不屬於 symbol-aligned experiment。")
    a("")
    a("| condition | 類型 | scenario | 目標取樣率（S/s） | SPS | candidate lag-1 中位數 | noise lag-1 中位數 | candidate 90% 佔用頻寬中位數 | noise 90% 佔用頻寬中位數 | "
      "candidate 相位差 std 中位數 | noise 相位差 std 中位數 |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sep:
        if r["scenario"] in SCENARIOS:
            a(f"| {r['condition_id']} | {r['condition_type']} | {r['scenario']} | {_g(_f(r['target_sample_rate_hz']), 6)} | {r['target_sps'] or 'N/A'} | "
              f"{_g(_f(r['autocorr_lag1_candidate_median']))} | {_g(_f(r['autocorr_lag1_noise_median']))} | "
              f"{_g(_f(r['occupied_bw_90_norm_candidate_median']))} | {_g(_f(r['occupied_bw_90_norm_noise_median']))} | "
              f"{_g(_f(r['phase_diff_std_candidate_median']))} | {_g(_f(r['phase_diff_std_noise_median']))} |")
    a("")
    a("## 5. 問題四：哪些條件讓 candidate／noise separation 增加？")
    a("")
    a(f"判定規則（預先登錄）：{json.dumps(man['separation_rule'], ensure_ascii=False)}。")
    a("")
    a("| condition | scenario | n cand／noise | TV distance | JS divergence（bits） | TV 相對 1 MS/s 增量 | candidate prediction | noise-only prediction | "
      "lag-1 Cliff's δ | 佔用頻寬 Cliff's δ | 相位差 std Cliff's δ | improved_candidate_noise_separation |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    dmap = {(r["condition_id"], r["scenario"], r["candidate_noise_status"]): r["prediction_counts"] for r in dist}
    for r in sep:
        a(f"| {r['condition_id']} | {r['scenario']} | {r['n_candidate']}／{r['n_noise_only']} | {_g(_f(r['tv_distance']))} | {_g(_f(r['js_divergence_bits']))} | "
          f"{_g(_f(r.get('tv_increase_over_baseline')))} | {dmap.get((r['condition_id'], r['scenario'], 'candidate'))} | "
          f"{dmap.get((r['condition_id'], r['scenario'], 'noise_only'))} | {_g(_f(r['autocorr_lag1_cliffs_delta']))} | "
          f"{_g(_f(r['occupied_bw_90_norm_cliffs_delta']))} | {_g(_f(r['phase_diff_std_cliffs_delta']))} | {r['improved_candidate_noise_separation'] or 'N/A（baseline）'} |")
    improved = [r for r in sep if r["improved_candidate_noise_separation"] == "True"]
    thr_d = man["separation_rule"]["representation_min_abs_cliffs_delta"]
    rep_feats = man["separation_rule"]["representation_features"]
    base_rep = {}
    for r in sep:
        if r["condition_type"] == "baseline" and r["scenario"] in SCENARIOS:
            base_rep[r["scenario"]] = [f for f in rep_feats if _f(r[f + "_cliffs_delta"]) is not None and abs(_f(r[f + "_cliffs_delta"])) >= thr_d]
    rep_diff_no_pred = (not improved) and all(len(v) >= man["separation_rule"]["representation_min_features"] for v in base_rep.values())
    improved_sps = [r for r in improved if r["condition_type"] == "sps_aligned"]
    a("")
    if improved:
        a("符合 improved_candidate_noise_separation 之條件：" + "、".join(f"{r['condition_id']}（{r['scenario']}）" for r in improved) + "。")
    else:
        a("在本輪測試條件下，沒有任何條件符合 improved_candidate_noise_separation。"
          + ("SPS alignment alone did not separate candidate from noise-only under the tested conditions." if sps_rows else
             "Time-scale sensitivity conditions did not separate candidate from noise-only under the tested conditions."))
    a("")
    a("於 1 MS/s baseline，candidate 與 noise-only 之 representation 統計 |Cliff's δ| ≥ " + _g(thr_d) + " 之特徵："
      + "；".join(f"{sc}：{', '.join(v) or '無'}" for sc, v in base_rep.items()) + "。"
      + ("由結果可知 candidate 與 noise-only 之輸入統計已有差異，但 AWN prediction distribution 在所有測試條件下均未隨之分離。"
         if rep_diff_no_pred else ""))
    a("")
    a("## 6. 問題五：8 SPS 是否比其他條件更接近可用 representation？")
    a("")
    if not sps_rows:
        a("本輪未建立 SPS 條件（characteristic rate unresolved），無法比較 8 SPS 與 4／16 SPS。RadioML 參考之 8 SPS representation 統計列於 "
          "`radioml_reference.csv`；以下為各條件與 RadioML class × SNR 之描述性最近距離（非調變判定）：")
    else:
        e8 = [r for r in sps_rows if r["target_sps"] == "8"]
        a("8 SPS 條件之判定結果：" + "、".join(f"{r['condition_id']}（{r['scenario']}）：{r['improved_candidate_noise_separation']}" for r in e8) + "。"
          "以下為各條件與 RadioML class × SNR 之描述性最近距離（非調變判定）：")
    a("")
    a("| condition | scenario | status | 最近 RadioML 群組（距離） |")
    a("|---|---|---|---|")
    near = {}
    for r in rml:
        if r.get("distance_from_condition") and r["rank"] == "1":
            near[(r["distance_from_condition"], r["distance_from_scenario"], r["distance_from_status"])] = f"{r['nearest_radioml']}（{_g(_f(r['standardized_distance']))}）"
    for (c, sc, stt), v in near.items():
        a(f"| {c} | {sc} | {stt} | {v} |")
    a("")
    a("## 7. 問題六：下一步（依本輪數據）")
    a("")
    if any_acc and improved_sps:
        a("1. 本輪有 characteristic rate 通過預先登錄條件，且 SPS 條件出現 improved_candidate_noise_separation：可考慮固定該 SPS alignment 後重跑四攻擊，"
          "並同時加入 timing recovery 以檢查視窗相位之影響。")
    elif any_acc:
        a("1. 本輪有 characteristic rate 通過預先登錄條件，但 SPS 對齊未帶來 candidate／noise separation：下一步以 timing recovery 為優先，"
          "暫不以固定 SPS 重跑四攻擊。")
    elif improved:
        a("1. Characteristic rate 未能解析，但部分 time-scale 條件出現 separation：下一步以延長觀測與 timing recovery 為優先，"
          "暫不重跑四攻擊。")
    else:
        a("1. 兩個 scenario 之 characteristic rate 均為 unresolved，且 time-scale sensitivity 條件下 candidate 與 noise-only 未分離。"
          "在缺乏可重現 rate 的情況下，timing recovery 沒有可依循之 symbol 週期；固定 SPS 重跑四攻擊亦缺乏依據。")
        if rep_diff_no_pred:
            a("2. candidate 與 noise-only 之輸入統計已有差異，AWN prediction 卻未分離；依本輪數據，限制主要出現在模型端對此類輸入之反應，"
              "可列入考慮之方向為 domain／model adaptation。真實錄波目前沒有調變標註，此方向需先取得具可信標註之真實 RF 資料。")
        else:
            a("2. 依本輪數據，可列入考慮之方向為 domain／model adaptation；真實錄波目前沒有調變標註，此方向需先取得具可信標註之真實 RF 資料。")
        if blind:
            a("3. 由於 positive control 存在 estimator 無法偵測之條件類型（第 2 節），characteristic rate 之問題並未完全排除；"
              "若後續取得較長之連續事件或較高 SNR 之錄波，可再以相同預先登錄規則重新評估，再決定是否進行 timing recovery。")
        a(("4. " if blind else "3. ") + "在上述條件改變之前，不宜以本輪結果作為重跑四攻擊之依據。")
    a("")
    a("## 8. 限制")
    a("")
    a("1. 真實錄波無調變 ground truth 與發射機身分；本輪之 characteristic rate 僅為頻譜週期性之候選，不等同於符號率。")
    a("2. 偵測 region 多數較短（F2 僅使用 ≥ 8192 samples 之 region），頻率解析度受觀測長度限制。")
    a("3. F1 以整個 chunk 計算，chunk 內未佔用部分會稀釋 candidate 之週期性。")
    a("4. 預先登錄之門檻為描述性判定規則，非統計檢定。")
    a("6. Rate estimator 為 envelope 與 phase-difference 類之頻譜週期性方法；positive control 中無法偵測之條件類型（第 2 節）為本輪方法之涵蓋限制。")
    a("5. 437.805125 MHz 與 437.821250 MHz 僅為 candidate centre frequency。")
    a("")
    return "\n".join(L)


def finalize_summary(out_dir: Path) -> None:
    text = build_summary(out_dir)
    hits = [t for t in BANNED_TERMS if t in text]
    val = json.loads((out_dir / "validation.json").read_text())
    val["meeting_summary_wording_check"] = not hits
    val["meeting_summary_banned_terms_found"] = hits
    val["no_unsupported_modulation_identity_claim"] = not any(t in text for t in ("調變為", "調變類型為", "發射機為", "協定為"))
    val["no_unsupported_true_symbol_rate_claim"] = not any(t in text for t in ("true symbol rate", "真實符號率為", "符號率為"))
    failed = [k for k in val["failed_checks"] if k not in ("meeting_summary_wording_check", "no_unsupported_modulation_identity_claim",
                                                            "no_unsupported_true_symbol_rate_claim")]
    for k in ("meeting_summary_wording_check", "no_unsupported_modulation_identity_claim", "no_unsupported_true_symbol_rate_claim"):
        if not val[k]:
            failed.append(k)
    val["failed_checks"] = failed
    val["overall"] = "PASS" if not failed else "FAIL"
    hist = val.setdefault("meeting_summary_generation_history", [])
    hist.append({"at": _dt.datetime.now().isoformat(), "script_sha256": sha256_file(Path(__file__)), "banned_terms_found": hits,
                 "overall_after": val["overall"]})
    (out_dir / "validation.json").write_text(json.dumps(val, indent=2, default=str))
    man = json.loads((out_dir / "manifest.json").read_text())
    man["validation_overall"] = val["overall"]
    man["meeting_summary_generation"] = hist
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2, default=str))
    (out_dir / "meeting_summary.md").write_text(build_summary(out_dir))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary-only":
        finalize_summary(Path(sys.argv[2]))
        raise SystemExit(0)
    raise SystemExit(main())
