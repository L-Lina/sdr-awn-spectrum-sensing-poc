"""
Domain-alignment diagnostic: why are all 1436 eligible real-RF segments of the 2026-11-08 capture
predicted AM-DSB by the clean AWN?

Diagnostic only. No adversarial attack, no Top-K defense, no training / fine-tuning, no model or
checkpoint change, no new modulation label. The existing pipeline scripts are imported read-only and
are not modified.

Inputs
------
* raw IQ (read-only memmap through run_iss_real_rf_awn.ChannelFrontEnd), signal-processing parameters
  from results/meeting_20261110/iss_awn/manifest.json (cli_args);
* the 1436 eligible segments (drift_candidate 1335, burst_candidate 101) and their input_sha256 from
  results/iss_real_rf_four_attacks_20261110_104429/segment_manifest.csv (validation PASS run), plus the
  detected region bounds from results/meeting_20261110/iss_awn/awn_predictions.csv;
* RadioML 2016.10a reference: 11 modulations x SNR {-20, -6, 6, 18} x sample_index 0..49 (deterministic).

Diagnostics
-----------
A  per-segment input statistics (same function for real RF and RadioML).
B  effective sample-rate sweep: integer decimation of the existing 1.000 MS/s channel stream with the
   existing DSP primitive scipy.signal.resample_poly (polyphase FIR anti-alias filter); a rate is
   admitted only if the computed channel-FIR x resampler response meets the anti-alias / passband
   criteria recorded in sample_rate_plan.csv. Every rate uses the same 1436 source events: a
   128-sample window centred on the same absolute time as the baseline segment.
C  preprocessing comparison: only the two policies that exist in src/sensing/normalize.py
   (radioml-native = production default for this capture, legacy-unit-power = diagnostic).
D  representation comparison (amplitude / power / autocorrelation / spectrum summaries, figures as SVG
   generated from the CSV files).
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
for _p in (REPO_ROOT, REPO_ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PREV_DIR = REPO_ROOT / "results" / "meeting_20261110" / "iss_awn"
ATTACK_RUN_DIR = REPO_ROOT / "results" / "iss_real_rf_four_attacks_20261110_104429"
RADIOML_PATH = REPO_ROOT / "data" / "RML2016.10a_dict.pkl"
EXPECTED_RADIOML_SHA256 = "b29ccc25b00d0718cd3b70ffa9158662ec83f6d9b63ffd845c7bcbe3b3096e8c"
EXPECTED_CHECKPOINT_SHA256 = "8af0458f2570c465b5bb0ebad00817944f8171d888cd7cff1324ecb258820695"
SCENARIOS = ("drift_candidate", "burst_candidate")
RADIOML_SNRS = (-20, -6, 6, 18)
RADIOML_INDICES = tuple(range(50))
DECIMATIONS = (1, 2, 4, 8, 16, 32, 64, 128)       # candidate rates 1e6 / D
POLICIES = ("radioml-native", "legacy-unit-power")  # the only policies in src/sensing/normalize.py
PASSBAND_DROOP_LIMIT_DB = -1.0
ALIAS_REJECTION_LIMIT_DB = -40.0
AUTOCORR_MAX_LAG = 32
FORBIDDEN_MODULES = ("src.adapters.attack_adapter", "torchattacks", "src.adapters.topk_adapter", "util.defense",
                     "src.adapters.iq_difgsm")
BANNED_TERMS = ["證明", "證實", "最佳", "優於", "命中", "掌握", "—", "顯示", "確認", "ASR", "攻擊成功率",
                "数据", "信息", "默认", "软件", "质量", "网络", "Claude", "Anthropic", "OpenAI", "ChatGPT",
                "AI generated", "Co-authored-by"]

FEATURES = ["mean_power", "rms", "peak_amplitude", "mean_abs_amplitude", "amplitude_cv", "std_i", "std_q",
            "iq_correlation", "dc_power_fraction", "autocorr_lag1", "autocorr_lag2", "autocorr_lag4",
            "autocorr_lag1_mean_removed", "spectral_centroid_signed", "spectral_centroid_abs",
            "occupied_bw_90_norm", "occupied_bw_99_norm", "spectral_flatness", "phase_diff_mean_abs",
            "phase_diff_std", "zero_crossing_rate_i"]
SCALE_INVARIANT = ["amplitude_cv", "iq_correlation", "dc_power_fraction", "autocorr_lag1", "autocorr_lag2",
                   "autocorr_lag4", "autocorr_lag1_mean_removed", "spectral_centroid_abs", "occupied_bw_90_norm",
                   "occupied_bw_99_norm", "spectral_flatness", "phase_diff_mean_abs", "phase_diff_std",
                   "zero_crossing_rate_i"]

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
        "existing_script_sha256": {s: sha256_file(REPO_ROOT / "experiments" / s) for s in
                                   ("run_iss_real_rf_awn.py", "run_iss_real_rf_four_attacks.py")},
        "results_tree": tree,
    }


def write_csv(path: Path, rows: List[dict], fields: Optional[List[str]] = None) -> None:
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def med(v) -> Optional[float]:
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


# --------------------------------------------------------------------------- features (Diagnostic A)
def features(z: np.ndarray) -> Dict[str, float]:
    z = z.astype(np.complex128)
    n = z.size
    p = np.abs(z) ** 2
    e = float(p.sum())
    mean_power = float(p.mean())
    a = np.abs(z)
    i, q = z.real, z.imag
    out = {
        "mean_power": mean_power,
        "rms": math.sqrt(mean_power),
        "peak_amplitude": float(a.max()),
        "mean_abs_amplitude": float(a.mean()),
        "amplitude_cv": float(a.std() / a.mean()) if a.mean() > 0 else float("nan"),
        "std_i": float(i.std()),
        "std_q": float(q.std()),
        "iq_correlation": float(np.corrcoef(i, q)[0, 1]) if i.std() > 0 and q.std() > 0 else float("nan"),
        "dc_power_fraction": float(abs(z.mean()) ** 2 / mean_power) if mean_power > 0 else float("nan"),
    }
    for k in (1, 2, 4):
        out[f"autocorr_lag{k}"] = float(abs(np.sum(z[k:] * np.conj(z[:-k]))) / e) if e > 0 else float("nan")
    zm = z - z.mean()
    em = float(np.sum(np.abs(zm) ** 2))
    out["autocorr_lag1_mean_removed"] = float(abs(np.sum(zm[1:] * np.conj(zm[:-1]))) / em) if em > 0 else float("nan")
    P = np.abs(np.fft.fftshift(np.fft.fft(z))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(n))
    Ps = P.sum()
    out["spectral_centroid_signed"] = float(np.sum(f * P) / Ps)
    out["spectral_centroid_abs"] = float(np.sum(np.abs(f) * P) / Ps)
    srt = np.sort(P)[::-1]
    cum = np.cumsum(srt) / Ps
    out["occupied_bw_90_norm"] = float((np.searchsorted(cum, 0.90) + 1) / n)
    out["occupied_bw_99_norm"] = float((np.searchsorted(cum, 0.99) + 1) / n)
    out["spectral_flatness"] = float(np.exp(np.mean(np.log(P + 1e-300))) / np.mean(P))
    d = np.angle(z[1:] * np.conj(z[:-1]))
    out["phase_diff_mean_abs"] = float(np.mean(np.abs(d)))
    out["phase_diff_std"] = float(np.std(d))
    ic = i - i.mean()
    out["zero_crossing_rate_i"] = float(np.sum(np.signbit(ic[1:]) != np.signbit(ic[:-1])) / (n - 1))
    return out


def norm_psd(z: np.ndarray) -> np.ndarray:
    P = np.abs(np.fft.fftshift(np.fft.fft(z.astype(np.complex128)))) ** 2
    return P / P.sum()


def autocorr_curve(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.complex128)
    e = float(np.sum(np.abs(z) ** 2))
    return np.array([1.0] + [abs(np.sum(z[k:] * np.conj(z[:-k]))) / e for k in range(1, AUTOCORR_MAX_LAG + 1)])


# --------------------------------------------------------------------------- sample-rate plan (Diagnostic B)
def sample_rate_plan(frontend) -> List[dict]:
    from scipy.signal import firwin, freqz

    fs = float(frontend.fs_out)
    cutoff = frontend.cutoff_hz
    stop_edge = cutoff + frontend.transition_hz / 2.0
    grid = np.linspace(0, fs / 2, 200001)
    # channel FIR runs at fs_in before the 125/128 resampler; its response at baseband frequency f
    _, h_chan = freqz(frontend.taps.astype(np.float64), worN=grid, fs=frontend.fs_in)
    g_chan = np.abs(h_chan) / np.abs(h_chan[0])
    rows = []
    for D in DECIMATIONS:
        f_out = fs / D
        row = {"decimation": D, "sample_rate_hz": f_out, "window_duration_s": 128.0 / f_out,
               "nyquist_hz": f_out / 2.0, "channel_cutoff_hz": cutoff, "channel_stopband_edge_hz": stop_edge,
               "resampler": "baseline (no further resampling)" if D == 1 else
               f"scipy.signal.resample_poly(up=1, down={D}), default kaiser(5.0) FIR, 20*{D}+1 taps"}
        if D == 1:
            row.update(resampler_gain_at_cutoff_db=0.0, worst_alias_into_passband_db=None, admitted=True,
                       reason="existing 1.000 MS/s baseline")
            rows.append(row)
            continue
        # scipy.signal.resample_poly design (documented): firwin(2*half_len+1, 1/max(up,down), window)
        h_res = firwin(2 * 10 * D + 1, 1.0 / D, window=("kaiser", 5.0))
        _, H = freqz(h_res, worN=grid, fs=fs)
        g_res = np.abs(H) / np.abs(H[0])
        g_cut = float(20 * np.log10(np.interp(cutoff, grid, g_res)))
        # components at |f| >= f_out - cutoff fold into the channel passband [-cutoff, cutoff]
        lo = f_out - cutoff
        if lo >= fs / 2:
            worst = None
        else:
            m = grid >= lo
            worst = float(20 * np.log10(max(np.max(g_res[m] * g_chan[m]), 1e-30)))
        reasons = []
        if f_out / 2.0 < cutoff:
            reasons.append(f"new Nyquist {f_out/2:.1f} Hz below channel cutoff {cutoff:.1f} Hz (passband truncated)")
        if g_cut < PASSBAND_DROOP_LIMIT_DB:
            reasons.append(f"resampler gain at channel cutoff {g_cut:.2f} dB < {PASSBAND_DROOP_LIMIT_DB} dB")
        if worst is not None and worst > ALIAS_REJECTION_LIMIT_DB:
            reasons.append(f"worst alias into passband {worst:.1f} dB > {ALIAS_REJECTION_LIMIT_DB} dB")
        row.update(resampler_gain_at_cutoff_db=g_cut, worst_alias_into_passband_db=worst, admitted=not reasons,
                   reason="; ".join(reasons) if reasons else
                   "channel FIR x resampler: passband droop and alias rejection within limits")
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- SVG figures (from CSV)
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
           "#ff7f0e", "#393b79", "#637939", "#843c39", "#7b4173"]


def svg_lines(path: Path, title: str, xlabel: str, ylabel: str, series: List[Tuple[str, List[float], List[float]]],
              logy: bool = False) -> None:
    W, H, ml, mr, mt, mb = 900, 520, 70, 230, 40, 50
    xs = [x for _, X, _ in series for x in X]
    ys = [(math.log10(y) if logy else y) for _, _, Y in series for y in Y if (y > 0 or not logy)]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if y1 == y0:
        y1 = y0 + 1
    sx = lambda x: ml + (x - x0) / (x1 - x0) * (W - ml - mr)
    sy = lambda y: H - mb - (y - y0) / (y1 - y0) * (H - mt - mb)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="{W/2 - 100}" y="22" font-size="14">{title}</text>',
           f'<line x1="{ml}" y1="{H-mb}" x2="{W-mr}" y2="{H-mb}" stroke="black"/>',
           f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{H-mb}" stroke="black"/>',
           f'<text x="{(W-mr+ml)/2-40}" y="{H-12}">{xlabel}</text>',
           f'<text x="14" y="{mt-8}">{ylabel}{" (log10)" if logy else ""}</text>']
    for t in np.linspace(x0, x1, 6):
        out.append(f'<text x="{sx(t)-15:.1f}" y="{H-mb+16}">{t:.3g}</text>')
    for t in np.linspace(y0, y1, 6):
        out.append(f'<text x="5" y="{sy(t)+4:.1f}">{t:.3g}</text>')
    for k, (name, X, Y) in enumerate(series):
        pts = [(sx(x), sy(math.log10(y) if logy else y)) for x, y in zip(X, Y) if (y > 0 or not logy)]
        c = PALETTE[k % len(PALETTE)]
        dash = ' stroke-dasharray="5,3"' if name.startswith("RadioML") else ""
        width = 2.5 if not name.startswith("RadioML") else 1.2
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="{width}"{dash} points="'
                   + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        out.append(f'<line x1="{W-mr+10}" y1="{mt+14*k}" x2="{W-mr+30}" y2="{mt+14*k}" stroke="{c}" stroke-width="{width}"{dash}/>')
        out.append(f'<text x="{W-mr+35}" y="{mt+14*k+4}">{name}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))


def svg_stacked(path: Path, title: str, bars: List[Tuple[str, Dict[str, float]]], classes: List[str]) -> None:
    W, bh, ml, mt = 1000, 18, 330, 40
    H = mt + bh * len(bars) + 80
    pw = W - ml - 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="11">',
           f'<rect width="{W}" height="{H}" fill="white"/>', f'<text x="20" y="22" font-size="14">{title}</text>']
    for r, (name, frac) in enumerate(bars):
        y = mt + r * bh
        out.append(f'<text x="5" y="{y+13}">{name}</text>')
        x = ml
        for k, c in enumerate(classes):
            w = frac.get(c, 0.0) * pw
            if w > 0:
                out.append(f'<rect x="{x:.1f}" y="{y+2}" width="{w:.1f}" height="{bh-4}" fill="{PALETTE[k % len(PALETTE)]}"/>')
            x += w
    ly = mt + len(bars) * bh + 20
    for k, c in enumerate(classes):
        out.append(f'<rect x="{ml + 60*k}" y="{ly}" width="10" height="10" fill="{PALETTE[k % len(PALETTE)]}"/>'
                   f'<text x="{ml + 60*k + 13}" y="{ly+9}">{c}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))


def make_figures(out_dir: Path) -> List[str]:
    fig = out_dir / "figures"
    fig.mkdir(exist_ok=True)
    made = []

    def series_from(csv_name, xcol, ycol, keep):
        rows = list(csv.DictReader(open(out_dir / csv_name)))
        groups = []
        for g in keep:
            rs = [r for r in rows if r["group"] == g]
            if rs:
                groups.append((g, [float(r[xcol]) for r in rs], [float(r[ycol]) for r in rs]))
        return groups

    keep = (["real_rf drift_candidate @1MS/s", "real_rf burst_candidate @1MS/s", "noise_only drift_candidate @1MS/s"]
            + [f"RadioML {m} SNR18" for m in ("AM-DSB", "AM-SSB", "WBFM", "CPFSK", "GFSK", "BPSK", "QPSK", "8PSK",
                                              "QAM16", "QAM64", "PAM4")])
    svg_lines(fig / "fig1_amplitude_histogram.svg", "Amplitude distribution (from amplitude_histogram.csv)",
              "log10 |x|", "density", series_from("amplitude_histogram.csv", "log10_amp_bin_center", "density",
                                                  keep[:3] + [f"RadioML all SNR{s}" for s in RADIOML_SNRS]))
    svg_lines(fig / "fig2_psd_comparison.svg", "Normalized PSD, 128-point (from psd_summary.csv)",
              "normalized frequency (cycles/sample)", "mean normalized power",
              series_from("psd_summary.csv", "freq_norm", "mean_norm_power", keep), logy=True)
    svg_lines(fig / "fig3_autocorrelation.svg", "Normalized |autocorrelation| (from autocorr_summary.csv)",
              "lag (samples)", "median |r(k)|", series_from("autocorr_summary.csv", "lag", "median_abs_autocorr", keep))
    svg_lines(fig / "fig4_power_distribution.svg", "Mean power per segment (from power_histogram.csv)",
              "log10 mean power", "density", series_from("power_histogram.csv", "log10_power_bin_center", "density",
                                                         keep[:3] + [f"RadioML all SNR{s}" for s in RADIOML_SNRS]))
    dist = list(csv.DictReader(open(out_dir / "prediction_distribution.csv")))
    from run_iss_real_rf_awn import CLASS_NAMES
    bars = []
    for r in dist:
        if r["domain"] != "real_rf":
            continue
        frac = {c: float(r[f"frac_{c}"]) for c in CLASS_NAMES}
        bars.append((f"{r['scenario'][:5]} | {r['condition']}", frac))
    svg_stacked(fig / "fig5_prediction_distribution_real_rf.svg",
                "Real-RF clean AWN prediction distribution by sample rate / preprocessing (from prediction_distribution.csv)",
                bars, CLASS_NAMES)
    made = sorted(p.name for p in fig.iterdir())
    return made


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
    _LOG = open(out_dir / "run.log", "w")
    t0 = time.perf_counter()
    started = _dt.datetime.now().isoformat()

    import torch
    torch.set_num_interop_threads(args.interop_threads)
    torch.set_num_threads(args.torch_threads)
    from scipy.signal import resample_poly
    import run_iss_real_rf_awn as rf
    from src.adapters.awn_adapter import AWNModelAdapter
    from src.sensing.normalize import AWN_PREPROCESS_POLICIES, apply_awn_preprocess, to_awn_input
    from src.sensing.radioml_source import RML2016_10A_CLASSES, load_radioml_dict

    checks: Dict[str, object] = {}
    log("protected-state snapshot ...")
    prot0 = protected_state(out_dir)
    prev_man = json.loads((PREV_DIR / "manifest.json").read_text())
    cli = prev_man["cli_args"]
    iq_path = REPO_ROOT / cli["iq_path"]
    iq_stat0 = os.stat(iq_path)
    checks["policies_exist_in_repo"] = tuple(POLICIES) == tuple(sorted(AWN_PREPROCESS_POLICIES, reverse=True)) or \
        set(POLICIES) == set(AWN_PREPROCESS_POLICIES)

    awn = AWNModelAdapter(str(REPO_ROOT / cli["checkpoint"]), device="cpu")
    with quiet():
        awn_info = rf.verify_real_awn(awn, REPO_ROOT / cli["checkpoint"])
    checks["real_awn_loaded"] = awn.status == "ok" and awn.backend_name == rf._REAL_MODEL_SOURCE
    checks["checkpoint_unchanged"] = prot0["checkpoint_sha256"] == EXPECTED_CHECKPOINT_SHA256

    def infer(x: np.ndarray) -> Tuple[int, float, float, np.ndarray]:
        with quiet():
            pred, conf, probs, meta, _ = rf.infer_one(awn, x)
        if meta["awn_status"] != "ok":
            raise RuntimeError(f"AWN fallback {meta}")
        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-300, None))))
        return pred, conf, ent, probs

    def awn_input(seg: np.ndarray, policy: str) -> np.ndarray:
        with quiet():
            return to_awn_input(apply_awn_preprocess(seg[np.newaxis, :].astype(np.complex64), policy=policy),
                                seg_len=rf.AWN_SEG_LEN)

    # ---- frontend + sample-rate plan
    with quiet():
        fe = rf.ChannelFrontEnd(iq_path=iq_path, fs_in=cli["sample_rate_in"], fc_hz=cli["capture_center_hz"],
                                fs_out=cli["sample_rate_out"], passband_hz=cli["passband_hz"], numtaps=cli["fir_numtaps"])
    plan = sample_rate_plan(fe)
    write_csv(out_dir / "sample_rate_plan.csv", plan)
    rates = [r for r in plan if r["admitted"]]
    for r in plan:
        log(f"[rate-plan] D={r['decimation']} fs={r['sample_rate_hz']:.1f} admitted={r['admitted']} {r['reason']}")

    # ---- eligible segments (validated previous run) + region bounds
    segman = list(csv.DictReader(open(ATTACK_RUN_DIR / "segment_manifest.csv")))
    prevp = {(r["scenario"], float(r["elapsed_sec"]), int(r["region_idx"])): r
             for r in csv.DictReader(open(PREV_DIR / "awn_predictions.csv")) if r["selection_mode"] == "energy_detected"}
    segs = []
    for r in segman:
        key = (r["scenario"], float(r["source_elapsed_sec"]), int(r["region_index"]))
        p = prevp[key]
        segs.append({"scenario": r["scenario"], "elapsed_sec": key[1], "region_idx": key[2],
                     "stable_segment_id": r["stable_segment_id"], "segment_start": int(r["segment_start"]),
                     "input_sha256": r["input_sha256"], "clean_pred_prev": r["clean_pred"],
                     "region_start": int(p["detected_region_start"]), "region_end": int(p["detected_region_end"]),
                     "candidate_hz": float(r["candidate_center_hz"]), "segment_set": "eligible"})
    checks["eligible_segment_count_1436"] = len(segs) == 1436
    # noise-only control (same candidate scenarios): every fixed_reference window of a chunk in which the
    # previous run kept no occupied region. Deterministic; not part of the 1436 eligible segments.
    chunk_tl = {(r["scenario"], float(r["elapsed_sec"])): r for r in csv.DictReader(open(PREV_DIR / "chunk_sensing_timeline.csv"))}
    n_noise = 0
    for r in csv.DictReader(open(PREV_DIR / "awn_predictions.csv")):
        if (r["selection_mode"] == "fixed_reference" and r["scenario"] in SCENARIOS
                and int(chunk_tl[(r["scenario"], float(r["elapsed_sec"]))]["region_count_kept"]) == 0):
            t = float(r["elapsed_sec"])
            segs.append({"scenario": r["scenario"], "elapsed_sec": t, "region_idx": None,
                         "stable_segment_id": f"{r['scenario']}|t{int(t):04d}|fixed_reference",
                         "segment_start": int(r["segment_start"]), "input_sha256": r["input_sha256"],
                         "clean_pred_prev": r["predicted_modulation"], "region_start": None, "region_end": None,
                         "candidate_hz": float(r["candidate_center_frequency_hz"]), "segment_set": "noise_only_control"})
            n_noise += 1
    checks["noise_only_control_selected"] = n_noise > 0
    SETS = ("eligible", "noise_only_control")
    by_chunk: Dict[Tuple[str, float], List[dict]] = {}
    for s in segs:
        by_chunk.setdefault((s["scenario"], s["elapsed_sec"]), []).append(s)

    # ---- reconstruct per chunk, resample, extract windows
    chunk_cache: Dict[Tuple[str, float], np.ndarray] = {}

    def chunk(sc: str, t: float, fc: float) -> np.ndarray:
        k = (sc, t)
        if k not in chunk_cache:
            chunk_cache[k] = fe.chunk(t, fc)[0]
        return chunk_cache[k]

    windows: Dict[Tuple[str, int], np.ndarray] = {}   # (stable_id, D) -> complex64[128]
    win_meta: Dict[Tuple[str, int], dict] = {}
    n_sha_ok = n_cont_ok = 0
    fs = float(fe.fs_out)
    for (sc, t), ss in sorted(by_chunk.items()):
        fc = ss[0]["candidate_hz"]
        z_prev, z_cur, z_next = chunk(sc, t - 1, fc), chunk(sc, t, fc), chunk(sc, t + 1, fc)
        stream = np.concatenate([z_prev, z_cur, z_next])
        off = z_prev.size
        dec = {D["decimation"]: (stream if D["decimation"] == 1 else
                                 resample_poly(stream, 1, D["decimation"]).astype(np.complex64)) for D in rates}
        for s in ss:
            base = z_cur[s["segment_start"]: s["segment_start"] + 128]
            x_base = awn_input(base, cli["awn_preprocess"])
            sha_ok = rf.sha256_array(x_base) == s["input_sha256"]
            n_sha_ok += sha_ok
            centre = off + s["segment_start"] + 64
            for R in rates:
                D = R["decimation"]
                m0 = int(round(centre / D)) - 64
                w = dec[D][m0: m0 + 128].astype(np.complex64)
                if w.size != 128:
                    raise RuntimeError(f"window out of range {s['stable_segment_id']} D={D}")
                if D == 1:
                    cont = bool(np.array_equal(w, base))
                    n_cont_ok += cont
                    w = base
                lo, hi = s["segment_start"] + 64 - 64 * D, s["segment_start"] + 64 + 64 * D
                frac = None
                if s["region_start"] is not None:
                    ov = max(0, min(hi, s["region_end"]) - max(lo, s["region_start"]))
                    frac = ov / float(hi - lo)
                windows[(s["stable_segment_id"], D)] = w
                win_meta[(s["stable_segment_id"], D)] = {
                    "window_start_in_chunk_1MSps": lo, "window_end_in_chunk_1MSps": hi,
                    "window_in_detected_region_fraction": frac,
                    "window_crosses_chunk_boundary": bool(lo < 0 or hi > fe.fs_out)}
        for k in [k for k in chunk_cache if k[0] == sc and k[1] < t]:
            del chunk_cache[k]
        log(f"[reconstruct] {sc} t={t:.0f}s segments={len(ss)}")
    checks["baseline_segments_sha256_match"] = n_sha_ok == len(segs)
    checks["baseline_continuity_concat_equals_original"] = n_cont_ok == len(segs)

    # ---- real-RF features + inference (rates x policies)
    feat_rows, pred_rows = [], []
    for s in segs:
        for R in rates:
            D = R["decimation"]
            w = windows[(s["stable_segment_id"], D)]
            fr = {"domain": "real_rf", "segment_set": s["segment_set"], "scenario": s["scenario"],
                  "stable_segment_id": s["stable_segment_id"],
                  "source_elapsed_sec": s["elapsed_sec"], "region_index": s["region_idx"], "decimation": D,
                  "sample_rate_hz": R["sample_rate_hz"], "window_duration_s": R["window_duration_s"],
                  **win_meta[(s["stable_segment_id"], D)], **features(w)}
            feat_rows.append(fr)
            for pol in POLICIES:
                x = awn_input(w, pol)
                pred, conf, ent, probs = infer(x)
                pred_rows.append({"segment_set": s["segment_set"], "scenario": s["scenario"],
                                  "stable_segment_id": s["stable_segment_id"],
                                  "decimation": D, "sample_rate_hz": R["sample_rate_hz"],
                                  "window_duration_s": R["window_duration_s"], "policy": pol,
                                  "clean_pred": rf.CLASS_NAMES[pred], "confidence": conf, "entropy_nats": ent,
                                  "prob_AM-DSB": float(probs[RML2016_10A_CLASSES["AM-DSB"]]),
                                  "awn_input_power": float(np.mean(x.astype(np.float64) ** 2) * 2),
                                  "awn_input_abs_max": float(np.max(np.abs(x))),
                                  "finite": bool(np.isfinite(x).all() and np.isfinite(probs).all()),
                                  "window_in_detected_region_fraction":
                                      win_meta[(s["stable_segment_id"], D)]["window_in_detected_region_fraction"]})
        if len(pred_rows) % 2000 < len(rates) * len(POLICIES):
            log(f"[infer] real-RF rows {len(pred_rows)}")
    base_rows = {r["stable_segment_id"]: r for r in pred_rows if r["decimation"] == 1 and r["policy"] == cli["awn_preprocess"]}
    checks["baseline_clean_pred_matches_previous"] = all(
        base_rows[s["stable_segment_id"]]["clean_pred"] == s["clean_pred_prev"] for s in segs)
    write_csv(out_dir / "real_rf_feature_stats.csv", feat_rows)
    write_csv(out_dir / "real_rf_predictions_long.csv", pred_rows)

    # ---- RadioML reference
    log("loading RadioML 2016.10a ...")
    rml_sha = sha256_file(RADIOML_PATH)
    checks["radioml_dataset_hash_match"] = rml_sha == EXPECTED_RADIOML_SHA256
    with quiet():
        data = load_radioml_dict(str(RADIOML_PATH))
    rml_feat, rml_pred = [], []
    rml_windows: Dict[Tuple[str, int], List[np.ndarray]] = {}
    for mod in sorted(RML2016_10A_CLASSES, key=RML2016_10A_CLASSES.get):
        for snr in RADIOML_SNRS:
            for idx in RADIOML_INDICES:
                smp = data[(mod, snr)][idx].astype(np.float32)
                z = (smp[0] + 1j * smp[1]).astype(np.complex64)
                rml_windows.setdefault((mod, snr), []).append(z)
                rml_feat.append({"domain": "radioml", "radioml_modulation": mod, "snr_db": snr, "sample_index": idx,
                                 **features(z)})
                for pol in POLICIES:
                    x = awn_input(z, pol)
                    if pol == "radioml-native" and not np.array_equal(x[0], smp):
                        raise RuntimeError("radioml-native path altered the RadioML sample")
                    pred, conf, ent, probs = infer(x)
                    rml_pred.append({"radioml_modulation": mod, "snr_db": snr, "sample_index": idx, "policy": pol,
                                     "clean_pred": rf.CLASS_NAMES[pred], "confidence": conf, "entropy_nats": ent,
                                     "prob_AM-DSB": float(probs[RML2016_10A_CLASSES["AM-DSB"]]),
                                     "awn_input_power": float(np.mean(x.astype(np.float64) ** 2) * 2),
                                     "finite": bool(np.isfinite(probs).all())})
    del data
    write_csv(out_dir / "radioml_feature_stats.csv", rml_feat)
    write_csv(out_dir / "radioml_predictions_long.csv", rml_pred)
    log(f"RadioML reference: {len(rml_feat)} samples")

    # ---- aggregates: sample-rate sweep, preprocessing sweep, prediction distribution
    def agg(rows: List[dict]) -> dict:
        n = len(rows)
        cnt = {}
        for r in rows:
            cnt[r["clean_pred"]] = cnt.get(r["clean_pred"], 0) + 1
        return {"n": n, "n_AM-DSB": cnt.get("AM-DSB", 0), "frac_AM-DSB": cnt.get("AM-DSB", 0) / n if n else None,
                "n_distinct_pred": len(cnt), "top_pred": max(cnt, key=cnt.get) if cnt else None,
                "prediction_counts": json.dumps(dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])))),
                "confidence_median": med([r["confidence"] for r in rows]),
                "entropy_median_nats": med([r["entropy_nats"] for r in rows]),
                "prob_AM-DSB_median": med([r["prob_AM-DSB"] for r in rows]),
                "awn_input_power_median": med([r["awn_input_power"] for r in rows]),
                "_cnt": cnt}

    def tv(c1: dict, c2: dict) -> float:
        n1, n2 = sum(c1.values()), sum(c2.values())
        ks = set(c1) | set(c2)
        return 0.5 * sum(abs(c1.get(k, 0) / n1 - c2.get(k, 0) / n2) for k in ks)

    sweep, presweep, dist = [], [], []
    classes = list(rf.CLASS_NAMES)
    cohorts = [(ss_, sc) for ss_ in SETS for sc in SCENARIOS + ("all_candidates",)]
    for sset, sc in cohorts:
        sel = (lambda r, sset=sset, sc=sc: r["segment_set"] == sset and (sc == "all_candidates" or r["scenario"] == sc))
        for pol in POLICIES:
            base = [r for r in pred_rows if sel(r) and r["decimation"] == 1 and r["policy"] == pol]
            base_pred = {r["stable_segment_id"]: r["clean_pred"] for r in base}
            base_c = agg(base)["_cnt"]
            for R in rates:
                D = R["decimation"]
                rs = [r for r in pred_rows if sel(r) and r["decimation"] == D and r["policy"] == pol]
                a = agg(rs)
                same = sum(1 for r in rs if r["clean_pred"] == base_pred[r["stable_segment_id"]])
                wf = [r["window_in_detected_region_fraction"] for r in rs if r["window_in_detected_region_fraction"] is not None]
                full = [r for r in rs if r["window_in_detected_region_fraction"] is not None and r["window_in_detected_region_fraction"] >= 1.0]
                part = [r for r in rs if r["window_in_detected_region_fraction"] is not None and r["window_in_detected_region_fraction"] < 1.0]
                af, apt = agg(full), agg(part)
                sweep.append({"segment_set": sset, "scenario": sc, "policy": pol, "decimation": D,
                              "sample_rate_hz": R["sample_rate_hz"], "window_duration_s": R["window_duration_s"],
                              **{k: v for k, v in a.items() if not k.startswith("_")},
                              "frac_same_pred_as_1MSps": same / len(rs) if rs else None,
                              "tv_distance_vs_1MSps": tv(a["_cnt"], base_c) if rs else None,
                              "window_in_region_fraction_median": med(wf),
                              "n_window_fully_in_region": len(full) if wf else None,
                              "frac_AM-DSB_window_fully_in_region": af["frac_AM-DSB"] if wf else None,
                              "prediction_counts_window_fully_in_region": af["prediction_counts"] if wf else None,
                              "n_window_partly_outside_region": len(part) if wf else None,
                              "frac_AM-DSB_window_partly_outside_region": apt["frac_AM-DSB"] if wf else None})
            per = {}
            for r in pred_rows:
                if sel(r) and r["policy"] == pol:
                    per.setdefault(r["stable_segment_id"], set()).add(r["clean_pred"])
            nd = [len(v) for v in per.values()]
            sweep.append({"segment_set": sset, "scenario": sc, "policy": pol, "decimation": "all_admitted",
                          "n": len(nd),
                          "frac_segments_stable_across_rates": sum(1 for v in nd if v == 1) / len(nd) if nd else None,
                          "median_distinct_preds_per_segment": med(nd)})
        for R in rates:
            D = R["decimation"]
            ra = agg([r for r in pred_rows if sel(r) and r["decimation"] == D and r["policy"] == "radioml-native"])
            rb = agg([r for r in pred_rows if sel(r) and r["decimation"] == D and r["policy"] == "legacy-unit-power"])
            for pol, a in (("radioml-native", ra), ("legacy-unit-power", rb)):
                presweep.append({"domain": "real_rf", "segment_set": sset, "scenario": sc, "radioml_snr_db": None,
                                 "decimation": D, "sample_rate_hz": R["sample_rate_hz"], "policy": pol,
                                 "policy_role": "production default for this capture" if pol == cli["awn_preprocess"]
                                 else "diagnostic only (not a production change)",
                                 **{k: v for k, v in a.items() if not k.startswith("_")},
                                 "tv_distance_vs_other_policy": tv(ra["_cnt"], rb["_cnt"])})
            if sc != "all_candidates":
                for pol in POLICIES:
                    rs = [r for r in pred_rows if sel(r) and r["decimation"] == D and r["policy"] == pol]
                    a = agg(rs)
                    dist.append({"domain": "real_rf", "segment_set": sset, "scenario": sc, "radioml_modulation": None,
                                 "snr_db": None, "condition": f"{sset} {R['sample_rate_hz']/1e3:g} kS/s {pol}",
                                 "decimation": D, "policy": pol, "n": a["n"],
                                 **{f"frac_{c}": a["_cnt"].get(c, 0) / a["n"] for c in classes},
                                 "confidence_median": a["confidence_median"], "entropy_median_nats": a["entropy_median_nats"]})
    # RadioML reference under both policies (true labels exist for RadioML only)
    for snr in RADIOML_SNRS + ("all",):
        ra = agg([r for r in rml_pred if (snr == "all" or r["snr_db"] == snr) and r["policy"] == "radioml-native"])
        rb = agg([r for r in rml_pred if (snr == "all" or r["snr_db"] == snr) and r["policy"] == "legacy-unit-power"])
        for pol, a in (("radioml-native", ra), ("legacy-unit-power", rb)):
            presweep.append({"domain": "radioml", "segment_set": "radioml_reference", "scenario": None,
                             "radioml_snr_db": snr, "decimation": None, "sample_rate_hz": None, "policy": pol,
                             "policy_role": "AWN training-domain preprocessing" if pol == "radioml-native"
                             else "diagnostic only",
                             **{k: v for k, v in a.items() if not k.startswith("_")},
                             "tv_distance_vs_other_policy": tv(ra["_cnt"], rb["_cnt"])})
    sweep_fields = ["segment_set", "scenario", "policy", "decimation", "sample_rate_hz", "window_duration_s", "n",
                    "n_AM-DSB", "frac_AM-DSB", "n_distinct_pred", "top_pred", "prediction_counts", "confidence_median",
                    "entropy_median_nats", "prob_AM-DSB_median", "awn_input_power_median", "frac_same_pred_as_1MSps",
                    "tv_distance_vs_1MSps", "window_in_region_fraction_median", "n_window_fully_in_region",
                    "frac_AM-DSB_window_fully_in_region", "prediction_counts_window_fully_in_region",
                    "n_window_partly_outside_region", "frac_AM-DSB_window_partly_outside_region",
                    "frac_segments_stable_across_rates", "median_distinct_preds_per_segment"]
    write_csv(out_dir / "sample_rate_sweep.csv", sweep, sweep_fields)
    write_csv(out_dir / "preprocessing_sweep.csv", presweep)

    for mod in classes:
        for snr in RADIOML_SNRS:
            for pol in POLICIES:
                rs = [r for r in rml_pred if r["radioml_modulation"] == mod and r["snr_db"] == snr and r["policy"] == pol]
                a = agg(rs)
                dist.append({"domain": "radioml", "segment_set": "radioml_reference", "scenario": None,
                             "radioml_modulation": mod, "snr_db": snr,
                             "condition": f"RadioML {mod} SNR{snr} {pol}", "decimation": None, "policy": pol,
                             "n": a["n"], **{f"frac_{c}": a["_cnt"].get(c, 0) / a["n"] for c in classes},
                             "confidence_median": a["confidence_median"], "entropy_median_nats": a["entropy_median_nats"]})
    write_csv(out_dir / "prediction_distribution.csv", dist)

    # ---- Diagnostic D summaries
    groups: Dict[str, List[np.ndarray]] = {}
    for s in segs:
        for R in rates:
            pre = "real_rf" if s["segment_set"] == "eligible" else "noise_only"
            groups.setdefault(f"{pre} {s['scenario']} @{R['sample_rate_hz']/1e3:g}kS/s" if R["decimation"] != 1
                              else f"{pre} {s['scenario']} @1MS/s", []).append(windows[(s["stable_segment_id"], R["decimation"])])
    for (mod, snr), ws in rml_windows.items():
        groups[f"RadioML {mod} SNR{snr}"] = ws
        groups.setdefault(f"RadioML all SNR{snr}", []).extend(ws)
    fsumm, psd_rows, ac_rows, amp_rows, pw_rows = [], [], [], [], []
    feat_by_group: Dict[str, List[dict]] = {}
    for fr in feat_rows:
        pre = "real_rf" if fr["segment_set"] == "eligible" else "noise_only"
        g = (f"{pre} {fr['scenario']} @1MS/s" if fr["decimation"] == 1
             else f"{pre} {fr['scenario']} @{fr['sample_rate_hz']/1e3:g}kS/s")
        feat_by_group.setdefault(g, []).append(fr)
    for fr in rml_feat:
        feat_by_group.setdefault(f"RadioML {fr['radioml_modulation']} SNR{fr['snr_db']}", []).append(fr)
        feat_by_group.setdefault(f"RadioML all SNR{fr['snr_db']}", []).append(fr)
    for g, rs in feat_by_group.items():
        row = {"group": g, "n": len(rs)}
        for f in FEATURES:
            v = [r[f] for r in rs]
            row[f"{f}_median"] = med(v)
            row[f"{f}_p05"] = float(np.nanpercentile(v, 5))
            row[f"{f}_p95"] = float(np.nanpercentile(v, 95))
        fsumm.append(row)
    write_csv(out_dir / "feature_summary.csv", fsumm)
    abins = np.linspace(-6, 1, 71)
    pbins = np.linspace(-12, 1, 66)
    freqs = np.fft.fftshift(np.fft.fftfreq(128))
    for g, ws in groups.items():
        W = np.stack(ws)
        psd = np.mean([norm_psd(w) for w in W], axis=0)
        for k in range(128):
            psd_rows.append({"group": g, "freq_norm": float(freqs[k]), "mean_norm_power": float(psd[k])})
        ac = np.median(np.stack([autocorr_curve(w) for w in W]), axis=0)
        for k in range(AUTOCORR_MAX_LAG + 1):
            ac_rows.append({"group": g, "lag": k, "median_abs_autocorr": float(ac[k])})
        la = np.log10(np.clip(np.abs(W).ravel(), 1e-12, None))
        h, _ = np.histogram(la, bins=abins, density=True)
        for k in range(h.size):
            amp_rows.append({"group": g, "log10_amp_bin_center": float((abins[k] + abins[k + 1]) / 2), "density": float(h[k])})
        lp = np.log10(np.clip(np.mean(np.abs(W) ** 2, axis=1), 1e-30, None))
        h, _ = np.histogram(lp, bins=pbins, density=True)
        for k in range(h.size):
            pw_rows.append({"group": g, "log10_power_bin_center": float((pbins[k] + pbins[k + 1]) / 2), "density": float(h[k])})
    write_csv(out_dir / "psd_summary.csv", psd_rows)
    write_csv(out_dir / "autocorr_summary.csv", ac_rows)
    write_csv(out_dir / "amplitude_histogram.csv", amp_rows)
    write_csv(out_dir / "power_histogram.csv", pw_rows)

    # scale-invariant feature distance of each real-RF group (medians) to each RadioML class x SNR (medians),
    # standardized by the pooled RadioML spread (p95 - p05) of that feature. Descriptive only, no label.
    rml_all = [r for r in rml_feat]
    spread = {f: max(float(np.nanpercentile([r[f] for r in rml_all], 95) - np.nanpercentile([r[f] for r in rml_all], 5)), 1e-12)
              for f in SCALE_INVARIANT}
    fs_by = {r["group"]: r for r in fsumm}
    dist_rows = []
    for g in [g for g in fs_by if g.startswith("real_rf") or g.startswith("noise_only")]:
        ds = []
        for mod in classes:
            for snr in RADIOML_SNRS:
                h = fs_by[f"RadioML {mod} SNR{snr}"]
                d = math.sqrt(sum(((fs_by[g][f"{f}_median"] - h[f"{f}_median"]) / spread[f]) ** 2 for f in SCALE_INVARIANT))
                ds.append((d, mod, snr))
        ds.sort()
        for rank, (d, mod, snr) in enumerate(ds[:5], 1):
            dist_rows.append({"real_rf_group": g, "rank": rank, "radioml_modulation": mod, "snr_db": snr,
                              "standardized_distance": d, "features": "|".join(SCALE_INVARIANT),
                              "standardization": "RadioML pooled p95-p05 per feature"})
    write_csv(out_dir / "feature_distance_to_radioml.csv", dist_rows)

    figs = make_figures(out_dir)

    # ---- validation
    forbidden_loaded = [m for m in FORBIDDEN_MODULES if m in sys.modules]
    iq_stat1 = os.stat(iq_path)
    log("streaming SHA-256 of raw IQ ...")
    raw_sha = sha256_file(iq_path)
    prot1 = protected_state(out_dir)
    pk = ["git_head", "git_branch", "git_diff_sha256", "git_diff_name_only", "awn_submodule_head", "awn_submodule_status",
          "adversarial_rf_head", "adversarial_rf_status", "checkpoint_sha256", "existing_script_sha256"]
    checks["raw_iq_unchanged"] = (raw_sha == prev_man["capture"]["file_sha256_streamed"]
                                  and iq_stat0.st_size == iq_stat1.st_size and iq_stat0.st_mtime_ns == iq_stat1.st_mtime_ns)
    checks["existing_results_unchanged"] = prot0["results_tree"] == prot1["results_tree"]
    checks["protected_paths_unchanged"] = all(prot0[k] == prot1[k] for k in pk)
    checks["checkpoint_unchanged"] = checks["checkpoint_unchanged"] and prot1["checkpoint_sha256"] == EXPECTED_CHECKPOINT_SHA256
    checks["deterministic_sample_selection"] = (checks["eligible_segment_count_1436"] and checks["noise_only_control_selected"]
                                                and checks["baseline_segments_sha256_match"]
                                                and len(rml_feat) == 11 * len(RADIOML_SNRS) * len(RADIOML_INDICES))
    ids_per_rate = {D: {r["stable_segment_id"] for r in pred_rows if r["decimation"] == D} for D in (R["decimation"] for R in rates)}
    checks["same_source_events_across_sample_rates"] = len({frozenset(v) for v in ids_per_rate.values()}) == 1
    checks["anti_alias_filtering_applied_where_required"] = all(
        (R["decimation"] == 1) or ("resample_poly" in R["resampler"] and R["worst_alias_into_passband_db"] is not None
                                   and R["worst_alias_into_passband_db"] <= ALIAS_REJECTION_LIMIT_DB) for R in rates)
    checks["no_attack_code_invoked"] = not any(m in sys.modules for m in ("src.adapters.attack_adapter", "torchattacks",
                                                                          "src.adapters.iq_difgsm"))
    checks["no_defense_code_invoked"] = not any(m in sys.modules for m in ("src.adapters.topk_adapter", "util.defense"))
    real_hdrs = set(feat_rows[0]) | set(pred_rows[0])
    checks["no_fabricated_labels"] = not any(("true_label" in h) or ("label" in h) or ("accuracy" in h) for h in real_hdrs)
    checks["no_nan_inf"] = (all(r["finite"] for r in pred_rows) and all(r["finite"] for r in rml_pred)
                            and all(np.isfinite(w).all() for w in windows.values()))
    core = ["raw_iq_unchanged", "existing_results_unchanged", "real_awn_loaded", "checkpoint_unchanged",
            "deterministic_sample_selection", "same_source_events_across_sample_rates",
            "anti_alias_filtering_applied_where_required", "no_attack_code_invoked", "no_defense_code_invoked",
            "no_fabricated_labels", "no_nan_inf", "protected_paths_unchanged", "baseline_segments_sha256_match",
            "baseline_continuity_concat_equals_original", "baseline_clean_pred_matches_previous",
            "radioml_dataset_hash_match", "policies_exist_in_repo"]
    failed = [k for k in core if not checks.get(k)]
    val = {"overall": "PASS" if not failed else "FAIL", "failed_checks": failed,
           **{k: bool(checks.get(k)) for k in core}, "all_checks": {k: bool(v) for k, v in checks.items()},
           "forbidden_modules_loaded": forbidden_loaded, "raw_iq_sha256_streamed": raw_sha,
           "n_real_rf_eligible_segments": sum(1 for x in segs if x["segment_set"] == "eligible"),
           "n_noise_only_control_segments": sum(1 for x in segs if x["segment_set"] == "noise_only_control"),
           "n_radioml_reference": len(rml_feat),
           "admitted_decimations": [R["decimation"] for R in rates],
           "excluded_decimations": [{"decimation": R["decimation"], "reason": R["reason"]} for R in plan if not R["admitted"]]}
    (out_dir / "validation.json").write_text(json.dumps(val, indent=2, default=str))

    man = {
        "experiment": "iss_real_rf_domain_alignment",
        "script": "experiments/diagnose_real_rf_awn_domain_alignment.py",
        "script_sha256": sha256_file(Path(__file__)), "command": [sys.executable] + sys.argv,
        "started_at": started, "finished_at": _dt.datetime.now().isoformat(), "wall_clock_s": time.perf_counter() - t0,
        "research_question": "Why are all 1436 eligible real-RF segments predicted AM-DSB by the clean AWN?",
        "scope": "domain-alignment diagnostic; no attack, no defense, no training/fine-tuning, no model/checkpoint change",
        "sources": {"previous_round_manifest": "results/meeting_20261110/iss_awn/manifest.json",
                    "previous_round_manifest_sha256": sha256_file(PREV_DIR / "manifest.json"),
                    "awn_predictions_sha256": sha256_file(PREV_DIR / "awn_predictions.csv"),
                    "segment_manifest": "results/iss_real_rf_four_attacks_20261110_104429/segment_manifest.csv",
                    "segment_manifest_sha256": sha256_file(ATTACK_RUN_DIR / "segment_manifest.csv"),
                    "radioml_dataset": str(RADIOML_PATH.relative_to(REPO_ROOT)), "radioml_dataset_sha256": rml_sha},
        "signal_processing_params_from_previous_manifest": {k: cli[k] for k in (
            "capture_center_hz", "sample_rate_in", "sample_rate_out", "passband_hz", "fir_numtaps", "sensing_window",
            "threshold_factor", "min_region_len", "merge_gap", "alignment_policy", "segment_hop", "awn_preprocess")},
        "noise_floor_calibration_from_previous_manifest": {k: v["noise_floor_linear_power"] for k, v in
                                                           prev_man["sensing"]["calibration"].items()},
        "segment_reconstruction": ("segment positions from the validated four-attack run; chunk recomputed with "
                                   "run_iss_real_rf_awn.ChannelFrontEnd (memmap read-only); baseline AWN input SHA-256 "
                                   "checked against segment_manifest.csv input_sha256; detection not re-run"),
        "sample_rate_sweep": {"method": "scipy.signal.resample_poly(stream, 1, D) on the concatenated 1.000 MS/s "
                                        "channel stream of chunks t-1, t, t+1; 128-sample window centred on the baseline "
                                        "segment centre", "admission_criteria": {
                                            "passband_droop_limit_db_at_channel_cutoff": PASSBAND_DROOP_LIMIT_DB,
                                            "alias_rejection_limit_db": ALIAS_REJECTION_LIMIT_DB,
                                            "nyquist_must_exceed_channel_cutoff": True},
                              "plan": plan},
        "radioml_reference": {"modulations": classes, "snrs": list(RADIOML_SNRS),
                              "sample_indices": f"{RADIOML_INDICES[0]}..{RADIOML_INDICES[-1]}",
                              "samples_per_class_snr": len(RADIOML_INDICES),
                              "preprocessing": "same apply_awn_preprocess/to_awn_input as real RF; radioml-native is "
                                               "byte-identical to the dataset array (checked)",
                              "sampling_convention_in_repo": ("RML2016.10a: T=128 samples = 16 symbols x 8 samples-per-"
                                                              "symbol (external/adversarial-rf/paper/latex/sections/"
                                                              "system_model.tex:11-12); no absolute sample rate is "
                                                              "recorded in this repo")},
        "preprocessing_policies": {"radioml-native": "production default for this capture (no rescaling)",
                                   "legacy-unit-power": "diagnostic only: per-segment unit average power"},
        "feature_definitions": {
            "autocorr_lagk": "|sum z[n+k] conj z[n]| / sum |z|^2 (no mean removal)",
            "autocorr_lag1_mean_removed": "same, on z - mean(z)",
            "dc_power_fraction": "|mean z|^2 / mean |z|^2",
            "spectral": "128-point FFT, rectangular window, normalized frequency in cycles/sample",
            "occupied_bw_X_norm": "minimum number of FFT bins holding X% of energy / 128",
            "spectral_flatness": "geometric mean / arithmetic mean of the 128-bin power spectrum",
            "phase_diff": "angle(z[n+1] conj z[n])", "entropy": "softmax entropy in nats"},
        "environment": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
                        "torch_threads": torch.get_num_threads(), "platform": platform.platform()},
        "awn": awn_info, "figures": figs, "figure_generation": "plain SVG written from the CSV files in this directory",
        "protected_state_before": {k: v for k, v in prot0.items() if k != "results_tree"},
        "protected_state_after": {k: v for k, v in prot1.items() if k != "results_tree"},
        "results_tree_files_checked": len(prot0["results_tree"]),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "validation_overall": val["overall"],
    }
    man["summary_decision_thresholds"] = SUMMARY_THRESHOLDS
    man["noise_only_control_rule"] = ("every fixed_reference window (previous run) of a drift/burst chunk whose "
                                      "region_count_kept == 0 in chunk_sensing_timeline.csv")
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2, default=str))
    log(f"validation overall={val['overall']} failed={failed}")
    finalize_summary(out_dir)
    val = json.loads((out_dir / "validation.json").read_text())
    log(f"meeting_summary.md written; final overall={val['overall']} failed={val['failed_checks']}")
    _LOG.close()
    return 0 if val["overall"] == "PASS" else 1


# --------------------------------------------------------------------------- meeting summary
SUMMARY_THRESHOLDS = {
    "noise_like_max_abs_diff_frac_AM-DSB": 0.2,
    "substantial_tv_distance": 0.2,
    "collapse_top_class_share": 0.8,
    "min_windows_fully_in_region": 30,
    "all_conditions_AM-DSB_share_for_model_adaptation": 0.9,
}


def _rd(path: Path) -> List[dict]:
    return list(csv.DictReader(open(path)))


def _fl(v):
    return None if v in (None, "", "None") else float(v)


def _p(v, nd=1) -> str:
    return "N/A" if v is None else f"{100 * v:.{nd}f}%"


def _g(v, nd=4) -> str:
    return "N/A" if v is None else f"{v:.{nd}g}"


def _tvc(c1: str, c2: str) -> float:
    a, b = json.loads(c1), json.loads(c2)
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) / na - b.get(k, 0) / nb) for k in set(a) | set(b))


def build_summary(out_dir: Path) -> str:
    man = json.loads((out_dir / "manifest.json").read_text())
    val = json.loads((out_dir / "validation.json").read_text())
    plan = _rd(out_dir / "sample_rate_plan.csv")
    sw = _rd(out_dir / "sample_rate_sweep.csv")
    ps = _rd(out_dir / "preprocessing_sweep.csv")
    fs = {r["group"]: r for r in _rd(out_dir / "feature_summary.csv")}
    fd = _rd(out_dir / "feature_distance_to_radioml.csv")
    pdist = _rd(out_dir / "prediction_distribution.csv")
    T = man["summary_decision_thresholds"]
    rates = [r for r in plan if r["admitted"] == "True"]

    def swr(sset, sc, pol, D):
        for r in sw:
            if r["segment_set"] == sset and r["scenario"] == sc and r["policy"] == pol and r["decimation"] == str(D):
                return r
        return None

    def fm(group, f):
        return _fl(fs[group][f + "_median"]) if group in fs else None

    L: List[str] = []
    a = L.append
    a("# 真實 RF 輸入之 AWN domain-alignment 診斷（2026-11-08 錄波）")
    a("")
    a(f"> 本文件數值由 `{man['script']}` 讀取本目錄之 CSV／JSON 產生，未經人工轉錄。驗證結果為 **{val['overall']}**"
      f"（failed_checks：{val['failed_checks'] or '無'}）。")
    a("> 本輪為 domain-alignment diagnostic：未執行對抗攻擊、Top-K defense、訓練或 fine-tuning，未更動模型與 checkpoint，"
      "未建立任何真實 RF 調變標籤，也不判定 AWN prediction 之對錯。")
    a("")
    a("## 1. 研究問題與資料")
    a("")
    a(f"研究問題：{man['research_question']}")
    a("")
    a(f"- 真實 RF：Drift／Burst candidate 之 eligible segment 共 {val['n_real_rf_eligible_segments']} 個（位置取自已通過驗證之 "
      "`results/iss_real_rf_four_attacks_20261110_104429/segment_manifest.csv`，基準 AWN 輸入之 SHA-256 逐段比對一致）。")
    a(f"- Noise-only control：同兩個候選場景中，前一輪 energy detection 未保留任何 region 之 chunk 的 fixed_reference 視窗，"
      f"共 {val['n_noise_only_control_segments']} 個。")
    a(f"- RadioML 2016.10a 對照：11 種調變 × SNR {{-20, -6, 6, 18}} dB × sample_index 0..49，共 {val['n_radioml_reference']} 個樣本。")
    a("")
    a("## 2. 前置核對")
    a("")
    a("| 項目 | 結果 | 依據 |")
    a("|---|---|---|")
    a("| real-RF AWN preprocessing | radioml-native：不做任何縮放，僅轉為 complex64 再轉成 [1, 2, 128] float32 | "
      "`src/sensing/normalize.py:apply_awn_preprocess`；前一輪 manifest `awn_preprocess` |")
    a("| RadioML-native AWN inference | pickle 之 [2, 128] float32 直接送入 AWN.forward()，無 normalization | "
      "`external/adversarial-rf/data_loader/data_loader.py`（Load_Dataset） |")
    a("| 兩者是否相同 | 數值處理相同（皆無縮放）；本輪亦逐樣本核對 radioml-native 路徑輸出與 RadioML 原始陣列 byte-identical | "
      "本腳本 RadioML 迴圈中之 array_equal 檢查 |")
    a(f"| 1.000 MS/s 下 128-sample 視窗長度 | {_g(float(rates[0]['window_duration_s']) * 1e6)} µs；通道 cutoff "
      f"{_g(float(plan[0]['channel_cutoff_hz']))} Hz | `sample_rate_plan.csv` |")
    a("| RadioML 取樣慣例 | T = 128 samples = 16 symbols × 8 samples-per-symbol；repo 內未記錄絕對取樣率 | "
      "`external/adversarial-rf/paper/latex/sections/system_model.tex:11-12` |")
    a("| 既有可用 resample 程式 | `scipy.signal.resample_poly`（`run_iss_real_rf_awn.py` 已用於 1.024→1.000 MS/s） | 本輪沿用同一函式 |")
    a("")
    a("## 3. Diagnostic A：輸入統計差異")
    a("")
    groups = ["real_rf drift_candidate @1MS/s", "real_rf burst_candidate @1MS/s", "noise_only drift_candidate @1MS/s",
              "noise_only burst_candidate @1MS/s", "RadioML AM-DSB SNR18", "RadioML WBFM SNR18", "RadioML 8PSK SNR18",
              "RadioML all SNR18", "RadioML all SNR-20"]
    feats = [("rms", "RMS"), ("peak_amplitude", "peak"), ("dc_power_fraction", "DC 功率比"),
             ("autocorr_lag1", "lag-1 自相關幅值"), ("autocorr_lag4", "lag-4 自相關幅值"), ("autocorr_lag1_mean_removed", "lag-1 自相關幅值（去均值）"),
             ("occupied_bw_90_norm", "90% 佔用頻寬（/128 bins）"), ("spectral_flatness", "spectral flatness"),
             ("amplitude_cv", "振幅 CV"), ("phase_diff_std", "相位差 std")]
    a("各欄為該群組之中位數（`feature_summary.csv`）。")
    a("")
    a("| 群組 | n | " + " | ".join(n for _, n in feats) + " |")
    a("|---|---" + "|---" * len(feats) + "|")
    for g in groups:
        if g in fs:
            a(f"| {g} | {fs[g]['n']} | " + " | ".join(_g(fm(g, f), 3) for f, _ in feats) + " |")
    a("")
    rr = fm("real_rf drift_candidate @1MS/s", "rms")
    rm = fm("RadioML all SNR18", "rms")
    a(f"Drift candidate 於 1.000 MS/s 之 RMS 中位數為 {_g(rr, 3)}，RadioML SNR 18 dB 全類別為 {_g(rm, 3)}，"
      f"比值為 {_g(rm / rr, 3)} 倍（功率差 {_g(20 * math.log10(rm / rr), 3)} dB）。")
    a("")
    dc_groups = sorted([(g, fm(g, "dc_power_fraction")) for g in fs if g.startswith("RadioML ") and " all " not in g
                        and fm(g, "dc_power_fraction") is not None and fm(g, "dc_power_fraction") >= 0.5], key=lambda kv: kv[0])
    a("RadioML 中 DC 功率比中位數 ≥ 0.5 之 class × SNR 群組，及其 radioml-native 下之 AWN prediction（`prediction_distribution.csv`）：")
    a("")
    a("| RadioML 群組 | DC 功率比中位數 | AWN prediction 分布（≥ 5%） |")
    a("|---|---|---|")
    for g, v in dc_groups:
        mod, snr = g.split(" ")[1], g.split(" ")[2].replace("SNR", "")
        row = next(r for r in pdist if r["domain"] == "radioml" and r["radioml_modulation"] == mod and r["snr_db"] == snr
                   and r["policy"] == "radioml-native")
        top = {k[5:]: float(v2) for k, v2 in row.items() if k.startswith("frac_") and float(v2) >= 0.05}
        a(f"| {g} | {_g(v, 3)} | " + "、".join(f"{k} {_p(v2, 0)}" for k, v2 in sorted(top.items(), key=lambda kv: -kv[1])) + " |")
    a("")
    a("以 scale-invariant 特徵（RadioML pooled p95−p05 標準化）計算之最近 RadioML class × SNR 群組（`feature_distance_to_radioml.csv`，描述性，非標籤）：")
    a("")
    a("| 真實 RF 群組 | 第 1 近 | 第 2 近 | 第 3 近 |")
    a("|---|---|---|---|")
    for g in ["real_rf drift_candidate @1MS/s", "real_rf burst_candidate @1MS/s", "noise_only drift_candidate @1MS/s"]:
        rs = sorted([r for r in fd if r["real_rf_group"] == g], key=lambda r: int(r["rank"]))[:3]
        if rs:
            a(f"| {g} | " + " | ".join(f"{r['radioml_modulation']} SNR{r['snr_db']}（{_g(_fl(r['standardized_distance']), 3)}）" for r in rs) + " |")
    a("")
    a("## 4. Diagnostic B：sample-rate sweep")
    a("")
    a("| 抽取因子 | 取樣率 | 128-sample 長度 | 納入 | 理由 |")
    a("|---|---|---|---|---|")
    for r in plan:
        a(f"| {r['decimation']} | {_g(float(r['sample_rate_hz']) / 1e3, 6)} kS/s | {_g(float(r['window_duration_s']) * 1e3, 4)} ms | "
          f"{r['admitted']} | {r['reason']} |")
    a("")
    a("下表為 radioml-native、全部候選場景合併（eligible 1436 個；noise-only control 另列）：")
    a("")
    a("| 取樣率 | eligible AM-DSB 比例 | eligible prediction 分布 | confidence 中位數 | entropy 中位數（nats） | 與 1 MS/s 相同 prediction 比例 | "
      "視窗位於 region 內比例中位數 | 視窗完全在 region 內之 n／AM-DSB 比例 | 視窗部分在 region 外之 AM-DSB 比例 | noise-only AM-DSB 比例 | "
      "noise-only prediction 分布 | eligible 與 noise-only 分布之 TV distance |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for R in rates:
        e = swr("eligible", "all_candidates", "radioml-native", R["decimation"])
        n = swr("noise_only_control", "all_candidates", "radioml-native", R["decimation"])
        a(f"| {_g(float(R['sample_rate_hz']) / 1e3, 6)} kS/s | {_p(_fl(e['frac_AM-DSB']))} | {e['prediction_counts']} | "
          f"{_g(_fl(e['confidence_median']), 4)} | {_g(_fl(e['entropy_median_nats']), 4)} | {_p(_fl(e['frac_same_pred_as_1MSps']))} | "
          f"{_g(_fl(e['window_in_region_fraction_median']), 3)} | {e['n_window_fully_in_region']}／{_p(_fl(e['frac_AM-DSB_window_fully_in_region']))} | "
          f"{_p(_fl(e['frac_AM-DSB_window_partly_outside_region']))} | {_p(_fl(n['frac_AM-DSB']))} | {n['prediction_counts']} | "
          f"{_g(_tvc(e['prediction_counts'], n['prediction_counts']), 3)} |")
    st_e = next(r for r in sw if r["segment_set"] == "eligible" and r["scenario"] == "all_candidates"
                and r["policy"] == "radioml-native" and r["decimation"] == "all_admitted")
    a("")
    a(f"跨所有納入取樣率，prediction 維持不變之 eligible segment 比例為 {_p(_fl(st_e['frac_segments_stable_across_rates']))}。"
      "Drift 與 Burst 分場景之數值見 `sample_rate_sweep.csv`。")
    a("")
    a("## 5. Diagnostic C：preprocessing comparison")
    a("")
    a("repo 內 `src/sensing/normalize.py` 僅有兩種 policy：radioml-native（本錄波之 production 設定）與 legacy-unit-power"
      "（每段單位平均功率；本輪僅作 diagnostic，不更動 production default）。")
    a("")
    a("| 資料 | 取樣率 | policy | n | AM-DSB 比例 | prediction 分布 | confidence 中位數 | entropy 中位數 | AWN 輸入功率中位數 | 兩 policy 間 TV distance |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for r in ps:
        if r["domain"] == "real_rf" and r["scenario"] == "all_candidates" and r["decimation"] == "1":
            a(f"| {r['segment_set']} | 1 MS/s | {r['policy']} | {r['n']} | {_p(_fl(r['frac_AM-DSB']))} | {r['prediction_counts']} | "
              f"{_g(_fl(r['confidence_median']), 4)} | {_g(_fl(r['entropy_median_nats']), 3)} | {_g(_fl(r['awn_input_power_median']), 3)} | "
              f"{_g(_fl(r['tv_distance_vs_other_policy']), 3)} |")
    for r in ps:
        if r["domain"] == "radioml" and r["radioml_snr_db"] in ("all", "18", "-20"):
            a(f"| RadioML SNR {r['radioml_snr_db']} | N/A | {r['policy']} | {r['n']} | {_p(_fl(r['frac_AM-DSB']))} | {r['prediction_counts']} | "
              f"{_g(_fl(r['confidence_median']), 4)} | {_g(_fl(r['entropy_median_nats']), 3)} | {_g(_fl(r['awn_input_power_median']), 3)} | "
              f"{_g(_fl(r['tv_distance_vs_other_policy']), 3)} |")
    a("")
    a("## 6. Diagnostic D：representation comparison")
    a("")
    a("圖檔均由本目錄 CSV 產生（SVG）：")
    a("")
    for f in man["figures"]:
        a(f"- `figures/{f}`")
    a("")
    a("對應資料：`amplitude_histogram.csv`、`power_histogram.csv`、`psd_summary.csv`、`autocorr_summary.csv`、`feature_summary.csv`、"
      "`prediction_distribution.csv`。")
    a("")

    # ------------------------------------------------ answers (data-driven)
    e1 = swr("eligible", "all_candidates", "radioml-native", 1)
    n1 = swr("noise_only_control", "all_candidates", "radioml-native", 1)
    fe1, fn1 = _fl(e1["frac_AM-DSB"]), _fl(n1["frac_AM-DSB"])
    noise_like = abs(fe1 - fn1) <= T["noise_like_max_abs_diff_frac_AM-DSB"]
    rate_rows = [swr("eligible", "all_candidates", "radioml-native", R["decimation"]) for R in rates if R["decimation"] != "1"]
    rate_tv = max(_fl(r["tv_distance_vs_1MSps"]) for r in rate_rows)
    rate_tv_D = max(rate_rows, key=lambda r: _fl(r["tv_distance_vs_1MSps"]))
    full_eff = [(r, abs(_fl(r["frac_AM-DSB_window_fully_in_region"]) - fe1)) for r in rate_rows
                if r["n_window_fully_in_region"] not in (None, "", "None") and int(r["n_window_fully_in_region"]) >= T["min_windows_fully_in_region"]]
    full_max = max(full_eff, key=lambda kv: kv[1]) if full_eff else None
    noise_rate = [swr("noise_only_control", "all_candidates", "radioml-native", R["decimation"]) for R in rates if R["decimation"] != "1"]
    noise_tv = max(_fl(r["tv_distance_vs_1MSps"]) for r in noise_rate)
    sep = [(R["sample_rate_hz"], _tvc(swr("eligible", "all_candidates", "radioml-native", R["decimation"])["prediction_counts"],
                                      swr("noise_only_control", "all_candidates", "radioml-native", R["decimation"])["prediction_counts"]))
           for R in rates]
    sep_max = max(v for _, v in sep)
    sep_any = sep_max >= T["substantial_tv_distance"]
    pre_tv = _fl(next(r for r in ps if r["domain"] == "real_rf" and r["segment_set"] == "eligible" and r["scenario"] == "all_candidates"
                      and r["decimation"] == "1" and r["policy"] == "radioml-native")["tv_distance_vs_other_policy"])
    rml_leg = next(r for r in ps if r["domain"] == "radioml" and r["radioml_snr_db"] == "all" and r["policy"] == "legacy-unit-power")
    rml_leg_counts = json.loads(rml_leg["prediction_counts"])
    rml_leg_top = max(rml_leg_counts.values()) / int(rml_leg["n"])
    legacy_collapse = rml_leg_top >= T["collapse_top_class_share"]
    all_amdsb = all(_fl(r["frac_AM-DSB"]) is not None and _fl(r["frac_AM-DSB"]) >= T["all_conditions_AM-DSB_share_for_model_adaptation"]
                    for r in sw if r["segment_set"] == "eligible" and r["scenario"] == "all_candidates" and r["decimation"] != "all_admitted")

    a("## 7. 問題一：為什麼目前 real-RF inputs 全部落到 AM-DSB？")
    a("")
    a(f"1. 於 1.000 MS/s，128-sample 視窗長度為 {_g(float(rates[0]['window_duration_s']) * 1e6)} µs，而通道 cutoff 為 "
      f"{_g(float(plan[0]['channel_cutoff_hz']))} Hz。Drift candidate 視窗之 lag-1 自相關幅值中位數為 "
      f"{_g(fm('real_rf drift_candidate @1MS/s', 'autocorr_lag1'), 4)}、DC 功率比中位數為 {_g(fm('real_rf drift_candidate @1MS/s', 'dc_power_fraction'), 3)}、"
      f"90% 佔用頻寬中位數為 {_g(fm('real_rf drift_candidate @1MS/s', 'occupied_bw_90_norm') * 128, 3)} 個 bin（共 128）。"
      "由數據可知，在此取樣尺度下 AWN 所見之 128-sample 視窗近似緩變之單一相量，視窗內幾乎沒有符號層級之變化。")
    dc_top = {}
    for g, _v in dc_groups:
        mod, snr = g.split(" ")[1], g.split(" ")[2].replace("SNR", "")
        row = next(r for r in pdist if r["domain"] == "radioml" and r["radioml_modulation"] == mod and r["snr_db"] == snr
                   and r["policy"] == "radioml-native")
        top = max(((k[5:], float(v2)) for k, v2 in row.items() if k.startswith("frac_")), key=lambda kv: kv[1])
        dc_top[g] = top
    real_dc = fm("real_rf drift_candidate @1MS/s", "dc_power_fraction")
    dc_amdsb = [g for g, (c, _f) in dc_top.items() if c == "AM-DSB"]
    if dc_groups:
        a(f"2. RadioML 中 DC 功率比中位數 ≥ 0.5 之群組為 {'、'.join(g for g, _ in dc_groups)}；其 AWN 最多數 prediction 分別為 "
          + "、".join(f"{g}：{c} {_p(f_, 0)}" for g, (c, f_) in dc_top.items()) + "。"
          + (f"真實 RF（Drift）之 DC 功率比中位數 {_g(real_dc, 3)} 亦 ≥ 0.5，屬於同一表徵區間。" if real_dc is not None and real_dc >= 0.5
             else f"真實 RF（Drift）之 DC 功率比中位數為 {_g(real_dc, 3)}，未落在此區間。"))
    else:
        a("2. RadioML 參考樣本中無 DC 功率比中位數 ≥ 0.5 之群組。")
    a(f"3. Noise-only control（前一輪未偵測到 region 之 chunk）於 1.000 MS/s、radioml-native 下之 AM-DSB 比例為 {_p(fn1)}，"
      f"eligible segment 為 {_p(fe1)}。" + (
          "兩者差距在門檻內，由結果可知 AM-DSB 輸出並不依賴 energy detection 所偵測到之候選訊號內容；"
          "未偵測到 region 之 chunk 中、經 12.5 kHz 通道濾波並以 1 MS/s 取樣之視窗，亦得到以 AM-DSB 為主之輸出。" if noise_like else
          "兩者差距超過門檻，AM-DSB 輸出與是否含偵測訊號有關。"))
    a(f"4. 振幅尺度方面，真實 RF 視窗之 RMS 約為 RadioML SNR 18 dB 之 1/{_g(rm / rr, 3)}。此差異在 radioml-native 下保留，"
      "其個別影響未在本輪單獨分離（repo 內無對應之既有 preprocessing 可做此比較）。")
    a("")
    scale_driven = (noise_like and real_dc is not None and real_dc >= 0.5 and bool(dc_amdsb)
                    and rate_tv >= T["substantial_tv_distance"])
    if scale_driven:
        a("由上述各項數據可知：AM-DSB 輸出主要對應 1.000 MS/s 取樣下 128-sample 視窗之時間尺度表徵（DC 主導、近乎無變化之相量；"
          "RadioML 中具相同表徵之群組亦被預測為 AM-DSB；無偵測訊號之視窗亦得到 AM-DSB；改變取樣率即改變輸出），"
          "而非由候選訊號之調變內容所決定。本輪不判定真實訊號之調變類型。")
    else:
        a("上述各項條件未全部成立（判定條件：noise-only 與 eligible 輸出相近、真實 RF DC 功率比 ≥ 0.5、RadioML 同表徵群組被預測為 AM-DSB、"
          "取樣率改變造成實質分布變化），本輪數據不足以將 AM-DSB 輸出歸因於單一因素。本輪不判定真實訊號之調變類型。")
    a("")
    a("## 8. 問題二：sample-rate 與 preprocessing 何者對 prediction distribution 影響最大？")
    a("")
    a(f"- Sample rate（radioml-native、eligible）：相對 1 MS/s 之 TV distance 最大值為 {_g(rate_tv, 3)}，出現於 "
      f"{_g(_fl(rate_tv_D['sample_rate_hz']) / 1e3, 6)} kS/s（prediction 分布 {rate_tv_D['prediction_counts']}）。")
    a(f"- Preprocessing（1 MS/s、eligible）：radioml-native 與 legacy-unit-power 間之 TV distance 為 {_g(pre_tv, 3)}。")
    a(f"- 但 legacy-unit-power 作用於 RadioML 參考樣本時，單一類別占比為 {_p(rml_leg_top)}（{rml_leg['prediction_counts']}），"
      + ("由結果可知此 policy 本身使 AWN 輸出集中於少數類別，其造成之分布改變不能解讀為 domain alignment。" if legacy_collapse else
         "此 policy 於 RadioML 上未出現單一類別集中。"))
    if full_max is not None:
        r_, d_ = full_max
        a(f"- Sample-rate 效應與視窗涵蓋範圍有交互作用：取樣率降低時視窗延伸超出偵測 region。於視窗完全位於 region 內、且 n ≥ "
          f"{T['min_windows_fully_in_region']} 之條件下，AM-DSB 比例相對 1 MS/s 之最大變化為 {_g(d_, 3)}（{_g(_fl(r_['sample_rate_hz']) / 1e3, 6)} kS/s，"
          f"n = {r_['n_window_fully_in_region']}，分布 {r_['prediction_counts_window_fully_in_region']}）。")
    else:
        a("- 降低取樣率後，視窗完全位於 region 內之樣本數不足門檻，無法分離 sample-rate 與視窗涵蓋範圍之效應。")
    a(f"- Noise-only control 於降低取樣率時之 TV distance 最大值為 {_g(noise_tv, 3)}。")
    a("")
    a(f"- 各納入取樣率下，eligible 與 noise-only control 之 prediction 分布 TV distance 範圍為 {_g(min(v for _, v in sep), 3)}–{_g(sep_max, 3)}"
      f"（門檻 {T['substantial_tv_distance']}）。")
    a("")
    bigger = "sample rate" if rate_tv > pre_tv else ("preprocessing" if pre_tv > rate_tv else "兩者相同")
    a(f"由比較結果可知：以 TV distance 衡量，sample rate 為 {_g(rate_tv, 3)}、preprocessing 為 {_g(pre_tv, 3)}，數值上較大者為 {bigger}。"
      + (" 然而 legacy-unit-power 於 RadioML 參考樣本上亦造成同類之輸出集中，屬於 policy 本身之效應；扣除此效應後，"
         "對 real-RF prediction distribution 影響最大之可解讀因素為 sample rate。" if legacy_collapse else "")
      + (" 另外，sample rate 改變時 noise-only control 隨之同向移動，各取樣率下 eligible 與 noise-only 之分布差異均低於門檻，"
         "因此 sample-rate 效應反映的是 AWN 對整體輸入時間尺度之反應，而非對候選事件之區分。" if not sep_any else
         " 部分取樣率下 eligible 與 noise-only 之分布差異達門檻，詳見第 4 節表格。"))
    a("")
    a("## 9. 問題三：下一步優先順序（依本輪數據）")
    a("")
    a(f"判定規則與門檻記錄於 `manifest.json` 之 `summary_decision_thresholds`：{json.dumps(T, ensure_ascii=False)}。")
    a("")
    rec = []
    if noise_like:
        rec.append("input alignment：1 MS/s 之 128-sample 表徵下，eligible 與 noise-only 之 AWN 輸出無法區分，"
                   "在處理輸入表徵之前，模型輸出無法反映候選訊號內容。")
    if rate_tv >= T["substantial_tv_distance"]:
        rec.append("symbol-rate estimation：prediction distribution 隨取樣率改變（TV distance "
                   f"{_g(rate_tv, 3)}），而 RadioML 之慣例為每 128 samples 含 16 symbols（8 samples-per-symbol）；"
                   "選擇與 AWN 訓練慣例一致之取樣率需先估計真實訊號之 symbol rate，並同時控制視窗不超出事件範圍。"
                   + (f"本輪掃描之各取樣率下，eligible 與 noise-only 之分布差異最大僅 {_g(sep_max, 3)}，"
                      "單純掃描取樣率未使輸出區分候選事件與雜訊，取樣率宜依估計之 symbol rate 決定，而非依掃描結果挑選。" if not sep_any else ""))
    if legacy_collapse:
        rec.append("振幅處理維持 radioml-native：legacy-unit-power 於 RadioML 參考樣本上亦使輸出集中於單一類別，不宜作為 alignment 手段。")
    if all_amdsb:
        rec.append("model adaptation：所有取樣率與 preprocessing 條件下 AM-DSB 比例皆高於門檻，輸入端調整未改變輸出。")
    else:
        rec.append("model adaptation 暫不列為優先：本輪輸入端條件（取樣率）即可改變 prediction distribution，"
                   "在輸入表徵尚未與 AWN 訓練慣例對齊之前，本輪數據不足以支持直接進行 model adaptation；"
                   "且真實錄波無調變標註，model adaptation 所需之標註資料目前不存在。")
    for i, t in enumerate(rec, 1):
        a(f"{i}. {t}")
    a("")
    a("## 10. 限制")
    a("")
    a("1. 真實錄波無調變 ground truth；本輪僅描述 prediction distribution，不判定對錯。")
    a("2. 降低取樣率時 128-sample 視窗延伸至偵測 region 之外，sample-rate 效應與視窗涵蓋範圍部分混合；已以 region 內外分組與 noise-only control 協助解讀。")
    a("3. RadioML 之絕對取樣率未記錄於 repo，僅有 8 samples-per-symbol 之慣例；本輪之取樣率掃描不代表與 RadioML 對齊之取樣率。")
    a("4. 振幅尺度之個別影響未在本輪分離，因 repo 內無對應之既有 preprocessing；本輪未自行建立新的 normalization。")
    a("5. 單一錄波、兩個候選時間窗；437.805125 MHz 與 437.821250 MHz 僅為 candidate centre frequency。")
    a("")
    return "\n".join(L)


def finalize_summary(out_dir: Path) -> None:
    text = build_summary(out_dir)
    hits = [t for t in BANNED_TERMS if t in text]
    val = json.loads((out_dir / "validation.json").read_text())
    val["meeting_summary_wording_check"] = not hits
    val["meeting_summary_banned_terms_found"] = hits
    failed = [k for k in val["failed_checks"] if k != "meeting_summary_wording_check"]
    if hits:
        failed.append("meeting_summary_wording_check")
    val["failed_checks"] = failed
    val["overall"] = "PASS" if not failed else "FAIL"
    hist = val.setdefault("meeting_summary_generation_history", [])
    hist.append({"at": _dt.datetime.now().isoformat(), "script_sha256": sha256_file(Path(__file__)),
                 "banned_terms_found": hits, "overall_after": val["overall"]})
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
