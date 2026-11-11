#!/usr/bin/env python3
"""Report builder for docs/research/REAL_RF_PROGRESS_20261111.md.

Read-only with respect to all experiment outputs: this script only READS the
formal result directories listed in SOURCES, and WRITES only to
  docs/research/real_rf_20261111_review/            (data/, SOURCE_MANIFEST.csv)
  docs/research/figures/real_rf_20261111/           (report figures)
  docs/research/REAL_RF_PROGRESS_20261111.md        (rendered from report_template.md)

No experiment is re-run. Standard library only (csv, json, hashlib, base64).
Every table and every prose number in the report is filled from the values
computed here ({{TABLE:name}} and {{V:key}} placeholders in report_template.md).

Usage (from the repository root):
    python3 docs/research/real_rf_20261111_review/build_real_rf_progress_report.py
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = ROOT / "results"
DATA_OUT = HERE / "data"
FIG_OUT = ROOT / "docs/research/figures/real_rf_20261111"
TEMPLATE = HERE / "report_template.md"
REPORT = ROOT / "docs/research/REAL_RF_PROGRESS_20261111.md"

P1 = RES / "meeting_20261110/iss_awn"
P1R = RES / "meeting_20261110"
P0 = RES / "iss_20261108_initial"
P2 = RES / "iss_real_rf_four_attacks_20261110_104429"
P3 = RES / "iss_real_rf_domain_alignment_20261110_112958"
P4 = RES / "iss_symbol_rate_sps_alignment_20261110_122436"
P5 = RES / "iss_awn_internal_representation_20261110_140256"

CLASSES = ["QAM16", "QAM64", "8PSK", "WBFM", "BPSK", "CPFSK", "AM-DSB", "GFSK",
           "PAM4", "QPSK", "AM-SSB"]

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def rcsv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def rjson(path: Path):
    with open(path) as fh:
        return json.load(fh)


def pct(values, q):
    """numpy.percentile default (linear interpolation)."""
    v = sorted(values)
    n = len(v)
    h = (n - 1) * q
    lo, hi = math.floor(h), math.ceil(h)
    return v[lo] + (v[hi] - v[lo]) * (h - lo)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def f(x, nd=3):
    return f"{x:.{nd}f}"


def sci(x, nd=3):
    return f"{x:.{nd}e}"


def pc(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def g4(x):
    """4 significant digits, plain notation where reasonable."""
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        return f"{x:.3e}"
    return f"{x:.4g}"


def dist_str(counts: dict) -> str:
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return "、".join(f"{k} {v}" for k, v in items)


def tv(c1: dict, c2: dict) -> float:
    n1, n2 = sum(c1.values()), sum(c2.values())
    keys = set(c1) | set(c2)
    return 0.5 * sum(abs(c1.get(k, 0) / n1 - c2.get(k, 0) / n2) for k in keys)


def md_table(header, rows, align=None):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


TABLES: "OrderedDict[str, str]" = OrderedDict()
V: "OrderedDict[str, str]" = OrderedDict()
FIG_SOURCES: list[tuple[str, str, str]] = []  # figure, source files, note
USED_SOURCES: "OrderedDict[str, str]" = OrderedDict()  # path -> purpose


def use(path: Path, purpose: str) -> Path:
    rel = str(path.relative_to(ROOT))
    if rel not in USED_SOURCES:
        USED_SOURCES[rel] = purpose
    return path


SC_LABEL = {"drift_candidate": "Drift candidate", "burst_candidate": "Burst candidate",
            "background_drift_candidate": "Background（Drift 通道）",
            "background_burst_candidate": "Background（Burst 通道）"}
ATT_LABEL = {"fgsm": "FGSM", "pgd": "PGD", "cw": "CW", "ead": "EAD（EADL1）"}

# ----------------------------------------------------------------------------
# Phase 1: capture, sensing, clean AWN
# ----------------------------------------------------------------------------

def phase1():
    man = rjson(use(P1 / "manifest.json", "Phase 1 capture metadata, signal chain, counts, environment"))
    cap, sig, cli = man["capture"], man["signal_chain"], man["cli_args"]
    V["cap_path"] = cap["path"]
    V["cap_center_mhz"] = f"{cap['center_frequency_hz'] / 1e6:.6f}"
    V["cap_fs_msps"] = f"{cap['sample_rate_hz'] / 1e6:.3f}"
    V["cap_gain"] = f"{cap['gain_db']:.0f}"
    V["cap_bytes"] = f"{cap['actual_file_bytes']:,}"
    V["cap_samples"] = f"{cap['actual_complex_samples']:,}"
    V["cap_dur"] = f"{cap['duration_sec_from_file']:.3f}"
    V["cap_sha"] = cap["file_sha256_streamed"]
    V["drift_mhz"] = f"{man['candidate_frequencies']['drift_candidate_hz'] / 1e6:.6f}"
    V["burst_mhz"] = f"{man['candidate_frequencies']['burst_candidate_hz'] / 1e6:.6f}"
    V["passband_khz"] = f"{cli['passband_hz'] / 1e3:.1f}"
    V["cutoff_hz"] = f"{sig['fir_cutoff_hz']:.0f}"
    V["fir_taps"] = str(cli["fir_numtaps"])
    V["fir_tw"] = f"{sig['fir_transition_width_hz_approx']:.0f}"
    V["rs_up"] = str(sig["resample_up"])
    V["rs_down"] = str(sig["resample_down"])
    V["fs_out"] = f"{sig['sample_rate_out_hz'] / 1e6:.3f}"
    V["sensing_window"] = str(cli["sensing_window"])
    V["threshold_factor"] = str(cli["threshold_factor"])
    V["min_region_len"] = str(cli["min_region_len"])
    V["guard_in"] = str(sig["guard_samples_in"])
    V["guard_out"] = str(sig["guard_samples_out"])
    V["p1_commit"] = man["git"]["git_commit"][:7]
    V["p1_wall"] = f"{man['wall_clock_sec']:.1f}"
    V["p1_rss"] = f"{man['peak_rss_mb']:.1f}"
    V["ckpt_sha"] = man["env"]["checkpoint_sha256"]
    V["ckpt_sha_short"] = man["env"]["checkpoint_sha256"][:12]
    cnt = man["counts"]
    V["p1_records"] = str(cnt["awn_inference_records"])
    V["p1_forward"] = str(cnt["awn_forward_calls"])
    V["p1_energy"] = str(cnt["energy_detected_records"])
    V["p1_fixed"] = str(cnt["fixed_reference_records"])
    V["p1_chunks"] = str(cnt["chunks_processed"])
    V["p1_chunks_det"] = str(cnt["chunks_with_detection"])
    V["p1_chunks_nodet"] = str(cnt["chunks_without_detection"])
    V["p1_fail"] = str(cnt["failures"])
    V["p1_fallback"] = str(cnt["fallback_records"])

    TABLES["capture"] = md_table(["項目", "值"], [
        ["原始檔案", f"`{cap['path']}`"],
        ["接收機", cap["receiver"]],
        ["中心頻率", f"{V['cap_center_mhz']} MHz"],
        ["取樣率", f"{V['cap_fs_msps']} MS/s"],
        ["Gain", f"{V['cap_gain']} dB"],
        ["格式", cap["format"]],
        ["檔案大小", f"{V['cap_bytes']} bytes（與錄波紀錄一致：{str(cap['file_bytes_match']).lower()}）"],
        ["Complex samples", f"{V['cap_samples']}（與錄波紀錄一致：{str(cap['complex_samples_match']).lower()}）"],
        ["由檔案推得時長", f"{V['cap_dur']} s"],
        ["SHA-256（串流計算）", f"`{cap['file_sha256_streamed']}`"],
        ["存取方式", "`np.memmap(mode=\"r\")` 與逐 chunk byte-range slice，未整檔載入"],
    ])

    TABLES["signal_chain"] = md_table(["階段", "實作", "參數（取自 Phase 1 manifest）"], [
        ["uint8 → complex64", "`src/io/iq_file_source.py:DEFAULT_UINT8_SCALE`（import）",
         f"center {sig['uint8_center']}、scale {sig['uint8_scale']:.10f}"],
        ["DDC", "`exp(−j·2π·Δf·n/fs_in)`，n 為絕對取樣索引",
         f"Drift Δf {(man['candidate_frequencies']['drift_candidate_hz'] - cap['center_frequency_hz']):.0f} Hz；"
         f"Burst Δf {(man['candidate_frequencies']['burst_candidate_hz'] - cap['center_frequency_hz']):.0f} Hz"],
        ["通道選擇", "`scipy.signal.firwin`，Hamming，linear phase",
         f"{V['fir_taps']} taps、通帶 {cli['passband_hz']:.0f} Hz、截止 {V['cutoff_hz']} Hz、過渡帶約 {V['fir_tw']} Hz"],
        ["重取樣", "`scipy.signal.resample_poly`",
         f"up {V['rs_up']}／down {V['rs_down']}，{V['cap_fs_msps']} → {V['fs_out']} MS/s"],
        ["邊界處理", "逐 chunk 兩側 guard band，`mode='valid'`",
         f"guard_in {V['guard_in']}、guard_out {V['guard_out']}"],
        ["Energy sensing", "`src/sensing/energy_detection.py:energy_detect`，external noise floor",
         f"sensing window {V['sensing_window']}、threshold factor {V['threshold_factor']}、min region {V['min_region_len']}、merge gap {cli['merge_gap']}"],
        ["Segmentation", "`src/sensing/segmentation.py:select_aligned_segments`",
         f"policy `{cli['alignment_policy']}`、hop {cli['segment_hop']}、128 samples"],
        ["AWN 前處理", "`src/sensing/normalize.py:apply_awn_preprocess` → `to_awn_input`",
         f"primary `{cli['awn_preprocess']}`（不縮放）；secondary `legacy-unit-power` 僅作對照"],
        ["AWN 推論", "`src/adapters/awn_adapter.py:AWNModelAdapter`",
         f"`external/adversarial-rf/models/model.py:AWN`，checkpoint `2016.10a_AWN.pkl`（SHA-256 `{V['ckpt_sha_short']}…`），fallback 不允許"],
    ])

    # scenario detection table from chunk timeline + manifest scenarios
    tl = rcsv(use(P1 / "chunk_sensing_timeline.csv", "Phase 1 per-second sensing timeline (detected / not detected chunks)"))
    agg = defaultdict(lambda: {"n": 0, "det": 0, "reg": 0})
    for r in tl:
        a = agg[r["scenario"]]
        a["n"] += 1
        a["det"] += r["detection_status"] != "no_occupied_region"
        a["reg"] += int(r["region_count_kept"])
    scen = {s["scenario"] if "scenario" in s else s["name"]: s for s in man["scenarios"]}
    rows = []
    for name in ["background_drift_candidate", "background_burst_candidate", "drift_candidate", "burst_candidate"]:
        s = scen[name]
        a = agg[name]
        t0, t1 = s.get("t_start_sec"), s.get("t_end_sec")
        rows.append([f"`{name}`", s.get("role", ""), f"{t0:.0f}–{t1:.0f}",
                     f"{s['candidate_center_frequency_hz'] / 1e6:.6f}", a["n"], a["det"], a["n"] - a["det"], a["reg"],
                     f"{s['noise_floor_linear_power']:.6e}（{s['noise_floor_from']}）"])
        V[f"det_{name}"] = str(a["det"])
        V[f"nchunk_{name}"] = str(a["n"])
        V[f"reg_{name}"] = str(a["reg"])
    TABLES["detection"] = md_table(
        ["場景", "角色", "時間窗（s）", "candidate centre frequency（MHz）", "處理 chunk", "有偵測 chunk", "無偵測 chunk",
         "保留 region", "external noise floor（linear power）"], rows)

    preds = rcsv(use(P1 / "awn_predictions.csv", "Phase 1 per-segment clean AWN predictions (1965 records)"))
    V["p1_records_csv"] = str(len(preds))
    g = defaultdict(list)
    for r in preds:
        g[(r["scenario"], r["selection_mode"])].append(r)
    rows, drows = [], []
    for name in ["background_drift_candidate", "background_burst_candidate", "drift_candidate", "burst_candidate"]:
        for mode in ["energy_detected", "fixed_reference"]:
            v = g[(name, mode)]
            c = [float(r["confidence"]) for r in v]
            m = [float(r["confidence_margin"]) for r in v]
            cnt_ = Counter(r["predicted_modulation"] for r in v)
            rows.append([f"`{name}`", mode, len(v), dist_str(cnt_), f(pct(c, .5), 4),
                         f"{f(pct(c, .25), 4)}–{f(pct(c, .75), 4)}", f(pct(m, .5), 4)])
            mp = {k: sum(float(r[f"prob_{k}"]) for r in v) / len(v) for k in CLASSES}
            drows.append([f"`{name}`", mode, len(v)] + [f(mp[k], 3) for k in ["AM-DSB", "8PSK", "QPSK", "BPSK"]]
                         + [f(sum(mp[k] for k in CLASSES if k not in ("AM-DSB", "8PSK", "QPSK", "BPSK")), 3)])
            V[f"p1_n_{name}_{mode}"] = str(len(v))
            V[f"p1_dist_{name}_{mode}"] = dist_str(cnt_)
            if mode == "energy_detected" and name in ("drift_candidate", "burst_candidate"):
                V[f"mp_amdsb_{name.split('_')[0]}"] = f(mp["AM-DSB"], 3)
            V[f"p1_confmed_{name}_{mode}"] = f(pct(c, .5), 4)
    TABLES["clean_pred"] = md_table(
        ["場景", "selection mode", "n", "clean prediction 分布（radioml-native）", "confidence 中位數",
         "confidence IQR", "top-1 與 top-2 差距中位數"], rows)
    TABLES["clean_softmax"] = md_table(
        ["場景", "selection mode", "n", "平均 P(AM-DSB)", "平均 P(8PSK)", "平均 P(QPSK)", "平均 P(BPSK)", "其餘 7 類合計"], drows)
    write_csv(DATA_OUT / "t_phase1_clean_prediction.csv",
              ["scenario", "selection_mode", "n", "distribution", "confidence_median", "confidence_iqr", "margin_median"], rows)

    tot = Counter(r["predicted_modulation"] for r in preds)
    sec = Counter(r["predicted_modulation_secondary"] for r in preds)
    agree = sum(r["predicted_modulation"] == r["predicted_modulation_secondary"] for r in preds)
    sat = sum(float(r["confidence_secondary"]) >= 0.999999 for r in preds)
    V["p1_dist_primary"] = dist_str(tot)
    V["p1_dist_secondary"] = dist_str(sec)
    V["p1_agree"] = str(agree)
    V["p1_sec_sat"] = str(sat)
    ed = [r for r in preds if r["selection_mode"] == "energy_detected" and r["scenario"] in ("drift_candidate", "burst_candidate")]
    V["p1_eligible"] = str(len(ed))
    V["p1_eligible_amdsb"] = str(sum(r["predicted_modulation"] == "AM-DSB" for r in ed))
    fr = [r for r in preds if r["selection_mode"] == "fixed_reference"]
    V["p1_fixed_amdsb_share"] = pc(sum(r["predicted_modulation"] == "AM-DSB" for r in fr) / len(fr))
    bg = [r for r in preds if r["scenario"].startswith("background") and r["selection_mode"] == "energy_detected"]
    V["p1_bg_ed_n"] = str(len(bg))
    V["p1_bg_ed_amdsb"] = str(sum(r["predicted_modulation"] == "AM-DSB" for r in bg))
    lat = [float(r["inference_latency_ms"]) for r in preds]
    V["p1_lat_med"] = f(pct(lat, .5), 2)

    # initial spectrum analysis files (for waterfall provenance)
    use(P0 / "iss_spectrum_timeline.csv", "2026-11-08 initial per-second spectrum timeline (context only, not recomputed)")
    use(P0 / "iss_high_resolution_events.csv", "2026-11-08 initial 0.25 s event windows (context only, not recomputed)")
    use(P1R / "meeting_progress.md", "Phase 1 meeting report (style and context reference)")


# ----------------------------------------------------------------------------
# Phase 2: four attacks
# ----------------------------------------------------------------------------

def phase2():
    man = rjson(use(P2 / "manifest.json", "Phase 2 attack profiles, seeds, latency protocol, environment, protected state"))
    val = rjson(use(P2 / "validation.json", "Phase 2 validation checks and clean parity"))
    summ = rcsv(use(P2 / "attack_summary.csv", "Phase 2 per scenario x attack summary (cross-checked against attack_results.csv)"))
    rows_raw = rcsv(use(P2 / "attack_results.csv", "Phase 2 per-call attack results (5744 rows), recomputation source"))
    use(P2 / "segment_manifest.csv", "Phase 2 1436 reconstructed segments with SHA-256 parity")
    use(P2 / "clean_control_summary.csv", "Phase 2 clean control summary (background not attacked)")
    use(P2 / "meeting_summary.md", "Phase 2 meeting summary")
    use(P2 / "run.log", "Phase 2 run log (provenance)")

    g = defaultdict(list)
    for r in rows_raw:
        g[(r["scenario"], r["attack"])].append(r)
    sm = {(r["scenario"], r["attack"]): r for r in summ}
    out, csv_rows = [], []
    mism = []
    for scn in ["drift_candidate", "burst_candidate"]:
        for att in ["fgsm", "pgd", "cw", "ead"]:
            v = g[(scn, att)]
            col = lambda c: [float(r[c]) for r in v]
            n = len(v)
            nch = sum(r["pred_changed"] == "True" for r in v)
            fb = sum(r["fallback_used"] == "True" for r in v)
            bad = sum(r["finite"] != "True" or r["status"] != "ok" for r in v)
            vals = dict(linf_median=pct(col("linf"), .5), linf_p95=pct(col("linf"), .95),
                        l2_median=pct(col("l2"), .5), l2_p95=pct(col("l2"), .95),
                        latency_median_ms=pct(col("attack_latency_ms"), .5),
                        latency_p95_ms=pct(col("attack_latency_ms"), .95),
                        confidence_delta_median=pct(col("confidence_delta"), .5),
                        n_pred_changed=nch, fallback_count=fb, invalid_or_nonfinite_count=bad, n_ok=n)
            s = sm[(scn, att)]
            for k, x in vals.items():
                if abs(float(s[k]) - x) > 1e-9 * max(1.0, abs(x)):
                    mism.append((scn, att, k, s[k], x))
            ln = col("attack_iq_linf_normalized")
            dc = col("confidence_delta")
            row = [SC_LABEL[scn], ATT_LABEL[att], n, f"{nch}（{pc(nch / n, 2)}）",
                   sci(vals["linf_median"]), sci(vals["linf_p95"]), sci(vals["l2_median"]), sci(vals["l2_p95"]),
                   f(pct(ln, .5), 4), sci(vals["confidence_delta_median"]), f"{sci(min(dc))}／{sci(max(dc))}",
                   f(vals["latency_median_ms"], 2), f(vals["latency_p95_ms"], 2), fb, bad]
            out.append(row)
            csv_rows.append([scn, att, n, nch, vals["linf_median"], vals["linf_p95"], vals["l2_median"], vals["l2_p95"],
                             pct(ln, .5), vals["confidence_delta_median"], min(dc), max(dc),
                             vals["latency_median_ms"], vals["latency_p95_ms"], fb, bad])
            key = f"{scn.split('_')[0]}_{att}"
            V[f"lat_med_{key}"] = f(vals["latency_median_ms"], 2)
            V[f"lat_p95_{key}"] = f(vals["latency_p95_ms"], 2)
            V[f"linf_med_{key}"] = sci(vals["linf_median"])
            V[f"dconf_min_{key}"] = sci(min(dc))
            V[f"dconf_med_{key}"] = sci(vals["confidence_delta_median"])
            V[f"pclean_min_{key}"] = f(min(col("attacked_prob_of_clean_pred")), 4)
            V[f"linf_max_{key}"] = sci(max(col("linf")))
    TABLES["attack"] = md_table(
        ["場景", "攻擊", "n", "prediction change n（rate）", "L∞ 中位數", "L∞ p95", "L2 中位數", "L2 p95",
         "min-max 空間 L∞ 中位數", "Δconfidence 中位數", "Δconfidence 最小／最大", "latency 中位數（ms）",
         "latency p95（ms）", "fallback", "invalid／non-finite"], out)
    write_csv(DATA_OUT / "t_phase2_attack_recomputed.csv",
              ["scenario", "attack", "n", "n_pred_changed", "linf_median", "linf_p95", "l2_median", "l2_p95",
               "linf_minmax_space_median", "confidence_delta_median", "confidence_delta_min", "confidence_delta_max",
               "latency_median_ms", "latency_p95_ms", "fallback", "invalid_or_nonfinite"], csv_rows)
    V["p2_summary_vs_raw_mismatch"] = str(len(mism))
    V["dconf_absmax_cwead"] = sci(max(abs(float(r["confidence_delta"])) for r in rows_raw if r["attack"] in ("cw", "ead")))
    V["p2_calls"] = str(len(rows_raw))
    V["p2_changed_total"] = str(sum(r["pred_changed"] == "True" for r in rows_raw))
    V["p2_label_eq"] = str(sum(r["attack_generation_label_equals_clean_pred"] == "True" for r in rows_raw))
    V["p2_clean_conf_min"] = f(min(float(r["clean_confidence"]) for r in rows_raw), 4)
    V["p2_clean_conf_max"] = f(max(float(r["clean_confidence"]) for r in rows_raw), 4)
    V["p2_n_drift"] = str(man["segment_counts"]["drift_candidate"])
    V["p2_n_burst"] = str(man["segment_counts"]["burst_candidate"])
    V["p2_wall"] = f"{man['wall_clock_s']:.1f}"
    V["p2_platform"] = man["environment"]["platform"]
    V["p2_torch"] = man["environment"]["torch"]
    V["p2_ta"] = man["environment"]["torchattacks"]
    V["p2_threads"] = str(man["environment"]["torch_num_threads"])
    V["p2_interop"] = str(man["environment"]["torch_num_interop_threads"])
    V["p2_base_seed"] = str(man["seed_strategy"]["base_seed"])
    V["git_head_runs"] = man["protected_state_before"]["git_head"][:7]
    V["git_diff_sha"] = man["protected_state_before"]["git_diff_sha256"]
    V["git_diff_sha_short"] = man["protected_state_before"]["git_diff_sha256"][:12]
    cp = val["clean_parity"]
    TABLES["parity"] = md_table(["Parity 項目（Phase 2 validation.json `clean_parity`）", "結果"], [
        ["重建 segment 數／Phase 1 energy-detected candidate segment 數",
         f"{cp['segments_reconstructed']}／{cp['segments_expected_from_previous_csv']}"],
        ["input SHA-256 或位置不一致", cp["input_sha256_or_position_mismatch"]],
        ["clean prediction 不一致", cp["clean_pred_mismatch"]],
        ["clean confidence 最大絕對差", cp["clean_confidence_max_abs_diff"]],
        ["chunk 層級 sensing 不一致（比對 chunk 數）", f"{cp['chunk_level_mismatches']}（{cp['chunks_compared']}）"],
    ])
    prof = []
    for p in man["attack_profiles"]:
        prof.append([ATT_LABEL[p["attack"]], f"`{p['profile']}`",
                     "、".join(f"{k} = {v}" for k, v in p["params"].items()),
                     f"{p['matches_research_selection']}／{p['matches_pi5_profile_summary_and_manifest']}"])
    TABLES["attack_profiles"] = md_table(["攻擊", "Profile", "參數（Phase 2 manifest `attack_profiles`）",
                                          "與既有選定設定一致／與 Pi 5 sweep 紀錄一致"], prof)
    return val


# ----------------------------------------------------------------------------
# Phase 3: domain alignment
# ----------------------------------------------------------------------------

def phase3():
    man = rjson(use(P3 / "manifest.json", "Phase 3 sample-rate plan, thresholds, RadioML reference definition"))
    val = rjson(use(P3 / "validation.json", "Phase 3 validation checks"))
    use(P3 / "meeting_summary.md", "Phase 3 meeting summary")
    use(P3 / "run.log", "Phase 3 run log (provenance)")
    fs = rcsv(use(P3 / "feature_summary.csv", "Phase 3 per-group input feature medians"))
    sw = rcsv(use(P3 / "sample_rate_sweep.csv", "Phase 3 sample-rate sweep prediction distributions"))
    pp = rcsv(use(P3 / "preprocessing_sweep.csv", "Phase 3 preprocessing policy comparison"))
    plan = rcsv(use(P3 / "sample_rate_plan.csv", "Phase 3 admitted / excluded decimations"))
    use(P3 / "prediction_distribution.csv", "Phase 3 prediction distribution by group (incl. RadioML class x SNR)")
    use(P3 / "feature_distance_to_radioml.csv", "Phase 3 descriptive nearest RadioML group distances")

    fmap = {r["group"]: r for r in fs}
    groups = [("real_rf drift_candidate @1MS/s", "Real-RF Drift candidate（1 MS/s）"),
              ("real_rf burst_candidate @1MS/s", "Real-RF Burst candidate（1 MS/s）"),
              ("noise_only drift_candidate @1MS/s", "Noise-only（Drift 通道，1 MS/s）"),
              ("noise_only burst_candidate @1MS/s", "Noise-only（Burst 通道，1 MS/s）"),
              ("RadioML AM-DSB SNR18", "RadioML AM-DSB SNR 18 dB"),
              ("RadioML WBFM SNR18", "RadioML WBFM SNR 18 dB"),
              ("RadioML 8PSK SNR18", "RadioML 8PSK SNR 18 dB"),
              ("RadioML GFSK SNR18", "RadioML GFSK SNR 18 dB"),
              ("RadioML all SNR18", "RadioML 全類別 SNR 18 dB"),
              ("RadioML all SNR-20", "RadioML 全類別 SNR −20 dB")]
    rows = []
    for k, lab in groups:
        r = fmap[k]
        rows.append([lab, r["n"], g4(float(r["rms_median"])), f(float(r["dc_power_fraction_median"]), 3),
                     f(float(r["autocorr_lag1_median"]), 3), f(float(r["occupied_bw_90_norm_median"]), 4),
                     g4(float(r["spectral_flatness_median"])), f(float(r["amplitude_cv_median"]), 3),
                     f(float(r["phase_diff_std_median"]), 4)])
    TABLES["features"] = md_table(["群組", "n", "RMS", "DC 功率比", "lag-1 自相關幅值", "90% 佔用頻寬（/128 bins 比例）",
                                   "spectral flatness", "振幅 CV", "相位差 std（rad）"], rows)
    write_csv(DATA_OUT / "t_phase3_feature_comparison.csv",
              ["group", "n", "rms_median", "dc_power_fraction_median", "autocorr_lag1_median", "occupied_bw_90_norm_median",
               "spectral_flatness_median", "amplitude_cv_median", "phase_diff_std_median"],
              [[k] + [fmap[k][c] for c in ["n", "rms_median", "dc_power_fraction_median", "autocorr_lag1_median",
                                           "occupied_bw_90_norm_median", "spectral_flatness_median",
                                           "amplitude_cv_median", "phase_diff_std_median"]] for k, _ in groups])
    d = fmap["real_rf drift_candidate @1MS/s"]
    a18 = fmap["RadioML all SNR18"]
    V["rms_drift"] = g4(float(d["rms_median"]))
    V["rms_r18"] = g4(float(a18["rms_median"]))
    ratio = float(a18["rms_median"]) / float(d["rms_median"])
    V["rms_ratio"] = f(ratio, 2)
    V["rms_ratio_db"] = f(20 * math.log10(ratio), 1)
    V["dc_drift"] = f(float(d["dc_power_fraction_median"]), 3)
    V["lag1_drift"] = f(float(d["autocorr_lag1_median"]), 3)
    V["dc_r18_all"] = f(float(a18["dc_power_fraction_median"]), 3)
    V["dc_amdsb18"] = f(float(fmap["RadioML AM-DSB SNR18"]["dc_power_fraction_median"]), 3)
    V["pds_drift"] = f(float(d["phase_diff_std_median"]), 4)
    V["pds_r18"] = f(float(a18["phase_diff_std_median"]), 4)
    V["lag1_noise_drift"] = f(float(fmap["noise_only drift_candidate @1MS/s"]["autocorr_lag1_median"]), 3)
    V["obw_bins_drift"] = f"{float(d['occupied_bw_90_norm_median']) * 128:g}"
    V["dc_noise_drift"] = f(float(fmap["noise_only drift_candidate @1MS/s"]["dc_power_fraction_median"]), 3)

    # sample-rate sweep (radioml-native, all candidates vs noise only)
    def row(seg, rate):
        for r in sw:
            if (r["segment_set"] == seg and r["scenario"] == "all_candidates" and r["policy"] == "radioml-native"
                    and r["sample_rate_hz"] and float(r["sample_rate_hz"]) == rate):
                return r
        raise KeyError((seg, rate))
    rates = [float(p["sample_rate_hz"]) for p in plan if p["admitted"] == "True"]
    srows, fig_rows = [], []
    for rate in rates:
        e, nn = row("eligible", rate), row("noise_only_control", rate)
        ce, cn = json.loads(e["prediction_counts"]), json.loads(nn["prediction_counts"])
        tvn = tv(ce, cn)
        win = float(e["window_duration_s"]) * 1e3
        srows.append([f"{rate / 1e3:g}", f"{win:g}", pc(float(e["frac_AM-DSB"])), dist_str(ce),
                      pc(float(nn["frac_AM-DSB"])), dist_str(cn), f(tvn, 3), f(float(e["tv_distance_vs_1MSps"]), 3),
                      f(float(e["window_in_region_fraction_median"]), 3),
                      f"{e['n_window_fully_in_region']}／{pc(float(e['frac_AM-DSB_window_fully_in_region']))}"])
        fig_rows.append([rate, float(e["frac_AM-DSB"]), float(nn["frac_AM-DSB"]), tvn,
                         float(e["tv_distance_vs_1MSps"]), float(nn["tv_distance_vs_1MSps"])])
    TABLES["sample_rate"] = md_table(
        ["取樣率（kS/s）", "視窗長度（ms）", "candidate AM-DSB 比例", "candidate prediction 分布（n = 1436）",
         "noise-only AM-DSB 比例", "noise-only prediction 分布（n = 94）", "candidate 與 noise-only TV",
         "candidate 相對 1 MS/s TV", "視窗位於 region 內比例（中位數）", "視窗完全位於 region 內之 n／AM-DSB 比例"], srows)
    write_csv(DATA_OUT / "fig02_sample_rate_sweep.csv",
              ["sample_rate_hz", "candidate_frac_AM-DSB", "noise_only_frac_AM-DSB", "tv_candidate_vs_noise",
               "candidate_tv_vs_1MSps", "noise_only_tv_vs_1MSps"], fig_rows)
    V["tv_cn_max"] = f(max(r[3] for r in fig_rows), 3)
    V["tv_cn_min"] = f(min(r[3] for r in fig_rows), 3)
    V["tv_e1_max"] = f(max(r[4] for r in fig_rows), 3)
    V["tv_n1_max"] = f(max(r[5] for r in fig_rows), 3)
    allc = [r for r in sw if r["segment_set"] == "eligible" and r["scenario"] == "all_candidates"
            and r["policy"] == "radioml-native" and not r["sample_rate_hz"]][0]
    V["inregion_15k"] = f(float(row("eligible", 15625.0)["window_in_region_fraction_median"]), 3)
    V["n_noise"] = str(sum(json.loads(row("noise_only_control", 1e6)["prediction_counts"]).values()))
    V["ptv_pooled3"] = f(fig_rows[0][3], 3)
    V["stable_across_rates"] = pc(float(allc["frac_segments_stable_across_rates"]))
    V["amdsb_15k"] = pc(fig_rows[-1][1])
    V["amdsb_62k"] = pc(fig_rows[4][1])
    V["noise_amdsb_62k"] = pc(fig_rows[4][2])
    V["noise_amdsb_15k"] = pc(fig_rows[-1][2])
    excl = [p for p in plan if p["admitted"] != "True"][0]
    V["excluded_rate"] = f"{float(excl['sample_rate_hz']) / 1e3:g}"
    V["excluded_gain"] = f(float(excl["resampler_gain_at_cutoff_db"]), 2)
    V["n_rates"] = str(len(rates))
    th = man["summary_decision_thresholds"]
    V["thr_tv"] = str(th["substantial_tv_distance"])

    # preprocessing comparison
    def prow(domain, seg, scen, snr, policy):
        for r in pp:
            if (r["domain"] == domain and r["segment_set"] == seg and r["scenario"] == scen
                    and r["radioml_snr_db"] == snr and r["policy"] == policy and r["decimation"] in ("1", "")):
                return r
        raise KeyError((domain, seg, scen, snr, policy))
    items = [("Real-RF candidate（1 MS/s）", ("real_rf", "eligible", "all_candidates", "")),
             ("Noise-only（1 MS/s）", ("real_rf", "noise_only_control", "all_candidates", "")),
             ("RadioML SNR 18 dB", ("radioml", "radioml_reference", "", "18")),
             ("RadioML SNR −20 dB", ("radioml", "radioml_reference", "", "-20")),
             ("RadioML 4 個 SNR 合併", ("radioml", "radioml_reference", "", "all"))]
    prows, frows = [], []
    for lab, key in items:
        for pol in ["radioml-native", "legacy-unit-power"]:
            r = prow(*key, pol)
            cnt_ = json.loads(r["prediction_counts"])
            top, topn = max(cnt_.items(), key=lambda kv: kv[1])
            share = topn / int(r["n"])
            prows.append([lab, f"`{pol}`", r["n"], f"{top}（{pc(share)}）", r["n_distinct_pred"],
                          f(float(r["confidence_median"]), 4), g4(float(r["awn_input_power_median"])),
                          f(float(r["tv_distance_vs_other_policy"]), 3)])
            frows.append([lab, pol, int(r["n"]), top, share, int(r["n_distinct_pred"])])
            V[f"pp_{key[0]}_{key[1]}_{key[3]}_{pol}_top"] = f"{top} {pc(share)}"
    TABLES["preprocessing"] = md_table(
        ["資料", "policy", "n", "單一最多類別（占比）", "出現之類別數", "confidence 中位數", "AWN 輸入功率中位數",
         "兩 policy 間 TV"], prows)
    write_csv(DATA_OUT / "fig03_preprocessing_top_class.csv",
              ["data", "policy", "n", "top_class", "top_class_share", "n_distinct_pred"], frows)
    return fig_rows, frows, val


# ----------------------------------------------------------------------------
# Phase 4: characteristic rate
# ----------------------------------------------------------------------------

def phase4():
    man = rjson(use(P4 / "manifest.json", "Phase 4 estimator definitions, pre-registered rules, positive control design"))
    val = rjson(use(P4 / "validation.json", "Phase 4 validation checks and symbol_rate_status"))
    use(P4 / "meeting_summary.md", "Phase 4 meeting summary")
    use(P4 / "run.log", "Phase 4 run log (provenance)")
    srs = rcsv(use(P4 / "symbol_rate_summary.csv", "Phase 4 rate cluster summary with acceptance criteria"))
    ac = rcsv(use(P4 / "artifact_controls.csv", "Phase 4 artifact controls and synthetic positive controls"))
    sep = rcsv(use(P4 / "candidate_noise_separation.csv", "Phase 4 time-scale sensitivity candidate vs noise separation"))
    use(P4 / "sps_conditions.csv", "Phase 4 evaluated conditions (no SPS condition created)")
    use(P4 / "symbol_rate_candidates.csv", "Phase 4 per-unit rate peaks")

    rr = man["rate_rule"]
    V["r_support"] = str(rr["accept_min_support_candidate"])
    V["r_noise"] = str(rr["accept_max_support_noise"])
    V["r_gap"] = str(rr["accept_min_support_gap"])
    V["r_ptb"] = str(rr["accept_min_median_ptb_db"])
    V["r_peak"] = str(rr["peak_min_ptb_db"])
    V["r_units"] = str(rr["accept_min_units"])
    V["search_lo"] = f"{man['search_range_hz'][0]:.0f}"
    V["search_hi"] = f"{man['search_range_hz'][1]:.0f}"
    V["status_drift"] = val["symbol_rate_status"]["drift_candidate"]
    V["status_burst"] = val["symbol_rate_status"]["burst_candidate"]
    V["n_conditions"] = str(val["n_conditions_evaluated"])
    units = man["units"]
    rows, fig = [], []
    for scn in ["drift_candidate", "burst_candidate"]:
        for fam in ["F1_chunk", "F2_region"]:
            v = [r for r in srs if r["scenario"] == scn and r["family"] == fam]
            best = max(v, key=lambda r: float(r["candidate_support"]))
            bestgap = max(v, key=lambda r: float(r["support_gap"]))
            crit = lambda c: sum(r[c] == "True" for r in v)
            rows.append([SC_LABEL[scn], fam, len(v), f"{best['candidate_units']}／{best['noise_units']}",
                         f"{pc(float(best['candidate_support']))}（{float(best['cluster_center_hz']):.1f} Hz，{best['estimator']}）",
                         pc(float(best["noise_support"])),
                         f"{f(float(bestgap['support_gap']), 3)}（{float(bestgap['cluster_center_hz']):.1f} Hz）",
                         crit("crit_cross_unit_support"), crit("crit_support_gap"), crit("crit_prominence"),
                         crit("crit_fft_length_stable"), crit("crit_not_artifact"),
                         sum(r["accepted_candidate_characteristic_rate"] == "True" for r in v)])
            for r in v:
                fig.append([scn, fam, r["estimator"], float(r["cluster_center_hz"]), float(r["candidate_support"]),
                            float(r["noise_support"]), float(r["support_gap"]), r["accepted_candidate_characteristic_rate"]])
    TABLES["rate_summary"] = md_table(
        ["場景", "family", "cluster 數", "candidate／noise-only unit 數", "最高 candidate support（cluster，estimator）",
         "該 cluster 之 noise-only support", "最大 support gap（cluster）", "符合 cross-unit support",
         "符合 support gap", "符合 prominence", "符合 FFT 長度穩定", "非 artifact", "接受"], rows)
    write_csv(DATA_OUT / "fig04_rate_cluster_support.csv",
              ["scenario", "family", "estimator", "cluster_center_hz", "candidate_support", "noise_support",
               "support_gap", "accepted"], fig)
    V["n_clusters"] = str(len(srs))
    V["max_burst_f1_support"] = pc(max(float(r["candidate_support"]) for r in srs
                                       if r["scenario"] == "burst_candidate" and r["family"] == "F1_chunk"))
    V["n_accepted"] = str(sum(r["accepted_candidate_characteristic_rate"] == "True" for r in srs))
    V["max_cand_support"] = pc(max(float(r["candidate_support"]) for r in srs))
    V["max_gap"] = f(max(float(r["support_gap"]) for r in srs), 3)

    # positive control coverage
    posc = [r for r in ac if r["control"] == "estimator_positive_control"]
    cov = defaultdict(lambda: defaultdict(float))
    for r in posc:
        k = (r["modulation_of_synthetic_control"], float(r["freq_hz"]), float(r["snr_db"]))
        cov[k][r["estimator"]] = max(cov[k][r["estimator"]], float(r["detection_fraction"]))
    prow = []
    for (mod, rate, snr), est in sorted(cov.items()):
        ok = [e for e in ["env", "pdiff", "pdiff2", "dpdiff"] if est.get(e, 0) >= 0.5]
        prow.append([mod, f"{rate:.1f}", f"{snr:.0f}"] + [pc(est.get(e, 0), 0) for e in ["env", "pdiff", "pdiff2", "dpdiff"]]
                    + ["可偵測" if ok else "不可偵測"])
    TABLES["posctrl"] = md_table(["合成訊號", "已知 rate（Hz）", "in-channel SNR（dB）", "env", "pdiff", "pdiff2", "dpdiff",
                                  "至少一個 estimator ≥ 50%"], prow)
    V["posctrl_combo_ok"] = str(sum(float(r["detection_fraction"]) >= 0.5 for r in posc))
    V["posctrl_combo_n"] = str(len(posc))
    V["posctrl_cond_ok"] = str(sum(1 for r in prow if r[-1] == "可偵測"))
    V["posctrl_cond_n"] = str(len(prow))
    V["posctrl_real"] = str(int(posc[0]["n_realizations"]))
    write_csv(DATA_OUT / "t_phase4_positive_control_coverage.csv",
              ["modulation", "rate_hz", "snr_db", "env_max", "pdiff_max", "pdiff2_max", "dpdiff_max", "coverage"], prow)

    # artifact controls: strongest peak on known processing frequency (aggregated)
    fl = [r for r in ac if r["control"] == "fft_length_and_artifact_hits"]
    agg = defaultdict(lambda: [0, 0, Counter()])
    for r in fl:
        k = (r["family"], r["scenario"], r["unit_set"])
        agg[k][0] += int(r["n_strongest_peak_on_known_artifact"] or 0)
        agg[k][1] += int(r["n_units"] or 0)
        for name, n in json.loads(r["artifact_hits"] or "{}").items():
            agg[k][2][name] += n
    arow = []
    for fam in ["F1_chunk", "F2_region"]:
        for scn in ["drift_candidate", "burst_candidate"]:
            for us in ["candidate", "noise_only"]:
                hit, tot, c = agg[(fam, scn, us)]
                top = "、".join(f"{k} {v}" for k, v in c.most_common(3))
                arow.append([fam, SC_LABEL[scn], us, f"{hit}／{tot}（{pc(hit / tot)}）", top])
    TABLES["artifact"] = md_table(["family", "場景", "unit set", "最強峰值落在已知處理頻率之比例（彙整 4 estimator × FFT 長度）",
                                   "最常見之已知頻率（次數）"], arow)
    kp = [r for r in ac if r["control"] == "known_processing_frequency"]
    V["known_freqs"] = "、".join(f"{r['name']}" for r in kp)
    write_csv(DATA_OUT / "t_phase4_artifact_hits.csv", ["family", "scenario", "unit_set", "hits_over_units", "top_known_freqs"], arow)

    # time-scale sensitivity separation
    srow = []
    for r in sep:
        srow.append([f"`{r['condition_id']}`", SC_LABEL.get(r["scenario"], r["scenario"]),
                     f"{r['n_candidate']}／{r['n_noise_only']}", f(float(r["tv_distance"]), 3),
                     f(float(r["js_divergence_bits"]), 4), f(float(r["autocorr_lag1_cliffs_delta"]), 3),
                     f(float(r["occupied_bw_90_norm_cliffs_delta"]), 3), f(float(r["phase_diff_std_cliffs_delta"]), 3),
                     r["improved_candidate_noise_separation"] or "N/A（baseline）"])
    TABLES["timescale"] = md_table(["condition", "場景", "n candidate／noise", "prediction TV", "JS divergence（bits）",
                                    "lag-1 Cliff's δ", "佔用頻寬 Cliff's δ", "相位差 std Cliff's δ", "improved separation"], srow)
    V["sep_rule_tv"] = str(man["separation_rule"]["tv_increase_over_1MSps_baseline"])
    V["sep_rule_delta"] = str(man["separation_rule"]["representation_min_abs_cliffs_delta"])
    V["n_improved"] = str(sum(r["improved_candidate_noise_separation"] == "True" for r in sep))
    return fig, val


# ----------------------------------------------------------------------------
# Phase 5: internal representation
# ----------------------------------------------------------------------------
LAYERS = ["R0_input_handcrafted", "L0_input_iq", "L1_conv1", "L2_conv2", "L3_lifting_approx", "L4_lifting_details",
          "L5_pooled_concat", "L6_post_se", "L7_pre_classifier", "L8_logits"]
LSHORT = {k: k.split("_")[0] for k in LAYERS}


def phase5():
    man = rjson(use(P5 / "manifest.json", "Phase 5 checkpoints, decision rules, PCA, prediction-level summary"))
    val = rjson(use(P5 / "validation.json", "Phase 5 validation incl. hook parity"))
    inv = rjson(use(P5 / "model_layer_inventory.json", "Phase 5 module inventory and probe shapes"))
    use(P5 / "meeting_summary.md", "Phase 5 meeting summary")
    use(P5 / "run.log", "Phase 5 run log (provenance)")
    sep = rcsv(use(P5 / "candidate_noise_layer_separation.csv", "Phase 5 layer-wise H, permutation p, MMD"))
    ood = rcsv(use(P5 / "radioml_ood_by_layer.csv", "Phase 5 RadioML OOD distances by layer"))
    ct = rcsv(use(P5 / "classifier_transition_summary.csv", "Phase 5 pre-classifier to prediction transition"))
    probe = rcsv(use(P5 / "optional_linear_probe.csv", "Phase 5 optional linear probe AUC"))
    pca = rcsv(use(P5 / "pca_coordinates.csv", "Phase 5 PCA coordinates (fit on RadioML only)"))
    rs = rcsv(use(P5 / "representation_summary.csv", "Phase 5 compact representation dims"))

    shapes = {}
    for mod in inv["modules"]:
        for c in mod["selected_checkpoints"]:
            shapes[c["checkpoint_id"]] = (mod["module_path"], c["hook_kind"], c.get("tuple_index"),
                                          mod["input_shapes_probe"], mod["output_shapes_probe"])
    cdim = {r["layer"]: r["compact_dim"] for r in rs if r["population"] == "radioml_fit"}

    def shape_of(cid):
        mp, hk, ti, ins, outs = shapes[cid]
        def flat(x):  # unwrap single-element nesting down to a list of ints or list of shapes
            while isinstance(x, list) and len(x) == 1 and isinstance(x[0], list):
                x = x[0]
            return x
        if hk == "forward_pre_hook":
            s = flat(ins)
        else:
            s = flat(outs)
        if s and isinstance(s[0], list):  # tuple output / input
            s = s[ti if ti is not None else 0]
        return "[" + ", ".join(str(x) for x in s) + "]"
    rows = [["R0", "（無 hook；輸入端手工特徵）", "21 個 scale／time-scale 特徵（RMS、DC 功率比、自相關、佔用頻寬、相位差 std 等）",
             "N/A", cdim["R0_input_handcrafted"]]]
    for c in man["checkpoints"]:
        cid = c["checkpoint_id"]
        rows.append([LSHORT[cid], f"`{c['module_path']}`（{'forward pre-hook' if c['hook_kind'] == 'pre' else 'forward hook'}"
                     + (f"，tuple {c['tuple_index']}" if c["tuple_index"] is not None else "") + "）",
                     c["role"], shape_of(cid), cdim[cid]])
    TABLES["layers"] = md_table(["Checkpoint", "實際 module（hook）", "Representation 意義（manifest `role`）",
                                 "原始 shape（B = 1）", "compact 維度"], rows)

    hp = val["hook_parity"]
    TABLES["hook_parity"] = md_table(["Hook parity 項目（Phase 5 validation.json）", "結果"], [
        ["小集合 logits 逐位元相同（n）", f"{hp['small_set_bitwise_equal']}（{hp['small_set_n']}）"],
        ["小集合 logits 最大絕對差", hp["small_set_max_abs_diff"]],
        ["全集合 logits 逐位元相同（n）", f"{hp['full_set_bitwise_equal']}（{hp['full_set_n']}）"],
        ["全集合 logits 最大絕對差", hp["full_set_max_abs_diff"]],
        ["prediction 相同比例", hp["prediction_equal_fraction"]],
        ["每次 forward 之 hook 呼叫數", "全部 checkpoint 均為 1.0"],
        ["hooks_do_not_change_logits／predictions", f"{val['hooks_do_not_change_logits']}／{val['hooks_do_not_change_predictions']}"],
        ["model_state_unchanged_by_hooks／hooks_removed", f"{val['model_state_unchanged_by_hooks']}／{val['hooks_removed']}"],
        ["real-RF prediction 與前一輪一致", val["real_rf_predictions_match_previous_round"]],
    ])
    V["hook_full_n"] = str(hp["full_set_n"])
    V["hook_small_n"] = str(hp["small_set_n"])

    dr = man["decision_rule"]
    V["H_min"] = str(dr["present"]["H_min"])
    V["p_max"] = str(dr["present"]["perm_p_max"])
    V["n_perm"] = "199"
    V["p_floor"] = f(1 / 200, 3)

    S = {(r["layer"], r["comparison"]): r for r in sep}
    hrows, hfig = [], []
    GATE = {"present": "present", "near_zero": "未達 present gate（manifest: near_zero）"}
    for L in LAYERS:
        d, b, p = S[(L, "drift")], S[(L, "burst")], S[(L, "pooled")]
        hrows.append([LSHORT[L], f(float(d["energy_coefficient_H"]), 3), d["energy_perm_p"], d["mmd_perm_p"],
                      GATE[d["separation_status"]], f(float(b["energy_coefficient_H"]), 3), b["energy_perm_p"], b["mmd_perm_p"],
                      GATE[b["separation_status"]], f"{f(float(b['H_chunk_half_a']), 3)}／{f(float(b['H_chunk_half_b']), 3)}",
                      f(float(p["energy_coefficient_H"]), 3)])
        hfig.append([L, float(d["energy_coefficient_H"]), float(d["energy_perm_p"]), d["separation_status"],
                     float(b["energy_coefficient_H"]), float(b["energy_perm_p"]), b["separation_status"],
                     float(p["energy_coefficient_H"]), float(p["energy_perm_p"]), p["separation_status"]])
        for scn, r in (("drift", d), ("burst", b), ("pooled", p)):
            V[f"H_{scn}_{LSHORT[L]}"] = f(float(r["energy_coefficient_H"]), 3)
            V[f"Hp_{scn}_{LSHORT[L]}"] = r["energy_perm_p"]
    TABLES["H"] = md_table(["層", "Drift H", "Drift p（energy）", "Drift p（MMD）", "Drift 狀態", "Burst H", "Burst p（energy）",
                            "Burst p（MMD）", "Burst 狀態", "Burst chunk 半分 H（A／B）", "Pooled H"], hrows)
    write_csv(DATA_OUT / "fig05_separation_H_by_layer.csv",
              ["layer", "drift_H", "drift_p", "drift_status", "burst_H", "burst_p", "burst_status", "pooled_H", "pooled_p",
               "pooled_status"], hfig)
    mp_ = {S[(L, "burst")]["mmd_perm_p"] for L in ("L6_post_se", "L7_pre_classifier", "L8_logits")}
    V["mmdp_burst_L6_L8"] = mp_.pop() if len(mp_) == 1 else "/".join(sorted(mp_))
    d0 = S[("L0_input_iq", "drift")]
    V["n_chunks_drift_c"] = d0["n_candidate_chunks"]
    V["n_chunks_drift_n"] = d0["n_noise_only_chunks"]
    b0 = S[("L0_input_iq", "burst")]
    V["n_chunks_burst_c"] = b0["n_candidate_chunks"]
    V["n_chunks_burst_n"] = b0["n_noise_only_chunks"]

    O = {(r["layer"], r["population"]): r for r in ood}
    orows, ofig = [], []
    for L in LAYERS:
        ho = O[(L, "radioml_holdout")]
        hold_nn = float(ho["radioml_holdout_dist_to_nearest_cell_median"])
        vals = []
        for pop in ["drift_candidate", "drift_noise_only", "burst_candidate", "burst_noise_only"]:
            vals.append(float(O[(L, pop)]["frac_beyond_radioml_holdout_p99"]))
        pcand = O[(L, "pooled_candidate")]
        pnoise = O[(L, "pooled_noise_only")]
        rc = float(pcand["dist_to_nearest_radioml_cell_centroid_median"]) / hold_nn
        rn = float(pnoise["dist_to_nearest_radioml_cell_centroid_median"]) / hold_nn
        dc = O[(L, "drift_candidate")]
        orows.append([LSHORT[L], pc(float(ho["frac_beyond_radioml_holdout_p99"])), *(pc(x) for x in vals),
                      f(float(pcand["dist_to_nearest_radioml_cell_centroid_median"]), 2), f(hold_nn, 2), f(rc, 2),
                      f"{dc['nearest_radioml_reference_cell_mode']}（{pc(float(dc['nearest_radioml_reference_cell_mode_share']))}）"])
        ofig.append([L, float(ho["frac_beyond_radioml_holdout_p99"])] + vals + [rc, rn])
        V[f"ood_ratio_{LSHORT[L]}"] = f(rc, 2)
        V[f"ood_dc_{LSHORT[L]}"] = pc(vals[0])
        V[f"ood_nn_{LSHORT[L]}"] = f"{dc['nearest_radioml_reference_cell_mode']}（{pc(float(dc['nearest_radioml_reference_cell_mode_share']))}）"
    TABLES["ood"] = md_table(["層", "RadioML held-out 超出 p99", "Drift cand 超出 p99", "Drift noise 超出 p99",
                              "Burst cand 超出 p99", "Burst noise 超出 p99",
                              "candidate 至最近 RadioML cell 距離中位數", "RadioML held-out 對應中位數", "比值",
                              "Drift cand 最常見之 nearest RadioML reference cell（比例）"], orows)
    write_csv(DATA_OUT / "fig06_ood_by_layer.csv",
              ["layer", "radioml_holdout_frac_beyond_p99", "drift_candidate", "drift_noise_only", "burst_candidate",
               "burst_noise_only", "pooled_candidate_nn_dist_ratio_to_holdout", "pooled_noise_nn_dist_ratio_to_holdout"], ofig)
    mids = ["L2_conv2", "L3_lifting_approx", "L4_lifting_details", "L5_pooled_concat", "L6_post_se", "L7_pre_classifier"]
    V["ood_min_L2_L7"] = pc(min(float(O[(L, p_)]["frac_beyond_radioml_holdout_p99"]) for L in mids
                              for p_ in ["drift_candidate", "drift_noise_only", "burst_candidate", "burst_noise_only"]))
    V["l7_cand_dist"] = f(float(O[("L7_pre_classifier", "drift_candidate")]["dist_to_nearest_radioml_cell_centroid_median"]), 1)
    V["l7_noise_dist"] = f(float(O[("L7_pre_classifier", "drift_noise_only")]["dist_to_nearest_radioml_cell_centroid_median"]), 1)
    V["l7_hold_dist"] = f(float(O[("L7_pre_classifier", "radioml_holdout")]["radioml_holdout_dist_to_nearest_cell_median"]), 2)
    V["l0_cent_cand"] = f(float(O[("L0_input_iq", "pooled_candidate")]["dist_to_radioml_centroid_median"]), 2)
    V["l0_cent_hold"] = f(float(O[("L0_input_iq", "radioml_holdout")]["dist_to_radioml_centroid_median"]), 2)

    # prediction-level
    trows = []
    for r in ct:
        if r["stage"].startswith("argmax"):
            trows.append([r["comparison"], f(float(r["prediction_tv"]), 4), f(float(r["mean_softmax_tv"]), 3),
                          f"{r['candidate_top_class']}（{pc(float(r['candidate_top_share']))}）",
                          f"{r['noise_top_class']}（{pc(float(r['noise_top_share']))}）"])
            V[f"msoft_{r['comparison']}"] = f(float(r["mean_softmax_tv"]), 3)
            V[f"ptv_{r['comparison']}"] = f(float(r["prediction_tv"]), 4)
    pl = man["prediction_level"]
    for k in ("drift", "burst", "pooled"):
        trows_k = [t for t in trows if t[0] == k][0]
        trows_k.insert(1, f"{dist_str(pl[k]['candidate_counts'])}／{dist_str(pl[k]['noise_counts'])}")
    TABLES["transition"] = md_table(["比較", "prediction 分布（candidate／noise-only）", "prediction TV", "平均 softmax TV",
                                     "candidate 最多類別", "noise-only 最多類別"], trows)
    dec = man["decision"]["per_scenario"]
    V["caseC_drift"] = str(dec["drift"]["case_C"])
    V["caseC_burst"] = str(dec["burst"]["case_C"])
    V["caseB_drift"] = str(dec["drift"]["case_B"])
    V["caseB_burst"] = str(dec["burst"]["case_B"])
    V["caseA_drift"] = str(dec["drift"]["case_A"])
    V["caseD_drift"] = str(dec["drift"]["case_D"])
    V["caseD_burst"] = str(dec["burst"]["case_D"])
    V["caseA_burst"] = str(dec["burst"]["case_A"])

    # probe
    P = {(r["layer"], r["probe_setting"], r["label_control"]): r for r in probe}
    prows = []
    for L in LAYERS:
        get = lambda s, c: f(float(P[(L, s, c)]["roc_auc"]), 3)
        prows.append([LSHORT[L], get("drift_cv", "real_candidate_noise_labels"), get("drift_cv", "chunk_shuffled_labels"),
                      get("burst_cv", "real_candidate_noise_labels"), get("burst_cv", "chunk_shuffled_labels"),
                      get("drift_to_burst", "real_candidate_noise_labels"), get("drift_to_burst", "chunk_shuffled_labels"),
                      get("burst_to_drift", "real_candidate_noise_labels"), get("burst_to_drift", "chunk_shuffled_labels")])
        V[f"auc_dcv_{LSHORT[L]}"] = get("drift_cv", "real_candidate_noise_labels")
        V[f"auc_bcvs_{LSHORT[L]}"] = get("burst_cv", "chunk_shuffled_labels")
        V[f"auc_bcv_{LSHORT[L]}"] = get("burst_cv", "real_candidate_noise_labels")
        V[f"auc_d2b_{LSHORT[L]}"] = get("drift_to_burst", "real_candidate_noise_labels")
        V[f"auc_b2d_{LSHORT[L]}"] = get("burst_to_drift", "real_candidate_noise_labels")
    L18 = LAYERS[2:]
    auc = lambda L, s_, c: float(P[(L, s_, c)]["roc_auc"])
    V["auc_dcv_min_L1_L8"] = f(min(auc(L, "drift_cv", "real_candidate_noise_labels") for L in L18), 3)
    V["auc_dcv_max_L1_L8"] = f(max(auc(L, "drift_cv", "real_candidate_noise_labels") for L in L18), 3)
    V["auc_cross_min_L1_L8"] = f(min(auc(L, s_, "real_candidate_noise_labels") for L in L18
                                     for s_ in ("drift_to_burst", "burst_to_drift")), 3)
    V["auc_dshuf_min"] = f(min(auc(L, "drift_cv", "chunk_shuffled_labels") for L in LAYERS), 3)
    V["auc_dshuf_max"] = f(max(auc(L, "drift_cv", "chunk_shuffled_labels") for L in LAYERS), 3)
    V["burst_probe_n"] = P[("L0_input_iq", "burst_cv", "real_candidate_noise_labels")]["n_train_or_total"]
    TABLES["probe"] = md_table(["層", "Drift CV", "Drift 打亂", "Burst CV", "Burst 打亂", "Drift→Burst", "Drift→Burst 打亂",
                                "Burst→Drift", "Burst→Drift 打亂"], prows)
    write_csv(DATA_OUT / "t_phase5_probe_auc.csv",
              ["layer", "drift_cv", "drift_cv_shuffled", "burst_cv", "burst_cv_shuffled", "drift_to_burst",
               "drift_to_burst_shuffled", "burst_to_drift", "burst_to_drift_shuffled"], prows)
    l7 = [r for r in pca if r["layer"] == "L7_pre_classifier"]
    ev = man["pca"]["L7_pre_classifier"]["explained_variance_ratio_pc1_3"]
    V["pca_l7_ev1"] = pc(ev[0])
    V["pca_l7_ev2"] = pc(ev[1])
    V["pca_fit_n"] = str(man["pca"]["L7_pre_classifier"]["fit_n"])
    V["n_radioml"] = str(val["n_radioml"])
    V["p5_wall"] = f"{man['wall_clock_s']:.1f}"
    return hfig, ofig, l7, ev, val


# ----------------------------------------------------------------------------
# SVG figures (static, light surface, explicit white background)
# ----------------------------------------------------------------------------
C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
C_REF, C_TXT, C_TXT2, C_GRID, C_AXIS = "#8a8984", "#0b0b0b", "#52514e", "#e4e3df", "#9b9a95"
FONT = "'Noto Sans CJK TC','Noto Sans TC','Microsoft JhengHei','PingFang TC',Arial,sans-serif"


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h = w, h
        self.p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                  f'font-family="{FONT}" font-size="12">',
                  f"<title>{title}</title>",
                  f'<rect width="{w}" height="{h}" fill="#ffffff"/>']

    def add(self, s):
        self.p.append(s)

    def text(self, x, y, s, size=12, anchor="start", color=C_TXT, weight="normal", rot=None):
        tr = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot is not None else ""
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" '
                 f'font-weight="{weight}"{tr}>{s}</text>')

    def line(self, x1, y1, x2, y2, color=C_AXIS, w=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}"{d}/>')

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.p + ["</svg>"]) + "\n", encoding="utf-8")


class Axes:
    def __init__(self, svg, x0, y0, w, h, xlim, ylim, xlog=False, ylog=False):
        self.s, self.x0, self.y0, self.w, self.h = svg, x0, y0, w, h
        self.xlim, self.ylim, self.xlog, self.ylog = xlim, ylim, xlog, ylog

    def _t(self, v, lim, log):
        if log:
            return (math.log10(v) - math.log10(lim[0])) / (math.log10(lim[1]) - math.log10(lim[0]))
        return (v - lim[0]) / (lim[1] - lim[0])

    def X(self, v):
        return self.x0 + self._t(v, self.xlim, self.xlog) * self.w

    def Y(self, v):
        return self.y0 + self.h - self._t(v, self.ylim, self.ylog) * self.h

    def grid_y(self, ticks, fmt=lambda v: f"{v:g}"):
        for t in ticks:
            y = self.Y(t)
            self.s.line(self.x0, y, self.x0 + self.w, y, C_GRID)
            self.s.text(self.x0 - 6, y + 4, fmt(t), 11, "end", C_TXT2)

    def ticks_x(self, ticks, labels=None, rot=None):
        for i, t in enumerate(ticks):
            x = self.X(t)
            self.s.line(x, self.y0 + self.h, x, self.y0 + self.h + 4, C_AXIS)
            lab = labels[i] if labels else f"{t:g}"
            if rot:
                self.s.text(x + 3, self.y0 + self.h + 14, lab, 11, "end", C_TXT2, rot=rot)
            else:
                self.s.text(x, self.y0 + self.h + 17, lab, 11, "middle", C_TXT2)

    def frame(self):
        self.s.line(self.x0, self.y0 + self.h, self.x0 + self.w, self.y0 + self.h, C_AXIS)
        self.s.line(self.x0, self.y0, self.x0, self.y0 + self.h, C_AXIS)

    def polyline(self, pts, color, w=2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        pp = " ".join(f"{self.X(x):.1f},{self.Y(y):.1f}" for x, y in pts)
        self.s.add(f'<polyline fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round"{d} points="{pp}"/>')

    def marker(self, x, y, color, filled=True, r=4.5, shape="circle"):
        fill = color if filled else "#ffffff"
        if shape == "circle":
            self.s.add(f'<circle cx="{self.X(x):.1f}" cy="{self.Y(y):.1f}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="2"/>')
        else:
            X, Y = self.X(x), self.Y(y)
            self.s.add(f'<rect x="{X - r:.1f}" y="{Y - r:.1f}" width="{2 * r}" height="{2 * r}" fill="{fill}" '
                       f'stroke="{color}" stroke-width="2"/>')


def legend(svg, x, y, items):
    """items: (label, color, dash, filled, shape)"""
    for i, (lab, col, dash, filled, shape) in enumerate(items):
        yy = y + i * 20
        d = f' stroke-dasharray="{dash}"' if dash else ""
        svg.add(f'<line x1="{x}" y1="{yy}" x2="{x + 26}" y2="{yy}" stroke="{col}" stroke-width="2"{d}/>')
        if shape:
            fill = col if filled else "#ffffff"
            if shape == "circle":
                svg.add(f'<circle cx="{x + 13}" cy="{yy}" r="4.5" fill="{fill}" stroke="{col}" stroke-width="2"/>')
            else:
                svg.add(f'<rect x="{x + 8.5}" y="{yy - 4.5}" width="9" height="9" fill="{fill}" stroke="{col}" stroke-width="2"/>')
        svg.text(x + 34, yy + 4, lab, 12, "start", C_TXT)


def fig01_waterfall(man1):
    """Two existing waterfall PNGs (unchanged pixels, base64-embedded) with axes added from the
    constants of experiments/plot_iss_waterfall.py (FS, view 437.78-437.85 MHz, STEP 0.25 s)."""
    src = [(P0 / "waterfall/repeater_event_waterfall_zoom.png", 390, 570, "(a) 390–570 s（含 Drift 場景 430–530 s）",
            430, 530, float(V["drift_mhz"]), "Drift candidate centre"),
           (P0 / "waterfall/aprs_event_waterfall_zoom.png", 870, 1020, "(b) 870–1020 s（含 Burst 場景 930–970 s）",
            930, 970, float(V["burst_mhz"]), "Burst candidate centre")]
    f_lo, f_hi = 437.78, 437.85
    pw, ph = 600, 360
    W, H = 2 * pw + 360, ph + 150
    s = Svg(W, H, "Waterfall context of the 2026-11-08 capture")
    s.text(20, 26, "2026-11-08 錄波 waterfall（既有 PNG 像素未修改；軸由 plot_iss_waterfall.py 常數標示）", 15, weight="bold")
    for i, (png, t0, t1, ttl, s0, s1, fc, lab) in enumerate(src):
        use(png, "Waterfall PNG embedded unchanged in fig01 (output of experiments/plot_iss_waterfall.py)")
        x0, y0 = 80 + i * (pw + 160), 60
        b64 = base64.b64encode(png.read_bytes()).decode()
        s.add(f'<image x="{x0}" y="{y0}" width="{pw}" height="{ph}" preserveAspectRatio="none" '
              f'href="data:image/png;base64,{b64}"/>')
        ax = Axes(s, x0, y0, pw, ph, (f_lo, f_hi), (t1, t0))
        s.text(x0, y0 - 10, ttl, 13, weight="bold")
        for fq in [437.78, 437.79, 437.80, 437.81, 437.82, 437.83, 437.84, 437.85]:
            x = ax.X(fq)
            s.line(x, y0 + ph, x, y0 + ph + 4, C_AXIS)
            s.text(x, y0 + ph + 17, f"{fq:.2f}", 11, "middle", C_TXT2)
        s.text(x0 + pw / 2, y0 + ph + 36, "頻率（MHz）", 12, "middle", C_TXT2)
        step = 30 if t1 - t0 > 160 else 30
        t = t0
        while t <= t1:
            y = ax.Y(t)
            s.line(x0 - 4, y, x0, y, C_AXIS)
            s.text(x0 - 7, y + 4, f"{t:.0f}", 11, "end", C_TXT2)
            t += step
        s.text(x0 - 48, y0 + ph / 2, "elapsed time（s）", 12, "middle", C_TXT2, rot=-90)
        # candidate centre and passband
        xc = ax.X(fc)
        half = float(V["passband_khz"]) / 2 / 1e3
        s.line(xc, y0, xc, y0 + ph, "#ffffff", 1.5, "6,4")
        s.line(ax.X(fc - half), y0, ax.X(fc - half), y0 + ph, "#ffffff", 1, "2,3")
        s.line(ax.X(fc + half), y0, ax.X(fc + half), y0 + ph, "#ffffff", 1, "2,3")
        # scenario window brackets on the right
        xr = x0 + pw + 6
        s.add(f'<rect x="{xr}" y="{ax.Y(s0):.1f}" width="6" height="{ax.Y(s1) - ax.Y(s0):.1f}" fill="{C_BLUE if i == 0 else C_ORANGE}"/>')
        s.text(xr + 10, (ax.Y(s0) + ax.Y(s1)) / 2 - 4, "場景時間窗", 11, "start", C_TXT2)
        s.text(xr + 10, (ax.Y(s0) + ax.Y(s1)) / 2 + 12, f"{s0}–{s1} s", 11, "start", C_TXT)
        s.text(x0 + pw / 2, y0 + ph + 56, f"白色虛線：{lab} {fc:.6f} MHz；點線：±{half * 1e3:.2f} kHz 通道", 11, "middle", C_TXT2)
    s.text(20, H - 14, "色階：相對 noise median 之功率，−5 至 25 dB（plot_iss_waterfall.py：DB_MIN／DB_MAX）。", 11, "start", C_TXT2)
    out = FIG_OUT / "fig01_waterfall_candidate_context.svg"
    s.save(out)
    FIG_SOURCES.append((out.name, "results/iss_20261108_initial/waterfall/repeater_event_waterfall_zoom.png; "
                        "results/iss_20261108_initial/waterfall/aprs_event_waterfall_zoom.png; "
                        "results/meeting_20261110/iss_awn/manifest.json",
                        "PNG pixels embedded unchanged; axes from experiments/plot_iss_waterfall.py constants"))


def fig02_sample_rate(rows):
    s = Svg(980, 470, "Sample rate vs AM-DSB share")
    s.text(20, 26, "取樣率對 AWN prediction 之影響：candidate 與 noise-only 同步移動", 15, weight="bold")
    rates = [r[0] for r in rows]
    a = Axes(s, 80, 70, 520, 320, (12000, 1.3e6), (0, 1), xlog=True)
    a.grid_y([0, .2, .4, .6, .8, 1.0], lambda v: f"{v * 100:.0f}%")
    a.frame()
    a.ticks_x(rates, [f"{r / 1e3:g}" for r in rates])
    s.text(80 + 260, 440, "取樣率（kS/s，log）", 12, "middle", C_TXT2)
    s.text(80, 58, "(a) AM-DSB prediction 比例（radioml-native）", 13, weight="bold")
    a.polyline([(r[0], r[1]) for r in rows], C_BLUE)
    a.polyline([(r[0], r[2]) for r in rows], C_ORANGE, dash="6,4")
    for r in rows:
        a.marker(r[0], r[1], C_BLUE)
        a.marker(r[0], r[2], C_ORANGE, filled=False, shape="square")
    legend(s, 380, 300, [("Real-RF candidate（n = 1436）", C_BLUE, None, True, "circle"),
                         ("Noise-only control（n = 94）", C_ORANGE, "6,4", False, "square")])
    b = Axes(s, 690, 70, 250, 320, (12000, 1.3e6), (0, 1), xlog=True)
    b.grid_y([0, .2, .4, .6, .8, 1.0], lambda v: f"{v:.1f}")
    b.frame()
    b.ticks_x([15625, 125000, 1e6], ["15.6", "125", "1000"])
    s.text(690, 58, "(b) candidate 與 noise-only 之 TV distance", 13, weight="bold")
    b.line = None
    y = b.Y(float(V["thr_tv"]))
    s.line(690, y, 940, y, C_REF, 1, "4,3")
    s.text(938, y - 5, f"門檻 {V['thr_tv']}", 11, "end", C_TXT2)
    b.polyline([(r[0], r[3]) for r in rows], C_AQUA)
    for r in rows:
        b.marker(r[0], r[3], C_AQUA)
    s.text(690 + 125, 440, "取樣率（kS/s，log）", 12, "middle", C_TXT2)
    out = FIG_OUT / "fig02_sample_rate_prediction_shift.svg"
    s.save(out)
    FIG_SOURCES.append((out.name, "docs/research/real_rf_20261111_review/data/fig02_sample_rate_sweep.csv "
                        "← results/iss_real_rf_domain_alignment_20261110_112958/sample_rate_sweep.csv", "TV computed from prediction_counts"))


def fig03_preprocessing(rows):
    s = Svg(1000, 420, "Preprocessing policy vs top-class share")
    s.text(20, 26, "AWN 輸入振幅 policy 與單一最多類別占比：legacy-unit-power 在 RadioML 上亦造成集中", 15, weight="bold")
    data = sorted({r[0] for r in rows}, key=[r[0] for r in rows].index)
    x0, w = 260, 560
    a = Axes(s, x0, 60, w, 300, (0, 1), (0, 1))
    for t in [0, .2, .4, .6, .8, 1.0]:
        x = a.X(t)
        s.line(x, 60, x, 360, C_GRID)
        s.text(x, 378, f"{t * 100:.0f}%", 11, "middle", C_TXT2)
    s.text(x0 + w / 2, 400, "單一最多類別占比", 12, "middle", C_TXT2)
    bh, gap = 18, 2
    for i, dname in enumerate(data):
        yb = 70 + i * 58
        s.text(x0 - 10, yb + bh + 4, dname, 12, "end", C_TXT)
        for j, pol in enumerate(["radioml-native", "legacy-unit-power"]):
            r = [q for q in rows if q[0] == dname and q[1] == pol][0]
            col = C_BLUE if j == 0 else C_ORANGE
            y = yb + j * (bh + gap)
            wpx = a.X(r[4]) - x0
            s.add(f'<rect x="{x0}" y="{y}" width="{wpx:.1f}" height="{bh}" rx="2" fill="{col}"/>')
            s.text(x0 + wpx + 6, y + 13, f"{r[3]} {r[4] * 100:.1f}%（{r[5]} 類）", 11, "start", C_TXT)
    legend(s, 260, 46, [("radioml-native", C_BLUE, None, True, "square")])
    legend(s, 440, 46, [("legacy-unit-power", C_ORANGE, None, True, "square")])
    out = FIG_OUT / "fig03_preprocessing_class_concentration.svg"
    s.save(out)
    FIG_SOURCES.append((out.name, "docs/research/real_rf_20261111_review/data/fig03_preprocessing_top_class.csv "
                        "← results/iss_real_rf_domain_alignment_20261110_112958/preprocessing_sweep.csv", "top class from prediction_counts"))


def fig04_rate_support(rows):
    s = Svg(980, 520, "Characteristic-rate cluster support")
    s.text(20, 26, "Characteristic-rate cluster：candidate support 與 noise-only support（預先登錄之接受區域）", 15, weight="bold")
    a = Axes(s, 90, 60, 560, 400, (0, 1), (0, 1))
    thr_c, thr_n = float(V["r_support"]), float(V["r_noise"])
    s.add(f'<rect x="{a.X(thr_c):.1f}" y="{a.Y(thr_n):.1f}" width="{a.X(1) - a.X(thr_c):.1f}" '
          f'height="{a.Y(0) - a.Y(thr_n):.1f}" fill="{C_AQUA}" fill-opacity="0.12" stroke="{C_AQUA}" stroke-dasharray="4,3"/>')
    s.text(a.X(thr_c) + 8, a.Y(thr_n) + 18, "接受區域（另需 gap ≥ "
           f"{V['r_gap']}、prominence、FFT 長度穩定）", 11, "start", C_TXT2)
    a.grid_y([0, .2, .4, .6, .8, 1.0], lambda v: f"{v * 100:.0f}%")
    a.frame()
    a.ticks_x([0, .2, .4, .6, .8, 1.0], [f"{v}%" for v in (0, 20, 40, 60, 80, 100)])
    s.text(90 + 280, 500, "candidate unit support", 12, "middle", C_TXT2)
    s.text(36, 260, "noise-only unit support", 12, "middle", C_TXT2, rot=-90)
    a.polyline([(0, 0), (1, 1)], C_GRID, 1, "3,3")
    for r in rows:
        col = C_BLUE if r[0] == "drift_candidate" else C_ORANGE
        a.marker(r[4], r[5], col, filled=(r[1] == "F1_chunk"), r=4, shape="circle")
    legend(s, 690, 80, [("Drift，F1 chunk", C_BLUE, None, True, "circle"),
                        ("Drift，F2 region", C_BLUE, None, False, "circle"),
                        ("Burst，F1 chunk", C_ORANGE, None, True, "circle"),
                        ("Burst，F2 region", C_ORANGE, None, False, "circle")])
    s.text(690, 190, f"cluster 數：{V['n_clusters']}", 12)
    s.text(690, 210, f"最高 candidate support：{V['max_cand_support']}", 12)
    s.text(690, 230, f"接受之 cluster：{V['n_accepted']}", 12)
    out = FIG_OUT / "fig04_characteristic_rate_support.svg"
    s.save(out)
    FIG_SOURCES.append((out.name, "docs/research/real_rf_20261111_review/data/fig04_rate_cluster_support.csv "
                        "← results/iss_symbol_rate_sps_alignment_20261110_122436/symbol_rate_summary.csv", "all 182 clusters plotted"))


def fig05_H(rows):
    s = Svg(980, 500, "Energy coefficient H by AWN layer")
    s.text(20, 26, "Candidate 與 noise-only 之 energy coefficient H（逐層）", 15, weight="bold")
    n = len(rows)
    a = Axes(s, 80, 60, 640, 330, (-0.5, n - 0.5), (0, 0.35))
    a.grid_y([0, .05, .1, .15, .2, .25, .3, .35], lambda v: f"{v:.2f}")
    a.frame()
    a.ticks_x(list(range(n)), [r[0] for r in rows], rot=-35)
    y = a.Y(float(V["H_min"]))
    s.line(80, y, 720, y, C_REF, 1, "4,3")
    s.text(718, y - 5, f"H 門檻 {V['H_min']}", 11, "end", C_TXT2)
    for idx, col, dash, shape in ((1, C_BLUE, None, "circle"), (4, C_ORANGE, "6,4", "square"), (7, C_REF, "2,3", "circle")):
        a.polyline([(i, r[idx]) for i, r in enumerate(rows)], col, 2, dash)
        for i, r in enumerate(rows):
            a.marker(i, r[idx], col, filled=(r[idx + 2] == "present"), shape=shape)
    legend(s, 745, 80, [("Drift（1335／68）", C_BLUE, None, True, "circle"),
                        ("Burst（101／26）", C_ORANGE, "6,4", True, "square"),
                        ("Pooled（1436／94）", C_REF, "2,3", True, "circle")])
    s.text(745, 160, "實心：present", 12)
    s.text(745, 178, f"（H ≥ {V['H_min']} 且 p ≤ {V['p_max']}）", 12, color=C_TXT2)
    s.text(745, 198, "空心：未達 present gate", 12)
    s.text(745, 216, "（H 未低於門檻，p 未達門檻）", 12, color=C_TXT2)
    s.text(745, 240, f"chunk-level permutation，{V['n_perm']} 次", 12, color=C_TXT2)
    out = FIG_OUT / "fig05_candidate_noise_H_by_layer.svg"
    s.save(out)
    FIG_SOURCES.append((out.name, "docs/research/real_rf_20261111_review/data/fig05_separation_H_by_layer.csv "
                        "← results/iss_awn_internal_representation_20261110_140256/candidate_noise_layer_separation.csv", ""))


def fig06_ood(rows):
    s = Svg(1000, 520, "RadioML OOD by AWN layer")
    s.text(20, 26, "Real-RF 相對 RadioML reference 之位置（逐層）", 15, weight="bold")
    n = len(rows)
    labels = [r[0].split("_")[0] for r in rows]
    a = Axes(s, 70, 70, 400, 320, (-0.5, n - 0.5), (0, 1))
    s.text(70, 56, "(a) 至 RadioML centroid 距離超出 held-out p99 之比例", 13, weight="bold")
    a.grid_y([0, .2, .4, .6, .8, 1.0], lambda v: f"{v * 100:.0f}%")
    a.frame()
    a.ticks_x(list(range(n)), labels)
    a.polyline([(i, r[1]) for i, r in enumerate(rows)], C_REF, 1.5, "2,3")
    for k, col, dash, filled, shape in ((2, C_BLUE, None, True, "circle"), (3, C_BLUE, "6,4", False, "circle"),
                                        (4, C_ORANGE, None, True, "square"), (5, C_ORANGE, "6,4", False, "square")):
        a.polyline([(i, r[k]) for i, r in enumerate(rows)], col, 2, dash)
        for i, r in enumerate(rows):
            a.marker(i, r[k], col, filled, r=4, shape=shape)
    legend(s, 80, 440, [("Drift candidate", C_BLUE, None, True, "circle"), ("Drift noise-only", C_BLUE, "6,4", False, "circle")])
    legend(s, 260, 440, [("Burst candidate", C_ORANGE, None, True, "square"), ("Burst noise-only", C_ORANGE, "6,4", False, "square")])
    legend(s, 80, 486, [("RadioML held-out（約 1%）", C_REF, "2,3", False, None)])
    b = Axes(s, 580, 70, 380, 320, (-0.5, n - 0.5), (0.1, 20), ylog=True)
    s.text(560, 56, "(b) 至最近 RadioML cell 距離 ÷ RadioML held-out（log）", 13, weight="bold")
    b.grid_y([0.1, 0.3, 1, 3, 10], lambda v: f"{v:g}×")
    b.frame()
    b.ticks_x(list(range(n)), labels)
    y1 = b.Y(1)
    s.line(580, y1, 960, y1, C_TXT2, 1, "4,3")
    b.polyline([(i, r[6]) for i, r in enumerate(rows)], C_BLUE, 2)
    b.polyline([(i, r[7]) for i, r in enumerate(rows)], C_ORANGE, 2, "6,4")
    for i, r in enumerate(rows):
        b.marker(i, r[6], C_BLUE, True, r=4)
        b.marker(i, r[7], C_ORANGE, False, r=4, shape="square")
    legend(s, 600, 440, [("Pooled candidate", C_BLUE, None, True, "circle"),
                         ("Pooled noise-only", C_ORANGE, "6,4", False, "square")])
    s.text(600, 486, "1× = RadioML held-out 中位數", 12, color=C_TXT2)
    out = FIG_OUT / "fig06_radioml_ood_by_layer.svg"
    s.save(out)
    FIG_SOURCES.append((out.name, "docs/research/real_rf_20261111_review/data/fig06_ood_by_layer.csv "
                        "← results/iss_awn_internal_representation_20261110_140256/radioml_ood_by_layer.csv", ""))


def fig07_pca(rows, ev):
    s = Svg(980, 560, "PCA of L7 pre-classifier embedding")
    s.text(20, 26, "L7 pre-classifier embedding 之 PCA（PCA 僅以 RadioML fit 子集擬合）", 15, weight="bold")
    xs = [float(r["pc1"]) for r in rows]
    ys = [float(r["pc2"]) for r in rows]
    pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    a = Axes(s, 80, 60, 600, 440, pad(min(xs), max(xs)), pad(min(ys), max(ys)))
    lo, hi = a.ylim
    step = 10 ** math.floor(math.log10((hi - lo) / 5))
    step = step * (2 if (hi - lo) / step > 10 else 1)
    t = math.ceil(lo / step) * step
    ticks = []
    while t <= hi:
        ticks.append(t)
        t += step
    a.grid_y(ticks, lambda v: f"{v:g}")
    a.frame()
    lo, hi = a.xlim
    stx = 10 ** math.floor(math.log10((hi - lo) / 5))
    stx = stx * (2 if (hi - lo) / stx > 10 else 1)
    t = math.ceil(lo / stx) * stx
    xt = []
    while t <= hi:
        xt.append(t)
        t += stx
    a.ticks_x(xt)
    s.text(380, 540, f"PC1（RadioML fit 解釋變異 {ev[0] * 100:.1f}%）", 12, "middle", C_TXT2)
    s.text(30, 280, f"PC2（{ev[1] * 100:.1f}%）", 12, "middle", C_TXT2, rot=-90)
    groups = [("radioml_fit", C_REF, 2.0, 0.35), ("radioml_holdout", C_REF, 2.0, 0.35),
              ("candidate", C_BLUE, 2.4, 0.55), ("noise_only", C_ORANGE, 3.0, 0.9)]
    counts = Counter(r["population"] for r in rows)
    for pop, col, rad, op in groups:
        for r in rows:
            if r["population"] == pop:
                s.add(f'<circle cx="{a.X(float(r["pc1"])):.1f}" cy="{a.Y(float(r["pc2"])):.1f}" r="{rad}" '
                      f'fill="{col}" fill-opacity="{op}"/>')
    legend(s, 710, 80, [(f"RadioML fit + held-out（n = {counts['radioml_fit'] + counts['radioml_holdout']}）", C_REF, None, True, "circle"),
                        (f"Real-RF candidate（n = {counts['candidate']}）", C_BLUE, None, True, "circle"),
                        (f"Noise-only（n = {counts['noise_only']}）", C_ORANGE, None, True, "circle")])
    out = FIG_OUT / "fig07_pca_L7_pre_classifier.svg"
    s.save(out)
    FIG_SOURCES.append((out.name, "results/iss_awn_internal_representation_20261110_140256/pca_coordinates.csv "
                        "(layer = L7_pre_classifier, all rows)", "no subsampling"))
    V["pca_n_radioml"] = str(counts["radioml_fit"] + counts["radioml_holdout"])


# ----------------------------------------------------------------------------
# reproducibility table + manifest + render
# ----------------------------------------------------------------------------

def repro(v2, v3, v4, v5):
    m1 = rjson(P1 / "manifest.json")
    rows = [
        ["Phase 1 clean AWN", "`results/meeting_20261110/iss_awn/`",
         "無獨立 validation.json；manifest 內建 gate：status ok、fallback 不允許",
         f"{m1['counts']['awn_inference_records']} 筆（energy-detected {m1['counts']['energy_detected_records']}、fixed-reference {m1['counts']['fixed_reference_records']}）",
         f"{m1['counts']['fallback_records']}", "manifest 記錄 git status（commit `" + m1["git"]["git_commit"][:7] + "`）",
         "N/A（首輪）", f"SHA-256 串流計算 `{m1['capture']['file_sha256_streamed'][:12]}…`；memmap 唯讀"],
    ]
    for name, d, v, n, fb, det in [
        ("Phase 2 四攻擊", P2, v2, f"{V['p2_n_drift']} + {V['p2_n_burst']} segment × 4 攻擊 = {V['p2_calls']} 呼叫",
         str(sum(1 for _ in [])) if False else ("0" if v2["fallback_count_zero"] else "≠0"),
         f"clean parity {v2['clean_parity']['segments_reconstructed']}／{v2['clean_parity']['segments_expected_from_previous_csv']}；deterministic seed {v2['deterministic_seed_strategy']}"),
        ("Phase 3 domain alignment", P3, v3,
         f"candidate {v3['n_real_rf_eligible_segments']}、noise-only {v3['n_noise_only_control_segments']}、RadioML {v3['n_radioml_reference']}",
         "N/A（無攻擊）", f"baseline SHA-256 match {v3['baseline_segments_sha256_match']}；clean pred match {v3['baseline_clean_pred_matches_previous']}"),
        ("Phase 4 characteristic rate", P4, v4,
         f"candidate {v4['n_candidate_segments']}、noise-only {v4['n_noise_only_segments']}；條件 {v4['n_conditions_evaluated']}",
         "N/A（無攻擊）", f"deterministic event selection {v4['deterministic_event_selection']}"),
        ("Phase 5 internal representation", P5, v5,
         f"candidate {v5['n_candidate']}、noise-only {v5['n_noise_only']}、RadioML {v5['n_radioml']}",
         "N/A（無攻擊）", f"hook parity {v5['hook_parity']['full_set_bitwise_equal']}（{v5['hook_parity']['full_set_n']}）；prediction match {v5['real_rf_predictions_match_previous_round']}"),
    ]:
        prot = v.get("protected_paths_unchanged", None)
        if prot is None:
            prot = all(v.get(k, False) for k in ("external_awn_unchanged", "external_adversarial_rf_unchanged",
                                                  "checkpoint_unchanged"))
        raw = v.get("raw_iq_unchanged")
        rows.append([name, f"`{d.relative_to(ROOT)}/`", f"{v['overall']}（failed_checks：{len(v['failed_checks'])}）",
                     n, fb, f"protected paths unchanged：{prot}", det,
                     f"raw_iq_unchanged：{raw}（SHA-256 `{v['raw_iq_sha256_streamed'][:12]}…`）"])
    TABLES["repro"] = md_table(["階段", "結果目錄", "Validation", "樣本數", "fallback", "受保護路徑", "Deterministic parity",
                                "Raw IQ"], rows)
    V["v2"], V["v3"], V["v4"], V["v5"] = v2["overall"], v3["overall"], v4["overall"], v5["overall"]


SCRIPTS = ["experiments/run_iss_real_rf_awn.py", "experiments/build_iss_meeting_report.py",
           "experiments/plot_iss_waterfall.py", "experiments/run_iss_real_rf_four_attacks.py",
           "experiments/diagnose_real_rf_awn_domain_alignment.py", "experiments/diagnose_iss_symbol_rate_sps_alignment.py",
           "experiments/diagnose_awn_internal_representation.py"]


def write_manifest():
    rows = []
    for rel, purpose in USED_SOURCES.items():
        p = ROOT / rel
        rd = "/".join(rel.split("/")[:2]) if rel.startswith("results/") else "N/A"
        if rel.startswith("results/meeting_20261110/iss_awn"):
            rd = "results/meeting_20261110/iss_awn"
        rows.append([rel, rd, purpose, p.stat().st_size, sha256(p)])
    for rel in SCRIPTS:
        p = ROOT / rel
        rows.append([rel, "N/A (tracked script)", "experiment / plotting script that produced the source results",
                     p.stat().st_size, sha256(p)])
    write_csv(HERE / "SOURCE_MANIFEST.csv", ["source_file", "source_result_dir", "purpose", "size_bytes", "sha256"], rows)
    write_csv(DATA_OUT / "figure_sources.csv", ["figure", "source", "note"], FIG_SOURCES)
    # script hashes used in the file index table
    srows = []
    for rel in SCRIPTS:
        srows.append([f"`{rel}`", f"`{sha256(ROOT / rel)[:16]}…`"])
    TABLES["scripts"] = md_table(["Script", "SHA-256（前 16 碼）"], srows)
    drows = []
    for d in [P1, P2, P3, P4, P5]:
        mf = d / "manifest.json"
        vf = d / "validation.json"
        drows.append([f"`{d.relative_to(ROOT)}/`", f"`{sha256(mf)[:16]}…`",
                      f"`{sha256(vf)[:16]}…`" if vf.exists() else "N/A（無 validation.json）"])
    TABLES["resultdirs"] = md_table(["結果目錄", "manifest.json SHA-256（前 16 碼）", "validation.json SHA-256（前 16 碼）"], drows)
    figs = []
    for fname, srcs, note in FIG_SOURCES:
        p = FIG_OUT / fname
        figs.append([f"`docs/research/figures/real_rf_20261111/{fname}`", srcs.split(" ← ")[-1].split(";")[0].strip(),
                     f"`{sha256(p)[:16]}…`"])
    TABLES["figures"] = md_table(["Figure", "主要來源", "SHA-256（前 16 碼）"], figs)


def render():
    tpl = TEMPLATE.read_text(encoding="utf-8")
    missing = []

    def sub(m):
        kind, key = m.group(1), m.group(2)
        src = TABLES if kind == "TABLE" else V
        if key not in src:
            missing.append(m.group(0))
            return m.group(0)
        return src[key]
    out = re.sub(r"\{\{(TABLE|V):([^}]+)\}\}", sub, tpl)
    if missing:
        raise SystemExit(f"unresolved placeholders: {missing}")
    REPORT.write_text(out, encoding="utf-8")


def main():
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    phase1()
    v2 = phase2()
    sr_rows, pp_rows, v3 = phase3()
    rate_rows, v4 = phase4()
    hrows, orows, l7, ev, v5 = phase5()
    fig01_waterfall(None)
    fig02_sample_rate(sr_rows)
    fig03_preprocessing(pp_rows)
    fig04_rate_support(rate_rows)
    fig05_H(hrows)
    fig06_ood(orows)
    repro(v2, v3, v4, v5)
    write_manifest()
    (DATA_OUT / "report_values.json").write_text(json.dumps(V, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (DATA_OUT / "report_tables.md").write_text(
        "\n\n".join(f"<!-- TABLE:{k} -->\n{v}" for k, v in TABLES.items()) + "\n", encoding="utf-8")
    if TEMPLATE.exists():
        render()
    print("tables:", len(TABLES), "values:", len(V), "figures:", len(FIG_SOURCES), "sources:", len(USED_SOURCES))
    print("phase2 summary vs raw mismatches:", V["p2_summary_vs_raw_mismatch"])


if __name__ == "__main__":
    main()
