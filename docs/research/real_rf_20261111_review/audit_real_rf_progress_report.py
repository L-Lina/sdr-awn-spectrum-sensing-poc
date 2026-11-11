#!/usr/bin/env python3
"""Consistency audit for docs/research/REAL_RF_PROGRESS_20261111.md.

Independent of the builder: re-reads the formal source CSV/JSON files and checks the
RENDERED report (not the builder's intermediate values).

Checks
  A. numeric provenance: every numeric token in the report body (outside code spans /
     paths / structural references) must match a value present in a source summary
     file or an independently recomputed quantity, at the printed precision.
  B. cell-level recomputation of the main tables (clean prediction, attack, sample-rate,
     H, OOD) from source rows, compared with the rendered table cells.
  C. sample-count identities across phases.
  D. SOURCE_MANIFEST.csv size + SHA-256 re-verification.
  E. figures: referenced paths exist, SVG parses, data CSV matches source.
  F. wording scans: AI trace terms, banned terms, em dash, and the disallowed term E_TERM
     (report, review directory, figures).
  G. scope scan: lines containing sensitive terms, printed with context for review.

Usage (from the repository root):
    python3 docs/research/real_rf_20261111_review/audit_real_rf_progress_report.py
Exit code 0 only if A-F report zero problems.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = ROOT / "docs/research/REAL_RF_PROGRESS_20261111.md"
FIGDIR = ROOT / "docs/research/figures/real_rf_20261111"
RES = ROOT / "results"
P1 = RES / "meeting_20261110/iss_awn"
P2 = RES / "iss_real_rf_four_attacks_20261110_104429"
P3 = RES / "iss_real_rf_domain_alignment_20261110_112958"
P4 = RES / "iss_symbol_rate_sps_alignment_20261110_122436"
P5 = RES / "iss_awn_internal_representation_20261110_140256"

problems: dict[str, list] = defaultdict(list)


def rcsv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def pct(v, q):
    v = sorted(v)
    h = (len(v) - 1) * q
    lo, hi = math.floor(h), math.ceil(h)
    return v[lo] + (v[hi] - v[lo]) * (h - lo)


NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?%?")


def strip_md(text: str) -> str:
    """Remove fenced code, inline code, image/link targets, html comments, headings anchors."""
    text = re.sub(r"```.*?```", lambda m: m.group(0) if "mermaid" in m.group(0)[:12] else " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "] ", text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    return text


STRUCT_RES = [
    r"Table \d+\.\d+", r"Figure \d+", r"第 \d+(?:\.\d+)? 節", r"Phase \d", r"RQ\d", r"\bL\d\b", r"\bR0\b", r"\bF[12]\b",
    r"^#+ .*$", r"^\d+\. \[.*$", r"^\s*\d+\. ", r"Case [A-D]", r"2026-11-\d\d", r"\d{8}_\d{6}", r"研究線 \(\d\)", r"\(\d\)",
    r"\b(?:L\d)\s*[–至]\s*L\d\b", r"\bL\d+–L\d+\b", r"SNR \{[^}]*\}", r"index \d+\.\.\d+", r"\d+\.\.\d+",
    r"\d+ 類", r"torch \S+", r"torchattacks \S+", r"Raspberry Pi 5", r"EADL1", r"RadioML 2016\.10a", r"2016\.10a",
    r"AM-DSB|AM-SSB|QAM16|QAM64|8PSK|PAM4|QPSK|BPSK|CPFSK|GFSK|WBFM", r"x²|\|x\|²", r"\[1, 2, 128\]", r"1×2×128",
    r"x_adv", r"\[N,1,2,128\]", r"MS/s", r"top-1|top-2", r"lag-1|lag-4", r"float32", r"B ?= ?1", r"p99", r"p95", r"L∞|L2",
    r"4／8／16", r"(?<![\d.])~?1e-10", r"\d+ samples-per-symbol", r"Székely",
]


def report_body_numbers(text: str):
    out = []
    for ln_no, line in enumerate(strip_md(text).splitlines(), 1):
        s = line
        for rx in STRUCT_RES:
            s = re.sub(rx, " ", s, flags=re.M)
        for m in NUM_RE.finditer(s):
            out.append((ln_no, m.group(0), line.strip()[:120]))
    return out


def collect_source_strings(paths):
    """All numeric literals found in source files, normalised to floats."""
    vals = set()
    for p in paths:
        txt = p.read_text(errors="ignore")
        for m in re.finditer(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", txt):
            try:
                vals.add(float(m.group(0)))
            except ValueError:
                pass
    return vals


def matches(token: str, pool_sorted, extra):
    t = token.replace(",", "")
    is_pct = t.endswith("%")
    t = t.rstrip("%")
    x = float(t)
    if "e" in t.lower():
        mant = t.lower().split("e")[0]
        nd = len(mant.split(".")[1]) if "." in mant else 0
        exp = int(t.lower().split("e")[1])
        tol = 0.5 * 10 ** (exp - nd) * 1.0001
    else:
        nd = len(t.split(".")[1]) if "." in t else 0
        tol = 0.5 * 10 ** (-nd) * 1.0001
    cands = [x / 100.0, x] if is_pct else [x]
    for c in cands:
        tt = tol / 100.0 if (is_pct and c == x / 100.0) else tol
        for v in list(extra) + [None]:
            if v is not None and abs(v - c) <= tt:
                return True
        # binary search in pool
        import bisect
        i = bisect.bisect_left(pool_sorted, c - tt)
        if i < len(pool_sorted) and pool_sorted[i] <= c + tt:
            return True
        # absolute-value match for signed tokens (e.g. Δf, Cliff's δ printed with sign)
        i = bisect.bisect_left(pool_sorted, -c - tt)
        if i < len(pool_sorted) and pool_sorted[i] <= -c + tt:
            return True
    return False


def recomputed_extra():
    """Quantities the report derives (not stored verbatim in any source); recomputed here
    independently of the builder."""
    ex = []
    preds = rcsv(P1 / "awn_predictions.csv")
    g = defaultdict(list)
    for r in preds:
        g[(r["scenario"], r["selection_mode"])].append(r)
    classes = ["QAM16", "QAM64", "8PSK", "WBFM", "BPSK", "CPFSK", "AM-DSB", "GFSK", "PAM4", "QPSK", "AM-SSB"]
    for v in g.values():
        c = [float(r["confidence"]) for r in v]
        m = [float(r["confidence_margin"]) for r in v]
        ex += [pct(c, .5), pct(c, .25), pct(c, .75), pct(m, .5)]
        mp = {k: sum(float(r[f"prob_{k}"]) for r in v) / len(v) for k in classes}
        ex += list(mp.values())
        ex.append(sum(mp[k] for k in classes if k not in ("AM-DSB", "8PSK", "QPSK", "BPSK")))
    fr = [r for r in preds if r["selection_mode"] == "fixed_reference"]
    ex.append(sum(r["predicted_modulation"] == "AM-DSB" for r in fr) / len(fr))
    bg = [r for r in preds if r["scenario"].startswith("background") and r["selection_mode"] == "energy_detected"]
    ex.append(len(bg))
    ex.append(sum(r["predicted_modulation"] == r["predicted_modulation_secondary"] for r in preds))
    ex.append(sum(float(r["confidence_secondary"]) >= 0.999999 for r in preds))
    ex += list(Counter(r["predicted_modulation_secondary"] for r in preds).values())
    ex += list(Counter(r["predicted_modulation"] for r in preds).values())
    for m in re.finditer(r"(\d+\.\d+)e6", (ROOT / "experiments/plot_iss_waterfall.py").read_text()):
        ex.append(float(m.group(1)))
    # attack: recompute per group
    ar = rcsv(P2 / "attack_results.csv")
    ga = defaultdict(list)
    for r in ar:
        ga[(r["scenario"], r["attack"])].append(r)
    for v in ga.values():
        for col in ("linf", "l2", "attack_latency_ms", "confidence_delta", "attack_iq_linf_normalized",
                    "attacked_prob_of_clean_pred"):
            x = [float(r[col]) for r in v]
            ex += [pct(x, .5), pct(x, .95), min(x), max(x), max(abs(y) for y in x)]
    ex.append(max(abs(float(r["confidence_delta"])) for r in ar if r["attack"] in ("cw", "ead")))
    # Δf of DDC
    m1 = json.loads((P1 / "manifest.json").read_text())
    for k in ("drift_candidate_hz", "burst_candidate_hz"):
        ex.append(m1["candidate_frequencies"][k] - m1["capture"]["center_frequency_hz"])
        ex.append(m1["candidate_frequencies"][k] / 1e6)
    ex.append(m1["capture"]["center_frequency_hz"] / 1e6)
    ex.append(m1["capture"]["sample_rate_hz"] / 1e6)
    ex.append(m1["cli_args"]["passband_hz"] / 1e3)
    ex.append(m1["cli_args"]["passband_hz"] / 2e3)
    # sample-rate: TV candidate vs noise, rates in kS/s, window ms
    sw = rcsv(P3 / "sample_rate_sweep.csv")
    def row(seg, rate):
        return [r for r in sw if r["segment_set"] == seg and r["scenario"] == "all_candidates"
                and r["policy"] == "radioml-native" and r["sample_rate_hz"] and float(r["sample_rate_hz"]) == rate][0]
    for rate in (1e6, 5e5, 2.5e5, 1.25e5, 62500.0, 31250.0, 15625.0, 7812.5):
        ex += [rate / 1e3, rate / 8e3]
        try:
            e, n = row("eligible", rate), row("noise_only_control", rate)
        except IndexError:
            continue
        ce, cn = json.loads(e["prediction_counts"]), json.loads(n["prediction_counts"])
        keys = set(ce) | set(cn)
        ex.append(0.5 * sum(abs(ce.get(k, 0) / sum(ce.values()) - cn.get(k, 0) / sum(cn.values())) for k in keys))
        ex.append(float(e["window_duration_s"]) * 1e3)
    # feature ratio
    fs = {r["group"]: r for r in rcsv(P3 / "feature_summary.csv")}
    ratio = float(fs["RadioML all SNR18"]["rms_median"]) / float(fs["real_rf drift_candidate @1MS/s"]["rms_median"])
    ex += [ratio, 20 * math.log10(ratio), float(fs["real_rf drift_candidate @1MS/s"]["occupied_bw_90_norm_median"]) * 128]
    # preprocessing top-class shares
    for r in rcsv(P3 / "preprocessing_sweep.csv"):
        c = json.loads(r["prediction_counts"])
        ex.append(max(c.values()) / sum(c.values()))
    # rate: positive-control aggregates and artifact shares
    ac = rcsv(P4 / "artifact_controls.csv")
    posc = [r for r in ac if r["control"] == "estimator_positive_control"]
    ex += [len(posc), sum(float(r["detection_fraction"]) >= 0.5 for r in posc)]
    conds = {(r["modulation_of_synthetic_control"], r["freq_hz"], r["snr_db"]) for r in posc}
    ex.append(len(conds))
    ok = defaultdict(bool)
    for r in posc:
        ok[(r["modulation_of_synthetic_control"], r["freq_hz"], r["snr_db"])] |= float(r["detection_fraction"]) >= 0.5
    ex.append(sum(ok.values()))
    agg = defaultdict(lambda: [0, 0])
    for r in ac:
        if r["control"] == "fft_length_and_artifact_hits":
            k = (r["family"], r["scenario"], r["unit_set"])
            agg[k][0] += int(r["n_strongest_peak_on_known_artifact"] or 0)
            agg[k][1] += int(r["n_units"] or 0)
            for name, n in json.loads(r["artifact_hits"] or "{}").items():
                agg[k + (name,)][0] += n
    for k, (h, t) in agg.items():
        ex += [h, t] + ([h / t] if t else [])
    srs = rcsv(P4 / "symbol_rate_summary.csv")
    cnt = Counter((r["scenario"], r["family"]) for r in srs)
    ex += list(cnt.values()) + [len(srs)]
    for k in ["crit_cross_unit_support", "crit_support_gap", "crit_prominence", "crit_fft_length_stable", "crit_not_artifact"]:
        for key in cnt:
            ex.append(sum(r[k] == "True" for r in srs if (r["scenario"], r["family"]) == key))
    # OOD ratios
    ood = {(r["layer"], r["population"]): r for r in rcsv(P5 / "radioml_ood_by_layer.csv")}
    for (L, pop), r in ood.items():
        hold = float(ood[(L, "radioml_holdout")]["radioml_holdout_dist_to_nearest_cell_median"])
        ex.append(float(r["dist_to_nearest_radioml_cell_centroid_median"]) / hold)
    # PCA explained variance and 1/(n_perm+1)
    m5 = json.loads((P5 / "manifest.json").read_text())
    for L, d in m5["pca"].items():
        ex += d["explained_variance_ratio_pc1_3"]
    ex.append(1 / 200)
    ex += [1436 * 4]
    return ex


SOURCE_SUMMARY_FILES = [
    P1 / "manifest.json", P1 / "scenario_summary.csv", P1 / "chunk_sensing_timeline.csv",
    P2 / "manifest.json", P2 / "validation.json", P2 / "attack_summary.csv", P2 / "clean_control_summary.csv",
    P3 / "manifest.json", P3 / "validation.json", P3 / "feature_summary.csv", P3 / "sample_rate_sweep.csv",
    P3 / "preprocessing_sweep.csv", P3 / "sample_rate_plan.csv", P3 / "prediction_distribution.csv",
    P4 / "manifest.json", P4 / "validation.json", P4 / "symbol_rate_summary.csv", P4 / "artifact_controls.csv",
    P4 / "candidate_noise_separation.csv", P4 / "sps_conditions.csv",
    P5 / "manifest.json", P5 / "validation.json", P5 / "candidate_noise_layer_separation.csv",
    P5 / "radioml_ood_by_layer.csv", P5 / "classifier_transition_summary.csv", P5 / "optional_linear_probe.csv",
    P5 / "representation_summary.csv", P5 / "model_layer_inventory.json",
    ROOT / "experiments/plot_iss_waterfall.py",
]


def audit_numbers(text):
    pool = collect_source_strings(SOURCE_SUMMARY_FILES)
    extra = recomputed_extra()
    pool |= set(extra)
    pool_sorted = sorted(pool)
    toks = report_body_numbers(text)
    unmatched = [(ln, t, ctx) for ln, t, ctx in toks if not matches(t, pool_sorted, [])]
    print(f"[A] numeric tokens checked: {len(toks)}; unmatched: {len(unmatched)}")
    for u in unmatched:
        problems["A_numeric_unmatched"].append(u)


def table_rows(text, header_start):
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("| " + header_start):
            out = []
            for l2 in lines[i + 2:]:
                if not l2.startswith("|"):
                    break
                out.append([c.strip() for c in l2.strip().strip("|").split("|")])
            return out
    problems["B_table_missing"].append(header_start)
    return []


def close(a: str, b: float, nd=None):
    a = a.replace("%", "").replace(",", "")
    try:
        x = float(a)
    except ValueError:
        return False
    if nd is None:
        nd = len(a.split(".")[1].split("e")[0]) if "." in a else 0
    if "e" in a:
        exp = int(a.split("e")[1])
        return abs(x - b) <= 0.5 * 10 ** (exp - nd) * 1.0001
    return abs(x - b) <= 0.5 * 10 ** (-nd) * 1.0001


def audit_tables(text):
    n = 0
    # clean prediction
    preds = rcsv(P1 / "awn_predictions.csv")
    g = defaultdict(list)
    for r in preds:
        g[(r["scenario"], r["selection_mode"])].append(r)
    for row in table_rows(text, "場景 | selection mode | n | clean prediction"):
        v = g[(row[0].strip("`"), row[1])]
        c = [float(r["confidence"]) for r in v]
        dist = Counter(r["predicted_modulation"] for r in v)
        exp_dist = "、".join(f"{k} {x}" for k, x in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0])))
        chk = [int(row[2]) == len(v), row[3] == exp_dist, close(row[4], pct(c, .5))]
        lo, hi = row[5].split("–")
        chk += [close(lo, pct(c, .25)), close(hi, pct(c, .75))]
        n += len(chk)
        if not all(chk):
            problems["B_clean_pred"].append((row, chk))
    # attack
    ar = rcsv(P2 / "attack_results.csv")
    ga = defaultdict(list)
    for r in ar:
        ga[(r["scenario"], r["attack"])].append(r)
    smap = {"Drift candidate": "drift_candidate", "Burst candidate": "burst_candidate"}
    amap = {"FGSM": "fgsm", "PGD": "pgd", "CW": "cw", "EAD（EADL1）": "ead"}
    for row in table_rows(text, "場景 | 攻擊 | n | prediction change"):
        v = ga[(smap[row[0]], amap[row[1]])]
        col = lambda c: [float(r[c]) for r in v]
        nch = sum(r["pred_changed"] == "True" for r in v)
        chk = [int(row[2]) == len(v), row[3].startswith(f"{nch}（"),
               close(row[4], pct(col("linf"), .5)), close(row[5], pct(col("linf"), .95)),
               close(row[6], pct(col("l2"), .5)), close(row[7], pct(col("l2"), .95)),
               close(row[8], pct(col("attack_iq_linf_normalized"), .5)),
               close(row[9], pct(col("confidence_delta"), .5)),
               close(row[10].split("／")[0], min(col("confidence_delta"))),
               close(row[10].split("／")[1], max(col("confidence_delta"))),
               close(row[11], pct(col("attack_latency_ms"), .5)), close(row[12], pct(col("attack_latency_ms"), .95)),
               int(row[13]) == sum(r["fallback_used"] == "True" for r in v),
               int(row[14]) == sum(r["finite"] != "True" or r["status"] != "ok" for r in v)]
        n += len(chk)
        if not all(chk):
            problems["B_attack"].append((row[:2], chk))
    # sample-rate
    sw = rcsv(P3 / "sample_rate_sweep.csv")
    for row in table_rows(text, "取樣率（kS/s）"):
        rate = float(row[0]) * 1e3
        e = [r for r in sw if r["segment_set"] == "eligible" and r["scenario"] == "all_candidates"
             and r["policy"] == "radioml-native" and r["sample_rate_hz"] and float(r["sample_rate_hz"]) == rate][0]
        nn = [r for r in sw if r["segment_set"] == "noise_only_control" and r["scenario"] == "all_candidates"
              and r["policy"] == "radioml-native" and r["sample_rate_hz"] and float(r["sample_rate_hz"]) == rate][0]
        ce, cn = json.loads(e["prediction_counts"]), json.loads(nn["prediction_counts"])
        tvv = 0.5 * sum(abs(ce.get(k, 0) / sum(ce.values()) - cn.get(k, 0) / sum(cn.values())) for k in set(ce) | set(cn))
        chk = [close(row[2], 100 * float(e["frac_AM-DSB"])), close(row[4], 100 * float(nn["frac_AM-DSB"])),
               close(row[6], tvv), close(row[7], float(e["tv_distance_vs_1MSps"])),
               close(row[8], float(e["window_in_region_fraction_median"])),
               row[9].split("／")[0] == e["n_window_fully_in_region"]]
        n += len(chk)
        if not all(chk):
            problems["B_sample_rate"].append((row[0], chk))
    # H
    S = {(r["layer"], r["comparison"]): r for r in rcsv(P5 / "candidate_noise_layer_separation.csv")}
    G = {"present": "present", "near_zero": "未達 present gate（manifest: near_zero）"}
    short = {k.split("_")[0]: k for k, _ in S}
    for row in table_rows(text, "層 | Drift H"):
        L = short[row[0]]
        d, b, p = S[(L, "drift")], S[(L, "burst")], S[(L, "pooled")]
        chk = [close(row[1], float(d["energy_coefficient_H"])), row[2] == d["energy_perm_p"], row[3] == d["mmd_perm_p"],
               row[4] == G[d["separation_status"]], close(row[5], float(b["energy_coefficient_H"])),
               row[6] == b["energy_perm_p"], row[7] == b["mmd_perm_p"], row[8] == G[b["separation_status"]],
               close(row[10], float(p["energy_coefficient_H"]))]
        n += len(chk)
        if not all(chk):
            problems["B_H"].append((row[0], chk))
    # OOD
    O = {(r["layer"], r["population"]): r for r in rcsv(P5 / "radioml_ood_by_layer.csv")}
    for row in table_rows(text, "層 | RadioML held-out 超出 p99"):
        L = short[row[0]]
        chk = [close(row[1], 100 * float(O[(L, "radioml_holdout")]["frac_beyond_radioml_holdout_p99"]))]
        for i, pop in enumerate(["drift_candidate", "drift_noise_only", "burst_candidate", "burst_noise_only"]):
            chk.append(close(row[2 + i], 100 * float(O[(L, pop)]["frac_beyond_radioml_holdout_p99"])))
        hold = float(O[(L, "radioml_holdout")]["radioml_holdout_dist_to_nearest_cell_median"])
        cd = float(O[(L, "pooled_candidate")]["dist_to_nearest_radioml_cell_centroid_median"])
        chk += [close(row[6], cd), close(row[7], hold), close(row[8], cd / hold)]
        n += len(chk)
        if not all(chk):
            problems["B_ood"].append((row[0], chk))
    print(f"[B] table cells recomputed from source rows: {n}; mismatches: "
          f"{sum(len(v) for k, v in problems.items() if k.startswith('B_'))}")


def audit_counts(text):
    m2 = json.loads((P2 / "manifest.json").read_text())
    v2 = json.loads((P2 / "validation.json").read_text())
    v3 = json.loads((P3 / "validation.json").read_text())
    v4 = json.loads((P4 / "validation.json").read_text())
    v5 = json.loads((P5 / "validation.json").read_text())
    m1 = json.loads((P1 / "manifest.json").read_text())
    nd, nb = m2["segment_counts"]["drift_candidate"], m2["segment_counts"]["burst_candidate"]
    ar = rcsv(P2 / "attack_results.csv")
    preds = rcsv(P1 / "awn_predictions.csv")
    ed = [r for r in preds if r["selection_mode"] == "energy_detected" and r["scenario"] in ("drift_candidate", "burst_candidate")]
    ids = [
        ("candidate = drift + burst (Phase 2)", nd + nb, 1436),
        ("Phase 1 energy-detected candidate rows", len(ed), nd + nb),
        ("Phase 2 clean parity reconstructed", v2["clean_parity"]["segments_reconstructed"], nd + nb),
        ("Phase 2 attack rows = 4 x candidates", len(ar), 4 * (nd + nb)),
        ("Phase 3 eligible", v3["n_real_rf_eligible_segments"], nd + nb),
        ("Phase 4 candidate", v4["n_candidate_segments"], nd + nb),
        ("Phase 5 candidate", v5["n_candidate"], nd + nb),
        ("Phase 5 per-scenario drift", v5["per_scenario_counts"]["drift_candidate"]["candidate"], nd),
        ("Phase 5 per-scenario burst", v5["per_scenario_counts"]["burst_candidate"]["candidate"], nb),
        ("noise-only Phase 3 = Phase 4", v3["n_noise_only_control_segments"], v4["n_noise_only_segments"]),
        ("noise-only Phase 4 = Phase 5", v4["n_noise_only_segments"], v5["n_noise_only"]),
        ("noise-only = drift + burst (Phase 5)", v5["n_noise_only"],
         v5["per_scenario_counts"]["drift_candidate"]["noise_only"] + v5["per_scenario_counts"]["burst_candidate"]["noise_only"]),
        ("RadioML Phase 3 = Phase 5", v3["n_radioml_reference"], v5["n_radioml"]),
        ("Phase 1 records", m1["counts"]["awn_inference_records"], len(preds)),
        ("Phase 1 energy + fixed", m1["counts"]["energy_detected_records"] + m1["counts"]["fixed_reference_records"], len(preds)),
    ]
    bad = [i for i in ids if i[1] != i[2]]
    # report must state the same counts
    for needle in [f"{nd + nb}", f"{nd}", f"{nb}", f"{len(ar)}", f"{v5['n_noise_only']}", f"{v5['n_radioml']}", f"{len(preds)}"]:
        if needle not in text:
            bad.append(("report missing count", needle, ""))
    print(f"[C] sample-count identities: {len(ids)}; inconsistencies: {len(bad)}")
    problems["C_counts"] += bad


def audit_manifest():
    rows = rcsv(HERE / "SOURCE_MANIFEST.csv")
    bad = []
    for r in rows:
        p = ROOT / r["source_file"]
        if not p.exists():
            bad.append((r["source_file"], "missing"))
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != r["sha256"] or p.stat().st_size != int(r["size_bytes"]):
            bad.append((r["source_file"], "hash/size mismatch"))
    # cross-check against hashes recorded by the experiments themselves
    m2 = json.loads((P2 / "manifest.json").read_text())
    recorded = {
        "results/meeting_20261110/iss_awn/manifest.json": m2["source_previous_round"]["manifest_sha256"],
        "results/meeting_20261110/iss_awn/awn_predictions.csv": m2["source_previous_round"]["awn_predictions_sha256"],
        "results/meeting_20261110/iss_awn/chunk_sensing_timeline.csv": m2["source_previous_round"]["chunk_sensing_timeline_sha256"],
    }
    m3 = json.loads((P3 / "manifest.json").read_text())
    recorded["results/iss_real_rf_four_attacks_20261110_104429/segment_manifest.csv"] = m3["sources"]["segment_manifest_sha256"]
    m5 = json.loads((P5 / "manifest.json").read_text())
    for name, h in m5["protected_state_before"]["existing_script_sha256"].items():
        recorded[f"experiments/{name}"] = h
    recorded["experiments/diagnose_awn_internal_representation.py"] = m5["script_sha256"]
    man = {r["source_file"]: r["sha256"] for r in rows}
    for k, h in recorded.items():
        if k in man and man[k] != h:
            bad.append((k, "differs from hash recorded by experiment manifest"))
    print(f"[D] SOURCE_MANIFEST entries re-hashed: {len(rows)}; cross-checked with experiment-recorded hashes: "
          f"{sum(1 for k in recorded if k in man)}; mismatches: {len(bad)}")
    problems["D_manifest"] += bad


def audit_figures(text):
    refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    bad = []
    for ref in refs:
        p = (REPORT.parent / ref).resolve()
        if not p.exists():
            bad.append((ref, "missing"))
            continue
        try:
            root = ET.parse(p).getroot()
            if not root.tag.endswith("svg"):
                bad.append((ref, "not svg"))
        except ET.ParseError as e:
            bad.append((ref, f"xml error {e}"))
    fs = rcsv(HERE / "data/figure_sources.csv")
    listed = {r["figure"] for r in fs}
    for ref in refs:
        if Path(ref).name not in listed:
            bad.append((ref, "no source record"))
    # figure data vs source
    sw = rcsv(P3 / "sample_rate_sweep.csv")
    for r in rcsv(HERE / "data/fig02_sample_rate_sweep.csv"):
        e = [x for x in sw if x["segment_set"] == "eligible" and x["scenario"] == "all_candidates"
             and x["policy"] == "radioml-native" and x["sample_rate_hz"] and float(x["sample_rate_hz"]) == float(r["sample_rate_hz"])][0]
        if abs(float(e["frac_AM-DSB"]) - float(r["candidate_frac_AM-DSB"])) > 1e-12:
            bad.append(("fig02", r["sample_rate_hz"]))
    S = {(r["layer"], r["comparison"]): r for r in rcsv(P5 / "candidate_noise_layer_separation.csv")}
    for r in rcsv(HERE / "data/fig05_separation_H_by_layer.csv"):
        if abs(float(S[(r["layer"], "drift")]["energy_coefficient_H"]) - float(r["drift_H"])) > 1e-12 or \
           abs(float(S[(r["layer"], "burst")]["energy_coefficient_H"]) - float(r["burst_H"])) > 1e-12:
            bad.append(("fig05", r["layer"]))
    O = {(r["layer"], r["population"]): r for r in rcsv(P5 / "radioml_ood_by_layer.csv")}
    for r in rcsv(HERE / "data/fig06_ood_by_layer.csv"):
        for pop in ["drift_candidate", "drift_noise_only", "burst_candidate", "burst_noise_only"]:
            if abs(float(O[(r["layer"], pop)]["frac_beyond_radioml_holdout_p99"]) - float(r[pop])) > 1e-12:
                bad.append(("fig06", r["layer"], pop))
    srs = rcsv(P4 / "symbol_rate_summary.csv")
    f4 = rcsv(HERE / "data/fig04_rate_cluster_support.csv")
    if len(f4) != len(srs):
        bad.append(("fig04", "row count"))
    pp = rcsv(HERE / "data/fig03_preprocessing_top_class.csv")
    if len(pp) != 10:
        bad.append(("fig03", "row count"))
    print(f"[E] figures referenced: {len(refs)}; problems: {len(bad)}")
    problems["E_figures"] += bad
    return refs


E_TERM = "evi" + "dence"  # assembled so that this file itself contains no literal occurrence
AI_TERMS = ["Claude", "Anthropic", "OpenAI", "ChatGPT", "AI-generated", "generated by", "Co-authored-by"]
BANNED = ["顯示", "確認", "命中", "掌握", "綜合測試結果", "證明", "證實", "最佳", "優於", "最小擾動",
          "非常", "完美", "大幅提升", "成功證明", "穩健", "顯著改善", "顯著", "我們猜", "感覺", "應該就是"]


def audit_words():
    targets = [REPORT, HERE / "RESULT_DATA_INDEX.md", HERE / "SOURCE_MANIFEST.csv", HERE / "report_template.md"]
    targets += sorted((HERE / "data").glob("*"))
    targets += sorted(FIGDIR.glob("*.svg"))
    targets += [HERE / "build_real_rf_progress_report.py", Path(__file__)]
    counts = Counter()
    for p in targets:
        if not p.exists():
            continue
        txt = p.read_text(errors="ignore")
        if p.suffix == ".svg":
            txt = re.sub(r'href="data:image/png;base64,[^"]*"', "", txt)
        is_self = p.resolve() == Path(__file__).resolve()
        lines = txt.splitlines()
        for i, line in enumerate(lines, 1):
            if is_self and ("AI_TERMS" in line or "BANNED" in line or line.strip().startswith('"')):
                continue
            for t in AI_TERMS:
                if t.lower() in line.lower():
                    counts[("ai", t)] += 1
                    problems["F_ai"].append((p.name, i, t))
            if p.suffix in (".md", ".svg") or p.name.endswith(".csv"):
                for t in BANNED:
                    if t in line:
                        counts[("banned", t)] += 1
                        problems["F_banned"].append((p.name, i, t))
                if "—" in line:
                    counts[("emdash", "—")] += 1
                    problems["F_emdash"].append((p.name, i))
            if E_TERM in line.lower():
                counts[("eterm", E_TERM)] += 1
                problems["F_disallowed_term"].append((p.name, i))
    # new paths
    for p in [HERE, FIGDIR, REPORT] + list(HERE.rglob("*")) + list(FIGDIR.rglob("*")):
        if E_TERM in str(p.relative_to(ROOT)).lower():
            problems["F_disallowed_term"].append(("path", str(p)))
    print(f"[F] files scanned: {len(targets)}; AI-trace: {sum(v for k, v in counts.items() if k[0] == 'ai')}; "
          f"banned: {sum(v for k, v in counts.items() if k[0] == 'banned')}; em dash: "
          f"{sum(v for k, v in counts.items() if k[0] == 'emdash')}; disallowed term (E_TERM): {len(problems['F_disallowed_term'])}")


SCOPE_TERMS = ["ASR", "attack success", "攻擊成功", "accuracy", "true modulation", "真實 modulation", "真實調變",
               "modulation identity", "OTA", "over-the-air", "identification", "身分", "root cause", "對齊", "alignment"]


def audit_scope(text):
    hits = []
    for i, line in enumerate(text.splitlines(), 1):
        for t in SCOPE_TERMS:
            if t in line:
                hits.append((i, t, line.strip()[:160]))
                break
    print(f"[G] scope-sensitive lines for manual review: {len(hits)}")
    out = HERE / "data/audit_scope_lines.txt"
    out.write_text("\n".join(f"L{i} [{t}] {l}" for i, t, l in hits) + "\n", encoding="utf-8")


def main():
    text = REPORT.read_text(encoding="utf-8")
    if "{{" in text:
        problems["render"].append("unresolved placeholder")
    audit_numbers(text)
    audit_tables(text)
    audit_counts(text)
    audit_manifest()
    audit_figures(text)
    audit_words()
    audit_scope(text)
    total = sum(len(v) for v in problems.values())
    lines = [f"{k}: {len(v)}" for k, v in problems.items()]
    print("TOTAL problems:", total)
    for k, v in problems.items():
        for x in v[:60]:
            print("  ", k, x)
    (HERE / "data/audit_result.txt").write_text(
        "TOTAL problems: %d\n" % total + "\n".join(lines) + "\n", encoding="utf-8")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
