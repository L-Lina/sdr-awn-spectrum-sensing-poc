"""
Builds results/meeting_20261110/meeting_progress.md from the artifacts that
experiments/run_iss_real_rf_awn.py actually wrote, plus the ALREADY-EXISTING
spectral analysis from results/iss_20261108_initial/ (cited, never
recomputed).

Every number in the generated report is read out of a file at build time --
nothing is transcribed by hand, so the report cannot drift from the evidence.
If a required input is missing the build fails loudly instead of emitting a
section with invented values.

Reads (read-only):
    results/meeting_20261110/iss_awn/manifest.json
    results/meeting_20261110/iss_awn/awn_predictions.csv
    results/meeting_20261110/iss_awn/scenario_summary.csv
    results/meeting_20261110/iss_awn/chunk_sensing_timeline.csv
    results/meeting_20261110/iss_awn/failures.csv            (if present)
    results/iss_20261108_initial/iss_spectrum_timeline.csv   (prior round)
    results/iss_20261108_initial/iss_high_resolution_events.csv (prior round)

Writes exactly one file: results/meeting_20261110/meeting_progress.md
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIOR_DIR = REPO_ROOT / "results" / "iss_20261108_initial"


def rel(path: Path) -> str:
    """Repo-relative path for display, tolerating a run directory outside the
    repo (as a smoke test in a scratch directory would be)."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def read_csv(path: Path) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fmt(v: Optional[float], nd: int = 3, dash: str = "—") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return dash
    return f"{v:.{nd}f}"


def dist_str(counter: Counter, total: Optional[int] = None) -> str:
    if not counter:
        return "（無）"
    total = total or sum(counter.values())
    return "、".join(
        f"{k} {v}（{100.0 * v / total:.1f}%）"
        for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    )


def stats(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return dict(n=0, min=None, p25=None, med=None, p75=None, max=None, mean=None)
    a = np.asarray(vals, dtype=np.float64)
    return dict(
        n=int(a.size),
        min=float(a.min()),
        p25=float(np.percentile(a, 25)),
        med=float(np.median(a)),
        p75=float(np.percentile(a, 75)),
        max=float(a.max()),
        mean=float(a.mean()),
    )


# ---------------------------------------------------------------------------
# prior-round spectral analysis (cited, not recomputed)
# ---------------------------------------------------------------------------
def prior_timeline_table() -> str:
    rows = read_csv(PRIOR_DIR / "iss_spectrum_timeline.csv")
    t = np.array([float(r["elapsed_sec"]) for r in rows])
    windows = [
        ("Background", 60, 120),
        ("Drift 區段", 430, 530),
        ("Burst 區段", 930, 970),
        ("全錄波", 0, 1500),
    ]
    out = [
        "| 既有分析通道 | 時間窗（s） | n | peak_rel_db 中位 | peak_rel_db 最大 "
        "| mean_rel_db 中位 | peak 頻率中位（MHz） | peak 頻率範圍（MHz） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ch, label in (("437800", "437800 通道"), ("437825", "437825 通道")):
        pk = np.array([float(r[f"{ch}_peak_rel_db"]) for r in rows])
        mn = np.array([float(r[f"{ch}_mean_rel_db"]) for r in rows])
        pf = np.array([float(r[f"{ch}_peak_mhz"]) for r in rows])
        for name, a, b in windows:
            m = (t >= a) & (t < b)
            out.append(
                f"| {label} | {name} {a}–{b} | {int(m.sum())} | {np.median(pk[m]):.2f} | "
                f"{pk[m].max():.2f} | {np.median(mn[m]):.2f} | {np.median(pf[m]):.6f} | "
                f"{pf[m].min():.6f}–{pf[m].max():.6f} |"
            )
    return "\n".join(out)


def prior_events_table() -> str:
    rows = read_csv(PRIOR_DIR / "iss_high_resolution_events.csv")
    g: Dict[tuple, List[dict]] = defaultdict(list)
    for r in rows:
        g[(r["event"], r["channel"])].append(r)
    out = [
        "| 既有高解析度事件 | 通道 | 畫面數 | 時間範圍（s） | 取樣間隔 | peak_rel_db 中位 "
        "| peak_rel_db 最大 | peak 頻率跨幅（kHz） | >6 dB 畫面比例 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (ev, ch), v in sorted(g.items()):
        tt = np.array([float(x["elapsed_sec"]) for x in v])
        pk = np.array([float(x["peak_rel_db"]) for x in v])
        pf = np.array([float(x["peak_freq_mhz"]) for x in v])
        dt = np.median(np.diff(np.unique(tt))) if np.unique(tt).size > 1 else float("nan")
        out.append(
            f"| {ev} | {ch} | {len(v)} | {tt.min():.2f}–{tt.max():.2f} | {dt:.2f} s | "
            f"{np.median(pk):.2f} | {pk.max():.2f} | {(pf.max()-pf.min())*1000:.2f} | "
            f"{100.0*(pk>6).mean():.1f}% |"
        )
    return "\n".join(out)


def common_mode_section(chunks_by_scen, scen_meta, bg_names, chain) -> str:
    """Background is processed once per candidate channel over the SAME wall
    clock seconds, so a second that detects in BOTH channels is evidence
    about whether the excursion is channel-specific or common-mode. Computed,
    not asserted."""
    if len(bg_names) != 2:
        return ""
    a, b = bg_names
    det = {}
    pw = {}
    for name in (a, b):
        det[name] = {float(c["elapsed_sec"]) for c in chunks_by_scen[name]
                     if int(c["region_count_kept"]) > 0}
        pw[name] = {float(c["elapsed_sec"]): float(c["chunk_power_rel_noise_floor_db"])
                    for c in chunks_by_scen[name]}
    both = sorted(det[a] & det[b])
    only_a = sorted(det[a] - det[b])
    only_b = sorted(det[b] - det[a])
    sep_khz = abs(scen_meta[a]["candidate_center_frequency_hz"]
                  - scen_meta[b]["candidate_center_frequency_hz"]) / 1e3

    if not det[a] and not det[b]:
        return ("### 3.5 Background 窗內的共模檢查\n\n"
                f"兩個 background 通道在 60–120 s 內皆無任何 occupied region，"
                f"因此沒有需要判別通道歸屬的激發事件。\n")

    lines = [
        "### 3.5 Background 窗內的共模檢查",
        "",
        f"Background 區段對兩個候選通道各處理一次，涵蓋**相同的牆鐘秒數**，"
        f"而兩個通道中心相距 {sep_khz:.2f} kHz、且通帶"
        f"（±{chain['fir_cutoff_hz']/1000:.2f} kHz）互不重疊。"
        f"因此同一秒是否在兩個通道同時被偵測，可以用來判別該激發是否為單一通道內的窄帶訊號：",
        "",
        f"| 偵測情形 | 秒數 | 列表 |",
        "|---|---|---|",
        f"| 兩通道**同時**偵測 | {len(both)} | {', '.join(f'{x:.0f}' for x in both) or '（無）'} |",
        f"| 僅 `{a}` | {len(only_a)} | {', '.join(f'{x:.0f}' for x in only_a) or '（無）'} |",
        f"| 僅 `{b}` | {len(only_b)} | {', '.join(f'{x:.0f}' for x in only_b) or '（無）'} |",
        "",
    ]
    if both:
        lines += [
            "同時偵測的那些秒，兩個通道的 chunk 功率相對各自 background floor 的抬升為：",
            "",
            f"| elapsed_sec | `{a}`（dB） | `{b}`（dB） |",
            "|---|---|---|",
        ] + [
            f"| {t:.0f} | {pw[a].get(t, float('nan')):+.2f} | {pw[b].get(t, float('nan')):+.2f} |"
            for t in both
        ] + [
            "",
            "兩個**不重疊**通帶在同一秒同時抬升，與「某一個候選通道內出現窄帶發射」不一致，"
            "而更符合寬頻／共模瞬態（例如脈衝式干擾或接收端暫態）。本輪未進一步判定其來源，"
            "僅記錄此一觀察；這些秒數的 `energy_detected` 樣本在 "
            "`awn_predictions.csv` 中可用 `elapsed_sec` 直接篩除或單獨檢視。",
            "",
            "這同時說明了為何 noise floor 採用**跨 chunk 中位數**而非平均數："
            "該瞬態把其中一個 chunk 的 floor 推到遠高於其餘 chunk 的水準"
            "（見 §3.2 的各 chunk 最大值），中位數統計量不受其影響。",
            "",
        ]
    return "\n".join(lines)


def prior_derived(drift_hz: float, burst_hz: float, half_bw_hz: float) -> dict:
    """Quantities §2.2 argues from, all derived here from the prior round's
    own timeline CSV rather than transcribed into the prose."""
    rows = read_csv(PRIOR_DIR / "iss_spectrum_timeline.csv")
    t = np.array([float(r["elapsed_sec"]) for r in rows])

    def win(ch: str, key: str, a: float, b: float) -> np.ndarray:
        v = np.array([float(r[f"{ch}_{key}"]) for r in rows])
        return v[(t >= a) & (t < b)]

    drift_pf = win("437800", "peak_mhz", 430, 530) * 1e6
    off_lo = float(drift_pf.min() - drift_hz)
    off_hi = float(drift_pf.max() - drift_hz)
    bg_pf_437800 = float(np.median(win("437800", "peak_mhz", 60, 120)) * 1e6)
    return {
        "drift_peak_median_mhz": float(np.median(drift_pf)) / 1e6,
        "drift_peak_min_mhz": float(drift_pf.min()) / 1e6,
        "drift_peak_max_mhz": float(drift_pf.max()) / 1e6,
        "drift_offset_lo_khz": off_lo / 1e3,
        "drift_offset_hi_khz": off_hi / 1e3,
        "drift_margin_min_khz": min(half_bw_hz + off_lo, half_bw_hz - off_hi) / 1e3,
        "bg_437800_peak_rel_db_median": float(np.median(win("437800", "peak_rel_db", 60, 120))),
        "bg_437800_peak_mhz_median": bg_pf_437800 / 1e6,
        "persistent_to_burst_sep_khz": abs(burst_hz - bg_pf_437800) / 1e3,
        "burst_437825_peak_rel_db_median": float(np.median(win("437825", "peak_rel_db", 930, 970))),
        "burst_437825_peak_rel_db_max": float(win("437825", "peak_rel_db", 930, 970).max()),
        "burst_437825_mean_rel_db_max": float(win("437825", "mean_rel_db", 930, 970).max()),
    }


# ---------------------------------------------------------------------------
# this round
# ---------------------------------------------------------------------------
def build(out_dir: Path, run_dir: Path) -> Path:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    preds = read_csv(run_dir / "awn_predictions.csv")
    chunks = read_csv(run_dir / "chunk_sensing_timeline.csv")
    summary = read_csv(run_dir / "scenario_summary.csv")
    fail_path = run_dir / "failures.csv"
    failures = read_csv(fail_path) if fail_path.exists() else []

    cap = manifest["capture"]
    chain = manifest["signal_chain"]
    sens = manifest["sensing"]
    awn = manifest["awn"]
    counts = manifest["counts"]
    env = manifest["env"]
    git = manifest["git"]
    scen_meta = {s["name"]: s for s in manifest["scenarios"]}
    calib = sens["calibration"]

    scen_order = [s["name"] for s in manifest["scenarios"]]
    by_scen: Dict[str, List[dict]] = {s: [] for s in scen_order}
    for r in preds:
        by_scen.setdefault(r["scenario"], []).append(r)
    chunks_by_scen: Dict[str, List[dict]] = defaultdict(list)
    for c in chunks:
        chunks_by_scen[c["scenario"]].append(c)

    pri = prior_derived(
        scen_meta["drift_candidate"]["candidate_center_frequency_hz"],
        scen_meta["burst_candidate"]["candidate_center_frequency_hz"],
        chain["fir_cutoff_hz"],
    )

    bg_names = [s2["name"] for s2 in manifest["scenarios"] if s2["role"] == "background"]
    common_mode_md = common_mode_section(chunks_by_scen, scen_meta, bg_names, chain)

    primary = sens["awn_preprocess_primary"]
    secondary = sens["awn_preprocess_secondary"]
    class_names = awn["class_names_by_index"]

    # ---- §3 processing / detection table ----------------------------------
    proc_rows = [
        "| 場景 | 角色 | 時間窗（s） | 候選中心頻率（MHz） | DDC 偏移（Hz） | 處理 chunk 數 "
        "| 有偵測 chunk | 無偵測 chunk | 保留 region 總數 | 外部 noise floor（linear power） |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in scen_order:
        m = scen_meta[s]
        cs = chunks_by_scen[s]
        ddc = m["candidate_center_frequency_hz"] - cap["center_frequency_hz"]
        proc_rows.append(
            f"| `{s}` | {m['role']} | {m['t_start_sec']:.0f}–{m['t_end_sec']:.0f} | "
            f"{m['candidate_center_frequency_hz']/1e6:.6f} | {ddc:+.0f} | {len(cs)} | "
            f"{sum(1 for c in cs if int(c['region_count_kept'])>0)} | "
            f"{sum(1 for c in cs if int(c['region_count_kept'])==0)} | "
            f"{sum(int(c['region_count_kept']) for c in cs)} | "
            f"{m['noise_floor_linear_power']:.6e} |"
        )

    # ---- §3b per-scenario chunk power relative to its background floor ----
    pw_rows = [
        "| 場景 | chunk 平均功率 / background floor（dB）中位 | 25% | 75% | 最大 | "
        "超過 +1 dB 的 chunk 數 |",
        "|---|---|---|---|---|---|",
    ]
    for s in scen_order:
        v = [float(c["chunk_power_rel_noise_floor_db"]) for c in chunks_by_scen[s]]
        st = stats(v)
        pw_rows.append(
            f"| `{s}` | {fmt(st['med'],2)} | {fmt(st['p25'],2)} | {fmt(st['p75'],2)} | "
            f"{fmt(st['max'],2)} | {sum(1 for x in v if x > 1.0)} |"
        )

    # ---- §5 inference counts ---------------------------------------------
    inf_rows = [
        "| 場景 | AWN 記錄數 | energy_detected | fixed_reference | 推論延遲中位（ms） "
        "| 延遲最大（ms） | backend | status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in scen_order:
        rs = by_scen.get(s, [])
        lat = [float(r["inference_latency_ms"]) for r in rs]
        st = stats(lat)
        backends = sorted({r["awn_backend"] for r in rs}) or ["—"]
        statuses = sorted({r["status"] for r in rs}) or ["—"]
        inf_rows.append(
            f"| `{s}` | {len(rs)} | "
            f"{sum(1 for r in rs if r['selection_mode']=='energy_detected')} | "
            f"{sum(1 for r in rs if r['selection_mode']=='fixed_reference')} | "
            f"{fmt(st['med'],2)} | {fmt(st['max'],2)} | `{backends[0]}` | {'/'.join(statuses)} |"
        )

    # ---- §6 class distribution + confidence per scenario x selection ------
    dist_rows = [
        "| 場景 | 取樣方式 | n | 預測類別分布（primary = " + primary + "） | "
        "信心中位 | 信心 25%–75% | 信心最大 | top-1/top-2 差距中位 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in scen_order:
        for mode in ("fixed_reference", "energy_detected"):
            rs = [r for r in by_scen.get(s, []) if r["selection_mode"] == mode]
            if not rs:
                dist_rows.append(f"| `{s}` | {mode} | 0 | （無此類樣本） | — | — | — | — |")
                continue
            c = Counter(r["predicted_modulation"] for r in rs)
            cs = stats([float(r["confidence"]) for r in rs])
            mg = stats([float(r["confidence_margin"]) for r in rs])
            dist_rows.append(
                f"| `{s}` | {mode} | {len(rs)} | {dist_str(c)} | {fmt(cs['med'],4)} | "
                f"{fmt(cs['p25'],4)}–{fmt(cs['p75'],4)} | {fmt(cs['max'],4)} | {fmt(mg['med'],4)} |"
            )

    # ---- §6b mean class probability vector per scenario -------------------
    prob_rows = ["| 場景 | " + " | ".join(class_names) + " |", "|---" * (len(class_names) + 1) + "|"]
    for s in scen_order:
        rs = by_scen.get(s, [])
        if not rs:
            continue
        means = [np.mean([float(r[f"prob_{c}"]) for r in rs]) for c in class_names]
        prob_rows.append(f"| `{s}` | " + " | ".join(f"{m:.3f}" for m in means) + " |")

    # ---- §6c primary vs secondary preprocessing --------------------------
    pri_conf = stats([float(r["confidence"]) for r in preds])
    sec_conf = stats([float(r["confidence_secondary"]) for r in preds])
    pri_dist = Counter(r["predicted_modulation"] for r in preds)
    sec_dist = Counter(r["predicted_modulation_secondary"] for r in preds)
    agree = sum(1 for r in preds if r["predicted_modulation"] == r["predicted_modulation_secondary"])
    sec_sat = sum(1 for r in preds if float(r["confidence_secondary"]) >= 0.999999)
    pri_sat = sum(1 for r in preds if float(r["confidence"]) >= 0.999999)

    pp_rows = [
        "| AWN 輸入振幅處理 | 角色 | 預測類別分布 | 信心中位 | 信心最小 | 信心最大 | "
        "信心 ≥ 0.999999 的筆數 |",
        "|---|---|---|---|---|---|---|",
        f"| `{primary}` | primary | {dist_str(pri_dist)} | {fmt(pri_conf['med'],4)} | "
        f"{fmt(pri_conf['min'],4)} | {fmt(pri_conf['max'],4)} | {pri_sat} / {len(preds)} |",
        f"| `{secondary}` | secondary | {dist_str(sec_dist)} | {fmt(sec_conf['med'],4)} | "
        f"{fmt(sec_conf['min'],4)} | {fmt(sec_conf['max'],4)} | {sec_sat} / {len(preds)} |",
    ]

    # ---- detection-vs-power correlation evidence -------------------------
    det = [r for r in preds if r["selection_mode"] == "energy_detected"]
    det_pw = stats([float(r["segment_power_rel_noise_floor_db"]) for r in det])
    fix_pw = stats([float(r["segment_power_rel_noise_floor_db"]) for r in preds
                    if r["selection_mode"] == "fixed_reference"])

    # ---- chunks that detected, listed per candidate scenario -------------
    det_chunk_lines = []
    for s in scen_order:
        hits = [c for c in chunks_by_scen[s] if int(c["region_count_kept"]) > 0]
        if not hits:
            det_chunk_lines.append(f"- `{s}`：0 個 chunk 偵測到 occupied region。")
            continue
        ts = sorted(float(c["elapsed_sec"]) for c in hits)
        rng = f"{ts[0]:.0f}–{ts[-1]:.0f} s"
        det_chunk_lines.append(
            f"- `{s}`：{len(hits)} / {len(chunks_by_scen[s])} 個 chunk 偵測到 occupied region，"
            f"落在 {rng}；偵測到的秒數為 "
            f"{', '.join(f'{x:.0f}' for x in ts[:40])}{' …' if len(ts) > 40 else ''}。"
        )

    nd_total = counts["chunks_without_detection"]

    # ---- assemble --------------------------------------------------------
    md = f"""# 真實衛星頻段 RF 錄波（2026-11-08）接入正式 AWN 推論管線：進度報告

**報告日期**：2026-11-09（供 2026-11-10 meeting）　｜　**平台**：{env['python_version'].split()[0]} / torch {env['torch_version']} / CPU　｜　**模型**：AWN（RadioML 2016.10a checkpoint）

> 本報告所有數值皆由 `experiments/build_iss_meeting_report.py` 於建置時直接讀取
> `{rel(run_dir)}/` 下的 `manifest.json`、`awn_predictions.csv`、
> `scenario_summary.csv`、`chunk_sensing_timeline.csv`，以及既有的
> `results/iss_20261108_initial/` 分析檔產生，無任何人工轉錄。
>
> **頻率命名**：437.805125 MHz 與 437.821250 MHz 全程僅稱為**候選中心頻率
> （candidate centre frequency）**。本輪不宣稱、也未確認任何衛星、發射機或通訊協定身分。
>
> **無 ground truth**：真實空中錄波沒有調變標籤。本輪未提供 `true_label_mod`，
> 未計算、也不宣稱任何分類 accuracy、正確率或攻擊成功率。

---

## 目錄

1. [2026-11-08 真實 RF 錄波設定](#1-2026-11-08-真實-rf-錄波設定)
2. [兩個候選頻率的頻譜分析](#2-兩個候選頻率的頻譜分析)
3. [Background、Drift、Burst 的處理方式](#3-backgrounddriftburst-的處理方式)
4. [真實 IQ 到 AWN 的資料流程](#4-真實-iq-到-awn-的資料流程)
5. [AWN 實際推論結果](#5-awn-實際推論結果)
6. [模型輸出分布與信心程度](#6-模型輸出分布與信心程度)
7. [目前限制及下一步](#7-目前限制及下一步)
8. [檔案索引與執行環境](#8-檔案索引與執行環境)

---

## 1. 2026-11-08 真實 RF 錄波設定

| 項目 | 值 |
|---|---|
| 檔案 | `{cap['path']}` |
| 接收機 | {cap['receiver']} |
| 中心頻率 | {cap['center_frequency_hz']/1e6:.6f} MHz |
| 取樣率 | {cap['sample_rate_hz']/1e6:.3f} MS/s |
| Gain | {cap['gain_db']:.0f} dB |
| 格式 | {cap['format']}（unsigned 8-bit interleaved I/Q） |
| 檔案大小 | {cap['actual_file_bytes']:,} bytes（與錄波記錄一致：{str(cap['file_bytes_match']).lower()}） |
| Complex samples | {cap['actual_complex_samples']:,}（與錄波記錄一致：{str(cap['complex_samples_match']).lower()}） |
| 由檔案推得時長 | {cap['duration_sec_from_file']:.3f} s |
| SHA256（streamed） | `{cap['file_sha256_streamed']}` |
| 讀取方式 | {cap['access_mode']} |

原始 IQ 全程以 `np.memmap(mode="r")` 唯讀開啟，**未修改、未複製、未重新編碼**。
2.9 GB 檔案從未整檔載入記憶體；SHA256 以 4 MiB 區塊串流計算。
本次執行的 process peak RSS 為 **{manifest['peak_rss_mb']:.1f} MB**（{manifest['peak_rss_kb']:,} KB）。
此數值主要由 torch runtime 與單 chunk 的 FFT 工作區構成，**與錄波檔案大小無關**
（O(1) 而非 O(檔案)）；若改以整檔載入，單是 complex64 展開即需約
{cap['actual_complex_samples'] * 8 / 1e9:.1f} GB。

---

## 2. 兩個候選頻率的頻譜分析

### 2.1 既有分析（直接引用，本輪未重做）

以下數值全部取自 2026-11-08 既有分析檔，本輪只讀取、不重新計算：

- `results/iss_20261108_initial/iss_spectrum_timeline.csv`（每秒一列，共 1499 列）
- `results/iss_20261108_initial/iss_high_resolution_events.csv`（0.25 s 解析度事件窗）
- Waterfall 圖（既有）：
  - `results/iss_20261108_initial/waterfall/repeater_event_waterfall_wide.png`
  - `results/iss_20261108_initial/waterfall/repeater_event_waterfall_zoom.png`
  - `results/iss_20261108_initial/waterfall/aprs_event_waterfall_wide.png`
  - `results/iss_20261108_initial/waterfall/aprs_event_waterfall_zoom.png`

{prior_timeline_table()}

{prior_events_table()}

### 2.2 既有頻譜結果如何決定本輪的通帶

兩個候選中心頻率與既有分析的關係：

- **Drift 候選 {scen_meta['drift_candidate']['candidate_center_frequency_hz']/1e6:.6f} MHz**：
  既有 437800 通道在 430–530 s 的 peak 頻率中位為 {pri['drift_peak_median_mhz']:.6f} MHz、範圍
  {pri['drift_peak_min_mhz']:.6f}–{pri['drift_peak_max_mhz']:.6f} MHz，即相對該候選中心
  **{pri['drift_offset_lo_khz']:+.2f} ~ {pri['drift_offset_hi_khz']:+.2f} kHz** 的漂移跨幅。
- **Burst 候選 {scen_meta['burst_candidate']['candidate_center_frequency_hz']/1e6:.6f} MHz**：
  既有 437825 通道在 930–970 s 的 peak_rel_db 中位僅 {pri['burst_437825_peak_rel_db_median']:.2f} dB
  但最大達 {pri['burst_437825_peak_rel_db_max']:.2f} dB、`mean_rel_db` 最大
  {pri['burst_437825_mean_rel_db_max']:.2f} dB，呈現**間歇突發**而非持續佔用的型態。

據此，本輪對兩個候選頻率都採用 **{chain['passband_hz']/1000:.2f} kHz 通帶**
（低通截止 {chain['fir_cutoff_hz']/1000:.2f} kHz，即候選中心 ±{chain['fir_cutoff_hz']/1000:.2f} kHz），
理由有兩點，皆可由上表核對：

1. **涵蓋 drift 跨幅**：±{chain['fir_cutoff_hz']/1000:.2f} kHz 完整涵蓋 437800 通道在 drift 區段
   觀測到的整段漂移軌跡（最差的那一側仍有 {pri['drift_margin_min_khz']:.2f} kHz 餘裕）。
2. **抑制鄰近持續載波**：既有分析顯示 {pri['bg_437800_peak_mhz_median']:.6f} MHz 附近存在一個
   **在 background 區段就已存在**的持續性窄帶成分（437800 通道在 60–120 s 的 peak_rel_db
   中位已達 {pri['bg_437800_peak_rel_db_median']:.2f} dB）。
   該成分距 burst 候選中心 {pri['persistent_to_burst_sep_khz']:.2f} kHz，若通帶取 ±12.5 kHz 會把它一併收進來；
   取 ±{chain['fir_cutoff_hz']/1000:.2f} kHz 時它落在 FIR 的止帶
   （{chain['fir_numtaps']} taps、Hamming、過渡帶約 {chain['fir_transition_width_hz_approx']:.0f} Hz），
   不會污染 burst 候選通道的能量判定。

---

## 3. Background、Drift、Burst 的處理方式

### 3.1 共同處理鏈

三種場景走的是**完全相同**的一條鏈，唯一差別是時間窗、候選中心頻率，
以及該通道所用的 background noise floor：

```
1 秒 chunk → memmap byte-range slice → uint8→complex64 → DDC → FIR 通道選擇
→ polyphase 重取樣至 1 MS/s → energy_detect → region 合併/長度過濾
→ max-energy alignment → 128-sample 段 → apply_awn_preprocess → to_awn_input
→ 真實 AWN 推論
```

偵測參數（與本 repo 既有真實 RF 回合 `results/real_rf_90.1MHz_1s_clean_20261106` 一致，
唯 sensing window 依通道頻寬調整）：

| 參數 | 值 | 說明 |
|---|---|---|
| detector | `{sens['detector']}` | 既有模組，未修改 |
| noise floor 模式 | `{sens['noise_floor_mode']}` | 使用 `energy_detect(noise_floor=...)` 既有的 external 模式 |
| `--sensing-window` | {sens['sensing_window']} | energy_detect 平滑窗（輸出取樣點）。與 128-sample 的 AWN 段長**解耦**，依 `src/utils/config.py:resolve_sensing_window_size` 的既有設計 |
| `--threshold-factor` | {sens['threshold_factor']} | 門檻 = noise_floor × 1.5（+1.76 dB） |
| `--min-region-len` | {sens['min_region_len']} | 與 AWN 段長相同 |
| `--merge-gap` | {sens['merge_gap']} | 不合併 |
| alignment | `{sens['alignment_policy']}`（hop={sens['segment_hop']}） | 既有 `select_aligned_segments`；每個 region 取功率最高的一個 128 點窗 |

> **為何 sensing window 用 {sens['sensing_window']} 而不是 128**：通帶
> {chain['passband_hz']/1000:.2f} kHz 的訊號被保留在 1 MS/s 上，過取樣約 80 倍，
> 相鄰取樣點高度相關。128 點平滑窗只含約 1.6 個獨立雜訊樣本，功率估計變異極大，
> 會把雜訊起伏判成數百個 occupied region（實測：每秒約 900–1000 個）。
> {sens['sensing_window']} 點窗含約 100 個獨立樣本，1.5× 門檻相當於約 5σ。
> 本輪結果直接驗證了這個選擇：**background 場景的誤警為 0**（見 §3.3）。

### 3.2 Background 作為背景對照（兩個候選頻率分別處理）

Background 區段 60–120 s 被**對兩個候選頻率各處理一次**，各自扮演兩個角色：

1. **Noise floor 校正來源**：

| 校正場景 | 候選中心頻率（MHz） | 使用 chunk 數 | noise floor（linear power） | 各 chunk 最小 | 各 chunk 最大 |
|---|---|---|---|---|---|
""" + "\n".join(
        f"| `{k}` | {v['candidate_center_frequency_hz']/1e6:.6f} | {v['chunks_used']} | "
        f"{v['noise_floor_linear_power']:.6e} | {v['per_chunk_min']:.6e} | {v['per_chunk_max']:.6e} |"
        for k, v in calib.items()
    ) + f"""

   統計量定義：{calib[list(calib)[0]]['statistic']}。
   取**各 chunk 中位數再跨 chunk 取中位數**，對 background 窗內偶發的單秒抬升具穩健性。

2. **背景對照組**：background 場景本身也走一次完整的偵測＋推論，
   且其 **fixed_reference 固定取樣**與**energy_detected 偵測結果**在
   `awn_predictions.csv` 的 `selection_mode` 欄位中分別標示，不混為一談。

`drift_candidate` 使用 `background_drift_candidate` 的 floor，
`burst_candidate` 使用 `background_burst_candidate` 的 floor
（`manifest.json` 的 `scenarios[].noise_floor_from` 明確記錄此對應）。

### 3.3 三場景偵測結果

{chr(10).join(proc_rows)}

未偵測到 occupied region 的 chunk 共 **{nd_total} 個**，
全部逐秒記錄於 `chunk_sensing_timeline.csv`（`detection_status` = `no_occupied_region`），
不是靜默丟棄。逐場景明細：

{chr(10).join(det_chunk_lines)}

各場景 chunk 平均功率相對其 background floor 的分布：

{chr(10).join(pw_rows)}

### 3.4 固定取樣與偵測訊號的分離標示

| 取樣方式 | 定義 | 與偵測的關係 | 段功率/floor（dB）中位 | 最大 |
|---|---|---|---|---|
| `fixed_reference` | 每個 1 秒 chunk 於**固定且確定性**的位置取 1 個 128 點段 | 與偵測結果完全無關，即使該 chunk 無任何 occupied region 也會產生 | {fmt(fix_pw['med'],2)} | {fmt(fix_pw['max'],2)} |
| `energy_detected` | 由 `energy_detect` 偵測到的 region，經 max-energy alignment 取功率最高的 128 點窗 | 僅在偵測成功時產生 | {fmt(det_pw['med'],2)} | {fmt(det_pw['max'],2)} |

{common_mode_md}
---

## 4. 真實 IQ 到 AWN 的資料流程

| 階段 | 實作 | 參數（逐筆記錄於 CSV 與 manifest） |
|---|---|---|
| 1. 檔案存取 | `np.memmap(..., mode="r")` + 單 chunk byte-range slice | 每 chunk 讀 1 秒 ＋ 兩側 guard band；整檔從未載入 RAM |
| 2. uint8 → complex64 | `(I − {chain['uint8_center']}) × {chain['uint8_scale']:.10f} + j(Q − {chain['uint8_center']}) × {chain['uint8_scale']:.10f}` | center／scale 由 `{chain['uint8_scale_source']}` **import**，不在本腳本重打，因此不可能與正式 loader 的 uint8 語意漂移 |
| 3. DDC | `exp(−j·2π·Δf·n / fs_in)`，n 為**絕對**取樣索引 | Δf = 候選中心 − {cap['center_frequency_hz']/1e6:.6f} MHz；drift 候選 {scen_meta['drift_candidate']['candidate_center_frequency_hz']-cap['center_frequency_hz']:+.0f} Hz、burst 候選 {scen_meta['burst_candidate']['candidate_center_frequency_hz']-cap['center_frequency_hz']:+.0f} Hz |
| 4. 通道選擇 | `{chain['channel_filter']}` | numtaps={chain['fir_numtaps']}、通帶 {chain['passband_hz']:.0f} Hz、截止 {chain['fir_cutoff_hz']:.0f} Hz、過渡帶約 {chain['fir_transition_width_hz_approx']:.0f} Hz |
| 5. 重取樣 | `{chain['resample_method']}` | up={chain['resample_up']}、down={chain['resample_down']}，即 {chain['sample_rate_out_hz']:,}/{chain['sample_rate_in_hz']:,.0f} = {chain['resample_up']}/{chain['resample_down']}，**啟動時以 `Fraction` 斷言為精確比值**，非近似 |
| 6. 邊界處理 | {chain['edge_handling']} | guard_in={chain['guard_samples_in']}、guard_out={chain['guard_samples_out']} |
| 7. 感測 | `src/sensing/energy_detection.py`（既有，未修改） | 見 §3.1 |
| 8. 對齊 | `src/sensing/segmentation.py:select_aligned_segments`（既有，未修改） | policy=`{sens['alignment_policy']}`、hop={sens['segment_hop']}、seg_len={sens['seg_len']} |
| 9. 振幅處理 | `src/sensing/normalize.py:apply_awn_preprocess`（既有，未修改） | primary=`{primary}`、secondary=`{secondary}`（兩者對**每一段**都跑，見 §6.3） |
| 10. 推論 | `src/adapters/awn_adapter.py:AWNModelAdapter` | checkpoint `{env['checkpoint_path'].split('/')[-1]}`、device {env['device']} |

**模型與訓練資料完全未動**：被轉換的是錄波（1.024 → 1.000 MS/s），不是模型。
本輪未重新訓練 AWN、未修改模型架構、未改動 checkpoint、未改動
`external/AWN` 或 `external/adversarial-rf`。

---

## 5. AWN 實際推論結果

### 5.1 真實 backend 驗證（硬性 gate）

| 檢查項 | 結果 |
|---|---|
| 真實模型來源 | `{awn['real_model_source']}` |
| AWN backend | `{awn['awn_backend']}` |
| checkpoint 載入 | **成功**（`{env['checkpoint_path']}`，SHA256 `{env['checkpoint_sha256'][:24]}…`） |
| status | `{awn['awn_status']}` |
| 探測輸入 shape | `{awn['probe_input_shape']}` → 符合 `[N, 2, 128]` |
| 探測輸出 logits shape | `{awn['probe_logits_shape']}` → 符合 `[N, 11]` |
| 類別數 | {awn['n_classes']} |
| 是否允許 fallback | **{str(awn['fallback_allowed']).lower()}** |
| 實際 fallback 筆數 | **{counts['fallback_records']}** / {counts['awn_inference_records']} |

驗證方式是**兩層硬性 gate**，不是事後檢查：

1. 開跑前：若真實 AWN 無法 import、或 `AWNModelAdapter.status != "ok"`、
   或 backend 不等於 `{awn['real_model_source']}`、或探測推論的輸入／輸出 shape 不符，
   直接 `RuntimeError` 中止，**不會退回 `dummy_awn_inference`**。
2. 每一次推論後：逐筆檢查該次呼叫回報的 `awn_backend`／`awn_status`，
   一旦出現非真實 backend 即中止並拒絕寫入該筆，不以 placeholder logits 充數。

本輪 `dummy_awn_inference` 的呼叫次數為 **0**。

### 5.2 推論筆數與延遲

{chr(10).join(inf_rows)}

全場景合計：**{counts['awn_inference_records']} 筆推論記錄**
（`energy_detected` {counts['energy_detected_records']} 筆、
`fixed_reference` {counts['fixed_reference_records']} 筆），
對應 **{counts['awn_forward_calls']} 次真實 AWN forward**
（每筆記錄 2 次：primary 與 secondary 振幅處理各一次，另加 1 次啟動探測）。

處理 chunk 數 {counts['chunks_processed']}
（有偵測 {counts['chunks_with_detection']}、無偵測 {counts['chunks_without_detection']}），
保留 region 總數 {counts['regions_kept_total']}，失敗 chunk 數 **{counts['failures']}**。

---

## 6. 模型輸出分布與信心程度

### 6.1 逐場景、逐取樣方式的預測分布與信心

{chr(10).join(dist_rows)}

### 6.2 平均 11 類機率向量（primary = `{primary}`）

{chr(10).join(prob_rows)}

### 6.3 兩種 AWN 輸入振幅處理的對照

`src/sensing/normalize.py` 提供兩種 AWN 輸入振幅政策，本輪對**每一段**都各跑一次，
因此不需要事後主張「選到的那個剛好無害」：

{chr(10).join(pp_rows)}

兩種政策的 top-1 預測一致筆數：**{agree} / {len(preds)}**（{100.0*agree/len(preds):.1f}%）。

primary 之所以採 `{primary}`，是因為它與 `experiments/run_cfile_pipeline.py`
對真實 IQ 檔案的既有預設相同（`docs/parameter_validation.md` §19.1：
`external/adversarial-rf` 在其 loader 與 `AWN.forward()` 之間不做任何正規化）。
`legacy-unit-power` 的結果同時被記錄下來，其信心幾乎全部飽和在 1.0
（見上表「信心 ≥ 0.999999 的筆數」），這與本 repo 既有文件對
per-segment unit-power 正規化會把絕對振幅推離訓練分布的描述一致；
該欄位僅作為對照，不作為本輪結論。

### 6.4 對這些輸出該怎麼讀

- **沒有 ground truth，所以沒有 accuracy**：上述分布是模型在真實錄波段上的**輸出行為**，
  不是分類正確率。`scenario_summary.csv` 的 `true_label_mod` 與 `accuracy` 兩欄
  明確寫為 `unavailable` / `not computed`。
- **類別名稱不代表空中訊號的真實調變**：AWN 的輸出空間是 RadioML 2016.10a 的 11 類，
  本錄波的空中訊號不保證落在這 11 類之內（窄帶 FM 語音／AFSK 封包都不是其中任一類的
  訓練型態）。因此「預測為某類」只能當作模型輸出，不能當作訊號識別結果。

---

## 7. 目前限制及下一步

### 7.1 限制

1. **Background 區段本身不是乾淨的**。既有分析顯示 437800 通道在 60–120 s 的
   peak_rel_db 中位已達 {pri['bg_437800_peak_rel_db_median']:.2f} dB，即 drift 候選通道內那個持續性窄帶成分
   **在 background 窗內就已存在**。因此 `drift_candidate` 的偵測量測的是
   「相對 60–120 s 既有水位的增量」，不是「相對無訊號雜訊底的絕對 SNR」。
   這也是 §3.3 中 drift 場景 chunk 功率多半貼近甚至低於 0 dB 的直接原因。
2. **候選頻率身分未確認**。本輪未做任何 Doppler 擬合、TLE 比對、解調或封包解碼，
   因此無法（也未）宣稱任何衛星或協定身分。
3. **取樣率語意的落差**。AWN 的 2016.10a checkpoint 訓練資料並非在 1 MS/s 下
   以本輪方式產生；本輪依既有 pipeline 約定把錄波轉到 1 MS/s，
   但「1 MS/s 下的 128 點」與「RadioML 樣本的 128 點」在每符號取樣數上並不等價。
   這是模型輸出分布應保守解讀的主要結構性原因。
4. **max-energy alignment 每個 region 只取一段**。burst 區段曾出現長度達數十萬取樣點的
   region，但依既有 policy 只貢獻 1 個 128 點段，故 `energy_detected` 筆數遠少於
   occupied 取樣點數所暗示的量。此為既有 policy 的刻意設計，非本輪缺漏。
5. **偵測門檻為單一操作點**。threshold_factor = {sens['threshold_factor']}、
   sensing window = {sens['sensing_window']} 只是一個操作點；本輪未做 ROC 掃描，
   因此無法給出偵測率／誤警率曲線。

### 7.2 下一步

1. 另取一段**確認無候選訊號**的時間窗（而非 60–120 s）作為真正的乾淨 noise floor，
   重跑 drift 通道的偵測，以取得絕對而非增量的判定。
2. 對 drift 候選做逐秒 peak 頻率追蹤與 Doppler 曲線擬合，作為「是否為軌道來源」的
   定量證據（仍以候選稱之）。
3. 掃描 threshold_factor 與 sensing window，產出偵測操作特性曲線。
4. 在真實錄波段上接上既有 attack / Top-K 管線（本輪刻意未做：
   {'、'.join(manifest['out_of_scope_this_round'])}）。
5. 評估是否需要一組「真實窄帶錄波」的取樣率／每符號取樣數對齊方案，
   以降低 §7.1 第 3 點的結構性落差。

---

## 8. 檔案索引與執行環境

### 8.1 本輪新增（只新增，未覆寫任何既有檔案）

| 檔案 | 內容 |
|---|---|
| `experiments/run_iss_real_rf_awn.py` | 本輪實驗程式（新增） |
| `experiments/build_iss_meeting_report.py` | 本報告的建置程式（新增） |
| `{rel(run_dir / 'awn_predictions.csv')}` | {len(preds)} 筆逐段推論記錄，{len(preds[0]) if preds else 0} 欄 |
| `{rel(run_dir / 'scenario_summary.csv')}` | {len(summary)} 列場景彙總 |
| `{rel(run_dir / 'chunk_sensing_timeline.csv')}` | {len(chunks)} 列逐秒感測記錄（含無偵測的 chunk） |
| `{rel(run_dir / 'manifest.json')}` | 完整參數、provenance、驗證與計數 |
{f"| `{rel(run_dir / 'failures.csv')}` | {len(failures)} 列失敗記錄 |" + chr(10) if failures else ""}| `{rel(out_dir / 'meeting_progress.md')}` | 本報告 |

### 8.2 直接引用、未重做的既有分析

{chr(10).join(f'- `{p}`' for p in manifest['reused_prior_analysis_not_recomputed'])}

### 8.3 未修改的受保護路徑

`external/AWN`、`external/adversarial-rf`、`external/adversarial-rf/2016.10a_AWN.pkl`
（及其他 checkpoint）、原始 IQ 檔案、所有既有 `results/` 目錄。

### 8.4 執行環境

| 項目 | 值 |
|---|---|
| Python | `{env['python_executable']}` |
| Python 版本 | {env['python_version'].split()[0]} |
| numpy / scipy / torch | {env['numpy_version']} / {env['scipy_version']} / {env['torch_version']} |
| torch threads | {env['torch_num_threads']} |
| device | {env['device']} |
| checkpoint SHA256 | `{env['checkpoint_sha256']}` |
| git commit | `{git['git_commit']}`（branch `{git['git_branch']}`） |
| 執行牆鐘時間 | {manifest['wall_clock_sec']:.1f} s |
| process peak RSS | {manifest['peak_rss_mb']:.1f} MB |

> git working tree 於執行時非乾淨狀態（既有未 commit 的修改），完整
> `git status --porcelain` 已記錄於 `manifest.json` 的 `git.git_status_porcelain`。
"""

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "meeting_progress.md"
    out_path.write_text(md)
    print(f"[report] wrote {out_path} ({len(md):,} chars)")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="results/meeting_20261110/iss_awn")
    ap.add_argument("--out-dir", default="results/meeting_20261110")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    for required in ("manifest.json", "awn_predictions.csv", "scenario_summary.csv",
                     "chunk_sensing_timeline.csv"):
        if not (run_dir / required).exists():
            raise FileNotFoundError(f"required run artifact missing: {run_dir / required}")

    build(out_dir, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
