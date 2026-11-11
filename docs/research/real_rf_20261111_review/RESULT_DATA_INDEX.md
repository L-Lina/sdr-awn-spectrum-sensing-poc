# REAL_RF_PROGRESS_20261111 報告數值來源對照

本目錄供 `docs/research/REAL_RF_PROGRESS_20261111.md` 之結果查核與重現性檢視。報告之全部表格與正文數值，由 builder 自下列正式結果目錄之 CSV／JSON 讀取並填入模板；本目錄不複製大型原始 CSV 或 NPZ，只記錄來源路徑、大小與 SHA-256。

## 1. 檔案

| 路徑 | 內容 |
|---|---|
| `SOURCE_MANIFEST.csv` | 報告使用之每個來源檔案：`source_file`、`source_result_dir`、`purpose`、`size_bytes`、`sha256`（含 7 個產生來源結果之 experiment script） |
| `build_real_rf_progress_report.py` | Report builder。只讀取 `results/` 與 `experiments/`，寫入 `data/`、`SOURCE_MANIFEST.csv`、`docs/research/figures/real_rf_20261111/` 與報告本身。僅使用 Python 標準函式庫，不執行任何實驗 |
| `report_template.md` | 報告模板。`{{TABLE:name}}` 與 `{{V:key}}` 由 builder 填入 |
| `audit_real_rf_progress_report.py` | Consistency audit，獨立於 builder，直接比對渲染後之報告與來源檔案 |
| `data/report_values.json` | 正文 placeholder 之數值（由 builder 寫出） |
| `data/report_tables.md` | 報告全部表格之渲染結果（由 builder 寫出） |
| `data/t_*.csv`、`data/fig*.csv` | 衍生彙整表與 figure 資料 |
| `data/figure_sources.csv` | 每張 figure 之來源檔案 |
| `data/audit_result.txt`、`data/audit_scope_lines.txt` | 最近一次 audit 之結果與 scope 相關語句清單 |

## 2. 重建與查核

```
python3 docs/research/real_rf_20261111_review/build_real_rf_progress_report.py
python3 docs/research/real_rf_20261111_review/audit_real_rf_progress_report.py
```

兩者均自 repository root 執行。Audit 之 exit code 為 0 時，A 至 F 項之問題數均為 0。

## 3. 報告表格之來源

| 報告位置 | 來源檔案 | 處理 |
|---|---|---|
| Table 2.1 capture | `results/meeting_20261110/iss_awn/manifest.json`（`capture`） | 直接讀取 |
| Table 2.2 訊號處理鏈 | 同上（`signal_chain`、`cli_args`、`env`） | 直接讀取 |
| Table 2.3 偵測 | `results/meeting_20261110/iss_awn/chunk_sensing_timeline.csv`；manifest `scenarios` | 逐秒彙整 |
| Table 3.1、3.2 clean prediction | `results/meeting_20261110/iss_awn/awn_predictions.csv` | 逐列重新計算 percentile、分布、平均 softmax |
| Table 4.1 攻擊 profile | `results/iss_real_rf_four_attacks_20261110_104429/manifest.json`（`attack_profiles`） | 直接讀取 |
| Table 4.2 parity | 同目錄 `validation.json`（`clean_parity`） | 直接讀取 |
| Table 4.3 攻擊結果 | 同目錄 `attack_results.csv` | 逐列重新計算，並與 `attack_summary.csv` 比對 |
| Table 5.1 輸入特徵 | `results/iss_real_rf_domain_alignment_20261110_112958/feature_summary.csv` | 直接讀取 |
| Table 5.2 sample-rate | 同目錄 `sample_rate_sweep.csv`、`sample_rate_plan.csv` | candidate 與 noise-only 間之 TV 由 `prediction_counts` 計算 |
| Table 5.3 preprocessing | 同目錄 `preprocessing_sweep.csv` | 單一最多類別占比由 `prediction_counts` 計算 |
| Table 6.1 artifact | `results/iss_symbol_rate_sps_alignment_20261110_122436/artifact_controls.csv`（`fft_length_and_artifact_hits`） | 跨 estimator 與 FFT 長度加總 |
| Table 6.2 positive control | 同檔（`estimator_positive_control`） | 各 estimator 於 3 個 FFT 長度之最大偵測比例 |
| Table 6.3 rate cluster | 同目錄 `symbol_rate_summary.csv` | 依場景 × family 彙整 |
| Table 6.4 time-scale | 同目錄 `candidate_noise_separation.csv` | 直接讀取 |
| Table 7.1 checkpoints | `results/iss_awn_internal_representation_20261110_140256/manifest.json`（`checkpoints`）、`model_layer_inventory.json`、`representation_summary.csv` | 直接讀取 |
| Table 7.2 hook parity | 同目錄 `validation.json`（`hook_parity`） | 直接讀取 |
| Table 7.3 H | 同目錄 `candidate_noise_layer_separation.csv` | 直接讀取 |
| Table 7.4 OOD | 同目錄 `radioml_ood_by_layer.csv` | 距離比值 = pooled candidate 至最近 cell 距離中位數 ÷ RadioML held-out 對應中位數 |
| Table 7.5 transition | 同目錄 `classifier_transition_summary.csv`、manifest `prediction_level` | 直接讀取 |
| Table 7.6 probe | 同目錄 `optional_linear_probe.csv` | 直接讀取 |
| Table 12.1 reproducibility | 五個結果目錄之 `validation.json`、`manifest.json` | 直接讀取 |
| Table 13.1 至 13.3 | `SOURCE_MANIFEST.csv`、各 `manifest.json`／`validation.json`、figures | 由 builder 計算 SHA-256 |

## 4. Figures 之來源

| Figure | 檔案 | 資料 | 來源 |
|---|---|---|---|
| Figure 1 | `fig01_waterfall_candidate_context.svg` | 既有 PNG 像素（base64 內嵌，未修改） | `results/iss_20261108_initial/waterfall/repeater_event_waterfall_zoom.png`、`aprs_event_waterfall_zoom.png`；軸取自 `experiments/plot_iss_waterfall.py` 常數 |
| Figure 3 | `fig02_sample_rate_prediction_shift.svg` | `data/fig02_sample_rate_sweep.csv` | `sample_rate_sweep.csv` |
| Figure 4 | `fig03_preprocessing_class_concentration.svg` | `data/fig03_preprocessing_top_class.csv` | `preprocessing_sweep.csv` |
| Figure 5 | `fig04_characteristic_rate_support.svg` | `data/fig04_rate_cluster_support.csv` | `symbol_rate_summary.csv`（全部 cluster） |
| Figure 6 | `fig05_candidate_noise_H_by_layer.svg` | `data/fig05_separation_H_by_layer.csv` | `candidate_noise_layer_separation.csv` |
| Figure 7 | `fig06_radioml_ood_by_layer.svg` | `data/fig06_ood_by_layer.csv` | `radioml_ood_by_layer.csv` |

Figure 2 與 Figure 8 為報告內之 Mermaid 流程圖，不含數據。Waterfall PNG 之檔名沿用 2026-11-08 探索性 script 之事件標籤，該標籤不代表來源判定。

Phase 5 之 PCA 座標（`pca_coordinates.csv`）經評估後未列為正式 figure：PCA 僅以 RadioML fit 子集擬合，real-RF 偏離 reference 之方向在二維投影中被壓縮，圖面與距離指標之結果不一致，易造成誤讀（報告第 7.4 節說明）。

## 5. Audit 項目

| 項目 | 內容 |
|---|---|
| A | 報告正文每一個數值 token（排除 code span、路徑、章節與表格編號等結構性編號）須對應來源摘要檔中之數值，或 audit 自行由原始列重新計算之衍生量，並符合列印精度 |
| B | Table 3.1、4.3、5.2、7.3、7.4 之每一格由來源原始列重新計算後與渲染結果比對 |
| C | 跨階段樣本數恆等式（candidate = Drift + Burst、攻擊列數 = 4 × candidate、noise-only = Drift + Burst、各階段 candidate／noise-only／RadioML 數一致） |
| D | `SOURCE_MANIFEST.csv` 每列重新計算大小與 SHA-256，並與各 experiment manifest 自行記錄之來源雜湊交叉比對 |
| E | 報告引用之 figure 路徑存在、SVG 可解析、具來源紀錄，figure 資料與來源 CSV 一致 |
| F | AI trace、禁用詞、em dash 與不使用之英文用詞之掃描（報告、本目錄、figures、新增路徑名稱） |
| G | Scope 相關語句（ASR、accuracy、true modulation、OTA、root cause、alignment 等）列於 `data/audit_scope_lines.txt` 供人工檢視 |

## 6. 不在本目錄範圍內之項目

- 本目錄未修改任何 `results/`、`experiments/`、`external/`、checkpoint 或原始 IQ。
- `docs/research/assets/real_rf_20261111/` 為本報告之前即已存在之未追蹤目錄，本報告未使用、亦未修改其內容。
