# 真實衛星頻段 RF 之 AWN 對抗攻擊與跨資料域分析進度

**日期**：2026-11-11　｜　**涵蓋期間**：2026-11-08 至 2026-11-11　｜　**模型**：AWN（RadioML 2016.10a checkpoint，未修改）　｜　**資料**：2026-11-08 被動接收之 UHF 衛星頻段錄波（單一錄波）

> **文件性質**：本文件為研究進度與技術結果報告，以實驗結果與可追溯原始資料為依據。所有表格與正文數值由 `docs/research/real_rf_20261111_review/build_real_rf_progress_report.py` 自五個正式結果目錄之 CSV／JSON 重新讀取並計算後填入；來源檔案之路徑、大小與 SHA-256 列於 `docs/research/real_rf_20261111_review/SOURCE_MANIFEST.csv`，報告數值與來源之對應列於 `docs/research/real_rf_20261111_review/RESULT_DATA_INDEX.md`。本輪未重新執行任何正式實驗。
>
> **研究線區隔**：本專案目前有三條研究線：(1) RadioML／synthetic 資料域之對抗攻擊研究；(2) MKLDNN B=1 integration 與 acceleration validation；(3) ISS 頻段／real-RF 研究。本報告主體僅處理第 (3) 條。引用 (1) 之攻擊 profile 時，明確標為既有研究背景，不與本輪 real-RF 結果合併計算。
>
> **標籤狀態**：2026-11-08 錄波沒有可靠之 true modulation label。本報告不計算 classification accuracy、attack accuracy、formal attack success、conditional ASR 或任何以 true label 為基礎之 defense recovery。攻擊結果一律以 `pred_changed = attacked_pred != clean_pred`（prediction change）描述。437.805125 MHz 與 437.821250 MHz 全文僅稱為 candidate centre frequency，本報告不宣稱任何衛星、發射機、協定或調變身分。

---

## 目錄

1. [本階段研究目標](#1-本階段研究目標)
2. [真實 RF 錄波與實驗流程](#2-真實-rf-錄波與實驗流程)
3. [Clean real-RF AWN inference](#3-clean-real-rf-awn-inference)
4. [四攻擊 real-RF 評估](#4-四攻擊-real-rf-評估)
5. [Clean prediction 集中於 AM-DSB 之輸入端分析](#5-clean-prediction-集中於-am-dsb-之輸入端分析)
6. [Characteristic-rate／SPS 診斷](#6-characteristic-ratesps-診斷)
7. [AWN internal representation 與 OOD 診斷](#7-awn-internal-representation-與-ood-診斷)
8. [五階段結果之研究鏈結](#8-五階段結果之研究鏈結)
9. [本輪資料可以支持與不足以支持之結論](#9-本輪資料可以支持與不足以支持之結論)
10. [研究限制](#10-研究限制)
11. [下一步](#11-下一步)
12. [Reproducibility 與 validation](#12-reproducibility-與-validation)
13. [File index 與 provenance](#13-file-index-與-provenance)

---

## 1. 本階段研究目標

### 1.1 由 RadioML／synthetic 資料域轉向 real-RF 之原因

既有研究（研究線 (1)）在 RadioML 2016.10a 與 synthetic TX/RX 資料域中，完成 FGSM、PGD、CW、EAD 之攻擊設定選定、reduced-iteration 評估與防禦評估。這兩個資料域之輸入皆符合 AWN 訓練時之取樣慣例（每 128 samples 含 16 symbols，8 samples-per-symbol），且具有已知之調變標籤。真實接收鏈產生之 IQ 不具備上述兩項條件：取樣率、通道頻寬、振幅尺度與每符號取樣數由接收端設定決定，且被動接收之訊號沒有標籤。

本階段之目的，是在不修改模型、不建立發射端的前提下，將一筆真實衛星頻段錄波接入既有之 sensing → segmentation → AWN → attack 管線，觀察既有結論在真實接收資料上能否沿用，並在無法沿用時，定位問題落在輸入表徵、取樣時間尺度或模型內部 representation 之哪一層。

### 1.2 研究問題

| 編號 | 研究問題 | 對應階段 |
|---|---|---|
| RQ1 | 真實錄波經既有 front-end 與 energy sensing 後，AWN 之 clean prediction 分布為何？與 background／noise-only 對照是否不同？ | Phase 1 |
| RQ2 | 研究中已選定之四種攻擊作用於 real-RF 衍生之 AWN 輸入時，是否產生 prediction change？擾動量與 latency 為何？ | Phase 2 |
| RQ3 | Clean prediction 集中於單一類別之現象，與 real-RF 輸入統計、取樣率、振幅前處理之關係為何？ | Phase 3 |
| RQ4 | Candidate 是否存在可重現且可與 noise-only 區分之 characteristic rate，足以作為 SPS 對齊之依據？ | Phase 4 |
| RQ5 | Candidate 與 noise-only 之差異在 AWN 各層是否仍存在？real-RF 在各層相對 RadioML reference 之位置為何？ | Phase 5 |

### 1.3 研究情境

本研究維持純接收端情境：資料來源為被動接收之空中訊號，研究者不控制發射端、不得知發射內容，也不建立任何發射機。所有攻擊均為 digital-domain 擾動，直接作用於記憶體中之 AWN 輸入張量 `[1, 2, 128]`，不涉及 over-the-air 發射。

### 1.4 五個正式階段

| 階段 | 日期 | 結果目錄 | 主要 script |
|---|---|---|---|
| Phase 1：ISS 頻段 real-RF sensing + clean AWN | 2026-11-09 | `results/meeting_20261110/iss_awn/` | `experiments/run_iss_real_rf_awn.py` |
| Phase 2：四種對抗攻擊 | 2026-11-10 | `results/iss_real_rf_four_attacks_20261110_104429/` | `experiments/run_iss_real_rf_four_attacks.py` |
| Phase 3：domain alignment diagnostic | 2026-11-10 | `results/iss_real_rf_domain_alignment_20261110_112958/` | `experiments/diagnose_real_rf_awn_domain_alignment.py` |
| Phase 4：characteristic-rate／SPS diagnostic | 2026-11-10 | `results/iss_symbol_rate_sps_alignment_20261110_122436/` | `experiments/diagnose_iss_symbol_rate_sps_alignment.py` |
| Phase 5：AWN internal representation／OOD diagnostic | 2026-11-10 | `results/iss_awn_internal_representation_20261110_140256/` | `experiments/diagnose_awn_internal_representation.py` |

---

## 2. 真實 RF 錄波與實驗流程

### 2.1 Capture metadata

**Table 2.1** 2026-11-08 錄波（`results/meeting_20261110/iss_awn/manifest.json` 之 `capture`）。

{{TABLE:capture}}

原始 IQ 於全部五個階段均以唯讀方式開啟；Phase 2 至 Phase 5 各自重新串流計算 SHA-256，數值與 Phase 1 manifest 一致（見第 12 節）。

### 2.2 Drift／Burst candidate 與 background 場景

兩個 candidate 場景之時間窗與 candidate centre frequency 取自 2026-11-08 之既有頻譜分析（`results/iss_20261108_initial/`，本輪未重新計算）。Drift 場景之窄帶成分在時間窗內呈連續頻率漂移；Burst 場景為間歇突發。每個 candidate 通道各自以 60–120 s 之 background 區段校正 external noise floor，background 場景本身亦走完整偵測與推論流程，作為 clean control。

![Figure 1](figures/real_rf_20261111/fig01_waterfall_candidate_context.svg)

**Figure 1.** 2026-11-08 錄波之 waterfall。(a) 390–570 s，涵蓋 Drift 場景時間窗 430–530 s；(b) 870–1020 s，涵蓋 Burst 場景時間窗 930–970 s。白色虛線為 candidate centre frequency，點線為 ±6.25 kHz 通道邊界。影像像素為 `experiments/plot_iss_waterfall.py` 既有輸出（`results/iss_20261108_initial/waterfall/*_zoom.png`），未經修改；頻率軸、時間軸與色階由該 script 之常數（1.024 MS/s、0.25 s 步進、437.78–437.85 MHz、−5 至 25 dB）標示。

由 Figure 1 可觀察到：(a) 中 Drift 窄帶成分之頻率隨時間連續變化，在 430–530 s 內大部分落於 Drift 通道 ±6.25 kHz 之內；同一畫面另有一條在整段時間持續存在、位置固定之窄帶線，位於 Drift candidate centre 右側。依 Phase 1 報告之既有頻譜分析，此持續成分在 background 區段即已存在，因此 Drift 場景之偵測量測的是相對 background 既有水位之增量。(b) 中 Burst 場景呈現數個短暫之突發，集中於 Burst candidate centre 附近。圖中之 Doppler 樣式與突發型態僅作為選取時間窗之依據，本報告不據此推論來源身分。

### 2.3 實驗流程

```mermaid
flowchart LR
    A["Raw IQ<br/>uint8 interleaved<br/>memmap 唯讀"] --> B["uint8 → complex64<br/>DDC 至 candidate centre"]
    B --> C["FIR 通道濾波<br/>12.5 kHz, 2049 taps"]
    C --> D["resample_poly 125/128<br/>1.024 → 1.000 MS/s"]
    D --> E["energy_detect<br/>external noise floor<br/>(background 60–120 s)"]
    E -->|"有 occupied region"| F["max-energy 對齊<br/>每 region 1 個 128-sample 視窗"]
    E -->|"每 chunk 固定位置"| G["fixed_reference 視窗<br/>(clean control)"]
    F --> H["apply_awn_preprocess<br/>radioml-native<br/>to_awn_input 1×2×128"]
    G --> H
    H --> I["AWN clean inference<br/>clean_pred"]
    I -->|"Phase 2：candidate {{V:p1_eligible}} segments"| J["AttackAdapter<br/>FGSM / PGD / CW / EAD<br/>label = clean_pred"]
    J --> K["AWN attacked inference<br/>pred_changed = attacked ≠ clean"]
    I -->|"Phase 3–5"| L["診斷：取樣率、前處理、<br/>characteristic rate、<br/>各層 representation"]
```

**Figure 2.** 實驗流程（依 `experiments/run_iss_real_rf_awn.py`、`experiments/run_iss_real_rf_four_attacks.py` 與 Phase 1／Phase 2 manifest 之 `signal_chain`、`attack_call`）。Phase 3 至 Phase 5 所用之 noise-only control，為 Drift／Burst 場景中 energy detection 未保留任何 region 之 chunk 的 fixed_reference 視窗。

**Table 2.2** 訊號處理鏈與參數。

{{TABLE:signal_chain}}

`radioml-native` 前處理不做任何振幅縮放，與 `external/adversarial-rf` 之 RadioML loader 至 `AWN.forward()` 之間的處理相同（Phase 3 逐樣本核對 RadioML 路徑之輸出與原始陣列 byte-identical）。模型、架構與 checkpoint 於五個階段均未修改，被轉換的僅為錄波之取樣率（{{V:cap_fs_msps}} → {{V:fs_out}} MS/s）。

### 2.4 Sensing 與 segmentation 結果

**Table 2.3** 各場景之偵測結果（`chunk_sensing_timeline.csv` 逐秒彙整；noise floor 取自 Phase 1 manifest）。

{{TABLE:detection}}

全部 {{V:p1_chunks}} 個 chunk 中，{{V:p1_chunks_det}} 個偵測到 occupied region，{{V:p1_chunks_nodet}} 個未偵測到；未偵測之 chunk 逐秒記錄於 timeline，未被丟棄。Drift 與 Burst candidate 合計之 energy-detected segment 為 {{V:p1_eligible}} 個（Drift {{V:reg_drift_candidate}}、Burst {{V:reg_burst_candidate}}），此 {{V:p1_eligible}} 個 segment 為 Phase 2 至 Phase 5 共用之 candidate 樣本集合。

---

## 3. Clean real-RF AWN inference

### 3.1 本步驟回答之問題

Phase 1 回答 RQ1：在不修改模型與前處理預設值之條件下，AWN 對真實錄波衍生之 128-sample 視窗輸出何種 prediction 分布，以及 candidate 場景與 background／fixed-reference 對照是否不同。此步驟同時建立 Phase 2 攻擊所需之 clean prediction（攻擊之 untargeted label）。

### 3.2 推論結果

**Table 3.1** Clean prediction 與 confidence（`awn_predictions.csv`，{{V:p1_records_csv}} 筆，primary policy `radioml-native`）。

{{TABLE:clean_pred}}

**Table 3.2** 平均 softmax 機率（同一 CSV 之 `prob_*` 欄位）。

{{TABLE:clean_softmax}}

### 3.3 結果解讀

1. **集中於單一類別。** Drift 與 Burst candidate 之 {{V:p1_eligible}} 個 energy-detected segment，clean prediction 全部為 AM-DSB（{{V:p1_eligible_amdsb}}／{{V:p1_eligible}}）。Background 場景之 energy-detected segment 亦全部為 AM-DSB（{{V:p1_bg_ed_amdsb}}／{{V:p1_bg_ed_n}}），fixed-reference 視窗之 AM-DSB 比例為 {{V:p1_fixed_amdsb_share}}。
2. **Candidate 與對照之差異主要表現在 confidence 與 softmax probability distribution；top-1 prediction distribution 僅有小幅差異。** Candidate energy-detected segments 全部為 AM-DSB，而 fixed-reference 中仍有少量 8PSK（Drift {{V:p1_dist_drift_candidate_fixed_reference}}；Burst {{V:p1_dist_burst_candidate_fixed_reference}}；Background Drift 通道 {{V:p1_dist_background_drift_candidate_fixed_reference}}；Background Burst 通道 {{V:p1_dist_background_burst_candidate_fixed_reference}}）。Energy-detected 視窗之 confidence 中位數（Drift candidate {{V:p1_confmed_drift_candidate_energy_detected}}）高於 fixed-reference（{{V:p1_confmed_drift_candidate_fixed_reference}}），平均 P(8PSK) 則較低（Table 3.2）。
3. **Confidence 未飽和。** Table 3.2 中 candidate 之平均 P(AM-DSB) 為 {{V:mp_amdsb_drift}}（Drift）與 {{V:mp_amdsb_burst}}（Burst），其餘機率主要分配於 8PSK 與 QPSK。AWN 之輸出為集中但非確定之分布。
4. **Secondary policy 對照。** 同一批 {{V:p1_records}} 筆記錄以 `legacy-unit-power` 推論時，分布為 {{V:p1_dist_secondary}}，與 primary 之 top-1 一致筆數為 {{V:p1_agree}}，confidence ≥ 0.999999 之筆數為 {{V:p1_sec_sat}}。此 policy 之效應於第 5.4 節以 RadioML 對照進一步檢視。
5. **Real backend gate。** 推論共 {{V:p1_forward}} 次 AWN forward（每筆 primary 與 secondary 各一次，另加 1 次啟動探測），failure {{V:p1_fail}} 筆、fallback {{V:p1_fallback}} 筆；manifest 記錄 `fallback_allowed = false`。

由結果可知，在本次測試條件下，AWN 對此錄波之 clean prediction 在 candidate、background 與 fixed-reference 視窗中均高度集中於 AM-DSB：energy-detected segment 全部為 AM-DSB，fixed-reference 視窗中有少量 8PSK；各類視窗之差異主要表現在 confidence 與 softmax probability distribution。此結果不能解讀為訊號之調變類型為 AM-DSB。AM-DSB 為 RadioML 2016.10a 11 類輸出空間中之一類，本錄波之訊號不保證屬於該 11 類之任一類。

---

## 4. 四攻擊 real-RF 評估

### 4.1 設定

Phase 2 不重新進行攻擊挑選。四種攻擊之 profile 取自既有研究背景（RadioML AMC-only 資料域之 reduced-iteration 研究與 Raspberry Pi 5 sweep），於本輪逐項比對一致後沿用。CW 與 EAD（EADL1）屬於以降低擾動為設計目標的攻擊；FGSM 與 PGD 為固定 L∞ 預算之攻擊。

**Table 4.1** 攻擊 profile（Phase 2 `manifest.json`）。

{{TABLE:attack_profiles}}

- `AttackAdapter` 以 production 預設建構，`b1_pgd_bim_mkldnn_off = False`，未使用 legacy backend toggle；B = 1、temperature 1.0、untargeted。
- 攻擊之 label 為 adapter 內部對 min-max 映射後輸入取 argmax 之結果；{{V:p2_calls}} 次呼叫中，此 label 與 clean prediction 一致之次數為 {{V:p2_label_eq}}。
- Seed：base seed {{V:p2_base_seed}}，依 scenario、elapsed second、region index 與 attack profile 以 SHA-256 推導，每次呼叫前執行 `torch.manual_seed`。
- Latency 僅計 `AttackAdapter.apply()`；平台 `{{V:p2_platform}}`、torch {{V:p2_torch}}、torchattacks {{V:p2_ta}}、intra-op threads {{V:p2_threads}}、inter-op threads {{V:p2_interop}}；每個場景 × profile 先執行 1 次不計時 warm-up，未設 thermal gate。
- 受攻擊樣本為 Drift {{V:p2_n_drift}} 與 Burst {{V:p2_n_burst}} 個 energy-detected segment 之全部，選取與 clean prediction、confidence 與攻擊結果無關；background 場景僅作 clean control，未施加攻擊。

Phase 1 未保存 128-sample 訊號，Phase 2 以既有函式自原始 IQ 進行 deterministic reconstruction：

**Table 4.2** 重建 parity。

{{TABLE:parity}}

### 4.2 結果

**Table 4.3** 場景 × 攻擊（由 `attack_results.csv` 之 {{V:p2_calls}} 列逐列重新計算；與 `attack_summary.csv` 之比對差異為 {{V:p2_summary_vs_raw_mismatch}} 項）。L∞ 與 L2 於 `[1, 2, 128]` AWN 輸入（IQ 域）計算；「min-max 空間 L∞」為 adapter 逐段 min-max 映射至 [0, 1] 後之擾動量（`attack_iq_linf_normalized`）；Δconfidence = attacked confidence − clean confidence；percentile 採線性內插。

{{TABLE:attack}}

### 4.3 FGSM／PGD 之非零擾動

FGSM 與 PGD 之 min-max 空間 L∞ 中位數為 0.0300，等於設定之 eps 0.03，擾動預算已完整施加。IQ 域之 L∞ 中位數（Drift {{V:linf_med_drift_fgsm}}）遠小於 eps 之數值，兩者位於不同空間：eps 定義於逐段 min-max 映射後之 [0, 1] 空間，而 `radioml-native` 前處理不做振幅正規化，real-RF 視窗之振幅範圍本身很小（第 5.2 節 RMS 中位數 {{V:rms_drift}}）。

在此擾動下，AWN 之 confidence 下降（Drift FGSM Δconfidence 中位數 {{V:dconf_med_drift_fgsm}}，最小 {{V:dconf_min_drift_fgsm}}），但攻擊後 clean 類別之機率最小值仍為 {{V:pclean_min_drift_fgsm}}（FGSM）與 {{V:pclean_min_drift_pgd}}（PGD），未低於其他類別，因此未觀察到 prediction change。

### 4.4 CW／EAD 之 ~1e-10 residual

CW 與 EAD 之 min-max 空間 L∞ 中位數與最大值均為 0.0000，即在 adapter 之映射空間內 x_adv 與 x 相同。IQ 域中約 1e-10 之 L∞（Drift 中位數 {{V:linf_med_drift_cw}}，最大 {{V:linf_max_drift_cw}}）來自 min-max 映射往返之 float32 數值誤差，不代表施加之擾動。依 torchattacks 3.5.1 之 CW 與 EADL1 實作，只有在候選樣本使 prediction 改變時才更新輸出，否則回傳輸入之副本；本輪全部樣本之 prediction 均未改變，因此輸出均為輸入副本。對應之 Δconfidence 絕對值最大為 {{V:dconf_absmax_cwead}}。

此結果不能寫成「CW／EAD 以極小擾動達成攻擊」，也不能寫成「CW／EAD 對 real-RF 無效」。正確語意為：在目前設定（CW c = 1、steps 15；EAD bss 5、max_iterations 10）下，攻擊之迭代搜尋未找到使 AWN prediction 改變之候選，因此未輸出任何擾動。

### 4.5 結果語意

{{V:p2_calls}} 次攻擊呼叫中 prediction change 為 {{V:p2_changed_total}} 次。在目前設定下未觀察到 AWN prediction change。此結果之適用範圍有三項前提：(1) 受攻擊樣本之 clean prediction 全部為 AM-DSB，觀察僅涵蓋此單一 clean 類別；(2) 第 5 節與第 7 節之結果指出，這些輸入在 AWN 中後層 representation 位於 RadioML reference 分布之外，AWN 在此區域之 decision boundary 未經訓練資料約束；(3) 攻擊 profile 選定於 RadioML 資料域，未針對 real-RF 輸入之振幅尺度重新設定。因此，0 prediction change 不等同於 attack success rate = 0，也不代表 AWN 對此訊號具備抵抗能力。

Latency 方面，在 Raspberry Pi 5 CPU 上，Drift 場景之 attack-generation latency 中位數為 FGSM {{V:lat_med_drift_fgsm}} ms、PGD {{V:lat_med_drift_pgd}} ms、CW {{V:lat_med_drift_cw}} ms、EAD {{V:lat_med_drift_ead}} ms。Burst 場景之 p95 高於 Drift（例如 CW {{V:lat_p95_burst_cw}} ms 對 {{V:lat_p95_drift_cw}} ms），Burst 樣本數僅 {{V:p2_n_burst}}，p95 受少數慢速呼叫影響較大；本輪未設 thermal gate，latency 僅作描述性紀錄。

---

## 5. Clean prediction 集中於 AM-DSB 之輸入端分析

### 5.1 本步驟回答之問題

Phase 1 與 Phase 2 之結果均建立在「全部 candidate 之 clean prediction 為 AM-DSB」之上。Phase 3 回答 RQ3：此集中現象與 real-RF 輸入統計、取樣時間尺度、振幅前處理之關係為何，以及改變輸入端條件後之 prediction 變化，是否可解讀為 domain alignment。樣本為 candidate {{V:p1_eligible}} 個、noise-only control {{V:n_noise}} 個、RadioML 2016.10a reference {{V:n_radioml}} 個（11 類 × SNR {−20, −6, 6, 18} dB × index 0..49）。

### 5.2 Real-RF 與 RadioML 之輸入統計

**Table 5.1** 輸入特徵中位數（`feature_summary.csv`）。

{{TABLE:features}}

- **時間尺度。** 1 MS/s 下 128 samples 對應 128 µs，而通道 cutoff 為 {{V:cutoff_hz}} Hz。Drift candidate 之 DC 功率比中位數為 {{V:dc_drift}}、lag-1 自相關幅值為 {{V:lag1_drift}}、90% 佔用頻寬中位數僅 {{V:obw_bins_drift}} 個 bin（共 128）。在 1 MS/s、128-sample 的觀測尺度下，real-RF 視窗呈現高度相鄰樣本相關、窄頻與低 phase-difference variation 的特性（Drift candidate 相位差 std 中位數 {{V:pds_drift}} rad，RadioML SNR 18 dB 全類別為 {{V:pds_r18}} rad）；本輪資料不足以據此判定實際 symbol-level variation。
- **與 RadioML 之對應。** RadioML SNR 18 dB 全類別之 DC 功率比中位數為 {{V:dc_r18_all}}；RadioML 中 DC 功率比接近 1 之群組為 AM-DSB 與 WBFM（SNR 6 dB 與 18 dB），其 AWN prediction 以 AM-DSB 為主（Phase 3 `prediction_distribution.csv`）。Real-RF 視窗之 DC 功率比落在同一表徵區間。
- **Noise-only 亦具相同性質。** Noise-only（Drift 通道）之 DC 功率比中位數為 {{V:dc_noise_drift}}，lag-1 自相關幅值為 {{V:lag1_noise_drift}}。經 12.5 kHz 通道濾波並以 1 MS/s 取樣之視窗，不論是否含偵測到之訊號，均高度過取樣。
- **振幅尺度。** Real-RF Drift candidate 之 RMS 中位數為 {{V:rms_drift}}，RadioML SNR 18 dB 全類別為 {{V:rms_r18}}，比值 {{V:rms_ratio}} 倍（{{V:rms_ratio_db}} dB）。repo 內無可單獨分離此效應之既有 preprocessing，本輪未自行建立新的 normalization。

### 5.3 Sample-rate sweep

取樣率掃描以 `resample_poly` 對 1 MS/s 通道輸出進一步抽取，納入條件為通道 cutoff 處之 passband droop 與 alias rejection 在預設門檻內；{{V:n_rates}} 個取樣率納入，{{V:excluded_rate}} kS/s 因 Nyquist 低於通道 cutoff（cutoff 處增益 {{V:excluded_gain}} dB）排除。各取樣率使用相同之 source event。

**Table 5.2** Sample-rate sweep（`radioml-native`；candidate = Drift + Burst，noise-only = 94；`sample_rate_sweep.csv`。candidate 與 noise-only 間之 TV distance 由兩者之 `prediction_counts` 計算）。

{{TABLE:sample_rate}}

![Figure 3](figures/real_rf_20261111/fig02_sample_rate_prediction_shift.svg)

**Figure 3.** (a) 各取樣率下 candidate 與 noise-only 之 AM-DSB prediction 比例；(b) 兩者 prediction 分布之 TV distance，虛線為 Phase 3 manifest 之 `substantial_tv_distance` 門檻 {{V:thr_tv}}。資料：`docs/research/real_rf_20261111_review/data/fig02_sample_rate_sweep.csv`（由 `sample_rate_sweep.csv` 產生）。

由 Table 5.2 與 Figure 3 可觀察到：

1. **Prediction distribution 隨取樣率大幅移動。** 取樣率由 125 kS/s 降至 62.5 kS/s 時，candidate 之 AM-DSB 比例由 100.0% 降為 {{V:amdsb_62k}}，至 15.625 kS/s 為 {{V:amdsb_15k}}，其餘全部轉為 8PSK；相對 1 MS/s 之 TV distance 最大為 {{V:tv_e1_max}}。跨全部納入取樣率 prediction 維持不變之 segment 比例為 {{V:stable_across_rates}}。
2. **Noise-only 同步移動。** Noise-only 之 AM-DSB 比例於相同取樣率同步下降（62.5 kS/s 為 {{V:noise_amdsb_62k}}，15.625 kS/s 為 {{V:noise_amdsb_15k}}），相對 1 MS/s 之 TV distance 最大為 {{V:tv_n1_max}}。各取樣率下 candidate 與 noise-only 之 TV distance 介於 {{V:tv_cn_min}} 至 {{V:tv_cn_max}}，均低於門檻 {{V:thr_tv}}。
3. **視窗涵蓋範圍之交互作用。** 取樣率降低時，128-sample 視窗延長並超出偵測 region（15.625 kS/s 時視窗位於 region 內比例中位數 {{V:inregion_15k}}）。只看視窗完全位於 region 內之樣本，AM-DSB 比例同樣隨取樣率下降，因此 prediction 之移動不能單純歸因於視窗納入 region 外之雜訊。

由比較結果可知，取樣率改變的是 AWN 對整體輸入時間尺度之反應，candidate 與 noise-only 一起移動，prediction 並未因此區分候選事件與雜訊。這些 prediction change 不能解讀為 alignment improvement，也不構成 modulation identification；8PSK 之出現同樣只是 AWN 輸出空間中之一類。

### 5.4 Preprocessing sweep

`src/sensing/normalize.py` 僅有兩種 policy：`radioml-native`（production 預設）與 `legacy-unit-power`（每段單位平均功率）。本輪將兩種 policy 同時作用於 real-RF 與 RadioML reference，以區分「policy 對 real-RF 之效應」與「policy 本身之效應」。

**Table 5.3** Preprocessing 比較（1 MS/s；`preprocessing_sweep.csv`）。

{{TABLE:preprocessing}}

![Figure 4](figures/real_rf_20261111/fig03_preprocessing_class_concentration.svg)

**Figure 4.** 兩種 policy 下單一最多類別之占比與出現之類別數。資料：`docs/research/real_rf_20261111_review/data/fig03_preprocessing_top_class.csv`（由 `preprocessing_sweep.csv` 之 `prediction_counts` 產生）。

`legacy-unit-power` 使 real-RF 之 prediction 由 AM-DSB 轉為以 QAM64 為主（兩 policy 間 TV distance 1.000）。然而同一 policy 作用於 RadioML reference 時，原本 11 類皆出現之 SNR 18 dB 樣本亦集中為 {{V:pp_radioml_radioml_reference_18_legacy-unit-power_top}}，4 個 SNR 合併為 {{V:pp_radioml_radioml_reference_all_legacy-unit-power_top}}，且 confidence 中位數均為 1.0000。由結果可知，`legacy-unit-power` 本身即使 AWN 輸出集中於少數類別，其在 real-RF 上造成之分布改變屬於 policy 本身之效應，不能解讀為 domain alignment。

### 5.5 本節小結

在 1 MS/s、`radioml-native` 條件下，real-RF candidate 與 noise-only 之輸入同樣呈現高度過取樣、DC 主導之表徵，RadioML 中具相同表徵之群組亦被預測為 AM-DSB；改變取樣率可使 prediction 大幅移動，但 noise-only 同步移動；改變振幅 policy 亦可使 prediction 改變，但該 policy 在 RadioML 上同樣造成類別集中。本輪資料支持「AM-DSB 集中與輸入之時間尺度表徵相關，且 AWN 輸出未區分 candidate 與 noise-only」，本輪資料不足以支持「任一輸入端調整已完成 domain alignment」。

---

## 6. Characteristic-rate／SPS 診斷

### 6.1 實驗動機

第 5 節之取樣率掃描屬於任意取樣率之比較。AWN 訓練慣例為 8 samples-per-symbol，若要建立與訓練慣例一致之 4／8／16 SPS 條件，需先估計 candidate 之 symbol rate。若直接依 prediction 移動之取樣率挑選條件，將以模型輸出反推輸入設定，形成循環論證。因此 Phase 4 先檢查 candidate 是否存在可重現、且可與 noise-only 區分之 characteristic rate，再決定是否建立 SPS 條件。

### 6.2 Estimator 與預先登錄之規則

Phase 4 manifest 之 `existing_estimator_search` 以 symbol rate、baud、clock／timing recovery、cyclostationary、Gardner、Mueller and Muller 等 11 個關鍵字搜尋 repo，結果為 `no existing symbol-rate estimator found`；最接近之既有程式均假設已知 sps 或僅估計 CFO。因此本輪新增獨立之 diagnostic script，未寫入 production module。

- **Observable**：power envelope |x|²（env）、phase difference（pdiff）、去均值後平方之 phase difference（pdiff2）、phase difference 一階差分之絕對值（dpdiff，頻率轉換偵測）；x² 譜僅作 diagnostic，不納入判定。
- **F1（chunk 層級）**：整個 1 秒 chunk，降取樣至 31.25 kS/s，Welch nperseg 2048／4096／8192。Candidate unit 為有偵測 region 之 chunk，noise-only unit 為無偵測 region 之 chunk。
- **F2（region 層級）**：長度 ≥ 8192 samples 之偵測 region，1 MS/s，Welch nperseg 4096／8192；noise-only 對照為等長之 noise-only chunk 片段。
- **搜尋範圍**：{{V:search_lo}}–{{V:search_hi}} Hz。
- **接受條件（分析前寫入 manifest）**：candidate support ≥ {{V:r_support}}、noise-only support ≤ {{V:r_noise}}、support gap ≥ {{V:r_gap}}、median peak-to-background ≥ {{V:r_ptb}} dB、至少 {{V:r_units}} 個 unit，且至少 2 個 FFT 長度成立，並排除已知處理頻率。
- **開發揭露**：pdiff2、dpdiff 與合成 positive control 係依合成訊號之試跑結果加入（合成 BPSK 之線性 pdiff 譜無離散 rate 譜線；低速率 MSK 無法以 env／pdiff／pdiff2 偵測）；manifest 記錄門檻未在檢視 real-RF 結果後調整。

### 6.3 Artifact controls

已知處理頻率附近之峰值一律判為無效：{{V:known_freqs}}。全部頻譜均於單一 1 秒 chunk 內計算，1 Hz 之 chunk 邊界週期低於 {{V:search_lo}} Hz 之搜尋下限。

**Table 6.1** 最強峰值落在已知處理頻率之比例（`artifact_controls.csv`，`fft_length_and_artifact_hits` 列彙整）。

{{TABLE:artifact}}

Drift 場景之 F1 中，最強峰值主要落在 125/128 重取樣週期對應之 8000 Hz，candidate 與 noise-only 之比例相近；F2 則以 DC 為主。這些峰值來自處理鏈或接收環境，若未排除，會被誤認為 candidate 之 characteristic rate。

### 6.4 Positive controls

**Table 6.2** 合成訊號之偵測比例（通過相同之 6.25 kHz 通道濾波、F1 降取樣與峰值有效性規則；每組 {{V:posctrl_real}} 次實現；表中為各 estimator 於 3 個 FFT 長度中之最高偵測比例；`artifact_controls.csv`）。

{{TABLE:posctrl}}

Estimator × 條件 × FFT 長度共 {{V:posctrl_combo_n}} 個組合中，偵測比例 ≥ 50% 者 {{V:posctrl_combo_ok}} 個；以合成條件計，{{V:posctrl_cond_n}} 個條件中 {{V:posctrl_cond_ok}} 個至少有一個 estimator 可偵測。RRC BPSK 於 1200–9600 Hz 全部可偵測；MSK 於 1200 與 2400 Hz（兩種 SNR）及 4800 Hz／5 dB 之條件，四個 estimator 均無法偵測。

### 6.5 結果

**Table 6.3** Characteristic-rate cluster 摘要（`symbol_rate_summary.csv`；各欄「符合」為該 family 中符合該條件之 cluster 數）。

{{TABLE:rate_summary}}

![Figure 5](figures/real_rf_20261111/fig04_characteristic_rate_support.svg)

**Figure 5.** 全部 {{V:n_clusters}} 個 rate cluster 之 candidate unit support 與 noise-only unit support。綠色區域為預先登錄之 support 條件（candidate ≥ {{V:r_support}}、noise-only ≤ {{V:r_noise}}），另需滿足 gap、prominence 與 FFT 長度穩定。資料：`docs/research/real_rf_20261111_review/data/fig04_rate_cluster_support.csv`（由 `symbol_rate_summary.csv` 產生）。

- {{V:n_clusters}} 個 cluster 中，candidate support 最高為 {{V:max_cand_support}}，最大 support gap 為 {{V:max_gap}}，無任何 cluster 符合 cross-unit support、support gap 或 FFT 長度穩定條件；接受之 cluster 為 {{V:n_accepted}} 個。
- Drift／Burst 之最終 `symbol_rate_status`：Drift **{{V:status_drift}}**，Burst **{{V:status_burst}}**（Phase 4 `validation.json`）。
- Figure 5 中，F2 region family 之點大多沿對角線分布，candidate 與 noise-only 之 support 接近；F1 chunk family 之 Burst 點有 candidate 高於 noise-only 之情形，但 support 均不超過 {{V:max_burst_f1_support}}。

`unresolved` 之語意需與 positive control 一起解讀：對於 positive control 可偵測之條件類型（RRC BPSK、較高速率之 MSK），candidate 未出現跨 chunk 穩定之週期性；對於 positive control 亦無法偵測之條件類型（低速率 MSK／CPFSK 類），本輪結果不能排除其存在。

### 6.6 未建立 4／8／16 SPS 條件之理由

兩個場景之 characteristic rate 均為 unresolved，因此 Phase 4 未建立 4／8／16 SPS 對齊條件，也不宣稱已完成 SPS alignment。若在 rate 未知之情況下仍指定 4／8／16 SPS，所得之取樣率實際上仍為任意取樣率，與第 5 節之掃描沒有本質差異，且會被誤讀為 symbol-aligned 結果。

作為替代，Phase 4 沿用第 5 節中 prediction 有變化之三個取樣率，進行 time-scale sensitivity analysis（不屬於 symbol-aligned experiment），以預先登錄之規則（TV 相對 1 MS/s 增量 ≥ {{V:sep_rule_tv}}、JS divergence 增加、未集中於單一類別、representation 特徵 |Cliff's δ| ≥ {{V:sep_rule_delta}}）判定 candidate／noise separation 是否增加。

**Table 6.4** Time-scale sensitivity（`candidate_noise_separation.csv`）。

{{TABLE:timescale}}

{{V:n_conditions}} 個條件中，符合 improved candidate／noise separation 者為 {{V:n_improved}} 個。值得注意的是，1 MS/s baseline 時 candidate 與 noise-only 之輸入統計已有差異（lag-1 自相關、佔用頻寬、相位差 std 之 |Cliff's δ| 均 ≥ {{V:sep_rule_delta}}），但 prediction TV 僅 {{V:ptv_pooled3}}；降低取樣率後 Cliff's δ 在 Drift 場景進一步增加，prediction TV 仍未超過門檻。輸入統計之差異未反映在 AWN prediction 上，此觀察為第 7 節之出發點。

---

## 7. AWN internal representation 與 OOD 診斷

### 7.0 本步驟回答之問題

第 5、6 節之結果指出：candidate 與 noise-only 之輸入統計有差異，但 AWN prediction 幾乎相同。Phase 5 回答 RQ5：此差異在 AWN 內部於何處仍存在、於何處不再反映於輸出；以及 real-RF 在各層相對 RadioML reference 之位置。本步驟只讀取固定 checkpoint 之中間層輸出，未執行攻擊、防禦、retraining 或任何模型修改。樣本為 candidate {{V:p1_eligible}}、noise-only {{V:n_noise}}（與 Phase 3、Phase 4 相同，segment SHA-256 全數一致）、RadioML {{V:n_radioml}}（index 0..24 作 fit，25..49 作 held-out 校準），全部使用 `radioml-native`。

### 7.1 Layer checkpoints

**Table 7.1** Checkpoint 定義（Phase 5 `manifest.json` 之 `checkpoints` 與 `model_layer_inventory.json` 之 probe shape；compact 維度取自 `representation_summary.csv`）。

{{TABLE:layers}}

時間軸層（L1–L4）之 compact representation 為每個 channel 在時間軸上之平均與標準差；此摘要與類別無關，所有樣本一致，但會損失時間結構。R0 為輸入端之手工特徵參考，不屬於 AWN 層。

### 7.2 Hook parity

**Table 7.2** Hook 對 inference 之影響（Phase 5 `validation.json` 之 `hook_parity`）。

{{TABLE:hook_parity}}

Phase 5 以兩次推論比對：第一次為不含 hook 之 `AWNModelAdapter.infer`，第二次為同一模型掛上 hook。{{V:hook_full_n}} 個樣本之 logits 逐位元相同，prediction 全部相同，每次 forward 之 hook 呼叫數皆為 1，推論後 hook 均已移除、模型 state 未改變。因此第 7.3 至 7.6 節之 representation 均來自與正式推論相同之計算路徑。

### 7.3 Candidate 與 noise-only 之分離

**方法。** 分離度以 energy coefficient H（Székely–Rizzo；0 表示兩分布相同，與尺度無關）於各層 compact representation 上計算，標準化僅使用 candidate 與 noise-only 合併之平均與標準差。統計檢定以 chunk 層級之 group permutation（{{V:n_perm}} 次）估計；在此設定下 p 值之最小可解析值為 {{V:p_floor}}。預先登錄之判定：H ≥ {{V:H_min}} 且 p ≤ {{V:p_max}} 記為 present。另列 MMD（RBF kernel）之 permutation p 作為第二指標。Drift 之 candidate／noise-only chunk 數為 {{V:n_chunks_drift_c}}／{{V:n_chunks_drift_n}}，Burst 為 {{V:n_chunks_burst_c}}／{{V:n_chunks_burst_n}}。

**Table 7.3** 各層分離度（`candidate_noise_layer_separation.csv`）。

{{TABLE:H}}

![Figure 6](figures/real_rf_20261111/fig05_candidate_noise_H_by_layer.svg)

**Figure 6.** Candidate 與 noise-only 之 energy coefficient H。實心標記為 present，空心為未達 present gate（H 未低於門檻，但 energy permutation p 未達 ≤ {{V:p_max}}）。資料：`docs/research/real_rf_20261111_review/data/fig05_separation_H_by_layer.csv`（由 `candidate_noise_layer_separation.csv` 產生）。

**結果解讀。**

1. **差異貫穿整個網路。** Drift 場景 L0 至 L8 全部 present；H 由 L0 之 {{V:H_drift_L0}} 上升至 L5 之 {{V:H_drift_L5}}，L7 pre-classifier 為 {{V:H_drift_L7}}，L8 logits 為 {{V:H_drift_L8}}。依預先登錄之規則（≤ 0.5 × early／mid 峰值），L7 與 L8 均未出現明顯下降。
2. **L0 之 H 最低。** 原始 IQ 層（L0）之 H 低於 R0 手工特徵與 L1 之後各層。此結果與原始 IQ 逐點表示對相位與時間位移敏感之性質一致；candidate 與 noise-only 之差異在 L1 卷積層之後 H 明顯提高。本輪未單獨檢驗此原因。
3. **Burst 場景之 p 值。** Burst 之 L6、L7、L8 energy permutation p 為 {{V:Hp_burst_L6}}、{{V:Hp_burst_L7}}、{{V:Hp_burst_L8}}，未達預先設定之 p ≤ {{V:p_max}} 門檻，因此 Table 7.3 標為「未達 present gate」（manifest 原始標籤為 `near_zero`，其規則為 H < 0.02 或 p > 0.05 之任一成立，此處係由 p 值觸發，並非 H 接近零）。Burst L6–L8 的 H（{{V:H_burst_L6}}、{{V:H_burst_L7}}、{{V:H_burst_L8}}）與前層同量級，但在僅 {{V:n_chunks_burst_c}} 個 candidate chunks、{{V:n_chunks_burst_n}} 個 noise-only chunks 的條件下，energy permutation p-value 未達預先設定門檻，因此不能解讀為 separation 接近零或不存在；同層之 MMD permutation p 均為 {{V:mmdp_burst_L6_L8}}。Chunk 層級 permutation 在此樣本數下之檢定力有限；chunk 半分之 H（Table 7.3）在兩半之間差異大，亦反映小樣本之不穩定。本輪資料對 Burst 後段層之結論為「差異量與 Drift 同量級，但統計檢定力不足以達到預先登錄門檻」。
4. **時間相關之干擾因素。** Candidate 與 noise-only 來自不同之 chunk（不同時間），任一層之差異也可能包含錄波時間相關之變化（例如接收端狀態或背景成分隨時間改變），不只是訊號之有無。

### 7.4 相對 RadioML reference 之位置（OOD）

**方法。** 距離於 RadioML fit 子集標準化之空間計算（各維 z-score，std 下限為 0.01 × 各維 std 中位數）。「超出 p99 比例」為至 RadioML fit centroid 之距離大於 RadioML held-out 第 99 百分位之樣本比例；RadioML held-out 本身之比例約為 1%。另計算至最近 RadioML class × SNR cell centroid 之距離中位數，並以 RadioML held-out 之同一統計量為基準。

**Table 7.4** 各層 OOD 指標（`radioml_ood_by_layer.csv`；距離比值以 pooled candidate 計）。

{{TABLE:ood}}

![Figure 7](figures/real_rf_20261111/fig06_radioml_ood_by_layer.svg)

**Figure 7.** (a) 至 RadioML centroid 距離超出 RadioML held-out p99 之比例；(b) 至最近 RadioML cell centroid 之距離中位數相對 RadioML held-out 中位數之比值（log scale，1× 為 RadioML held-out 水準）。資料：`docs/research/real_rf_20261111_review/data/fig06_ood_by_layer.csv`（由 `radioml_ood_by_layer.csv` 產生）。

**結果解讀。**

1. **中後層全面位於 reference 之外。** L2 至 L7，candidate 與 noise-only 之 p99 exceedance 均不低於 {{V:ood_min_L2_L7}}；至最近 RadioML cell 之距離為 RadioML held-out 之 {{V:ood_ratio_L2}} 至 {{V:ood_ratio_L7}} 倍。L7 pre-classifier 之距離中位數為 Drift candidate {{V:l7_cand_dist}}、Drift noise-only {{V:l7_noise_dist}}，RadioML held-out 為 {{V:l7_hold_dist}}。
2. **L0、L1 之 p99 指標為 0% 之原因。** L0 之 p99 exceedance 為 0%，並非因 real-RF 與 RadioML 接近。Real-RF 振幅遠小於 RadioML（第 5.2 節），在 RadioML 標準化空間中集中於原點附近，至 centroid 之距離中位數（{{V:l0_cent_cand}}）反而小於 RadioML held-out（{{V:l0_cent_hold}}）；以至最近 cell 之距離衡量則比值為 {{V:ood_ratio_L0}}。L1 之 p99 exceedance 亦為 0%，但至最近 cell 之距離為 held-out 之 {{V:ood_ratio_L1}} 倍。
3. **L8 logits 之 p99 指標為 0%。** Logits 經 L7 → L8 之 320 → 11 維線性投影，real-RF 落在 logits 空間之 RadioML 範圍內（p99 exceedance 約 0%），但至最近 cell 之距離仍為 held-out 之 {{V:ood_ratio_L8}} 倍。單一 centroid 距離指標在 L0、L1、L8 不足以描述 real-RF 與 reference 之差距。
4. **Candidate 與 noise-only 位於同一區域。** 各層中 candidate 與 noise-only 之 OOD 指標相近（Figure 7 中兩條線大致重疊），L7 之 nearest RadioML reference cell 皆以 AM-SSB SNR 18 dB 為最常見。Nearest RadioML reference cell 只描述 representation 上之相對接近程度，不是調變身分；同一批樣本之 nearest cell 隨層改變（GFSK、WBFM、AM-DSB、AM-SSB），亦不支持將其解讀為 class identity。
5. **預先登錄之 case 判定。** Phase 5 manifest 之 `decision` 結果：Case A（輸入／domain mismatch，條件為無任何層 present）Drift {{V:caseA_drift}}、Burst {{V:caseA_burst}}；Case B（model／classifier adaptation，條件為 pre-classifier 或 logits 之 H 明顯下降）Drift {{V:caseB_drift}}、Burst {{V:caseB_burst}}；Case C（candidate 與 noise-only 皆於 pre-classifier 層超出 RadioML p99 ≥ 50%，需要有標註或受控之 real-RF reference）Drift {{V:caseC_drift}}、Burst {{V:caseC_burst}}；Case D（僅描述 representation proximity）Drift {{V:caseD_drift}}、Burst {{V:caseD_burst}}。

另有一項說明：Phase 5 亦輸出以 RadioML fit 子集擬合之 PCA 座標（`pca_coordinates.csv`）。在 L7 之 PC1–PC2 平面上，real-RF 點位於某一 RadioML 群集之邊緣，與第 1 點 L7 之 {{V:ood_ratio_L7}} 倍距離比值在視覺上不一致；原因是以 RadioML 擬合之 PCA 只保留 RadioML 之主要變異方向（L7 PC1、PC2 解釋變異 {{V:pca_l7_ev1}}、{{V:pca_l7_ev2}}），real-RF 偏離 reference 之方向在投影中被壓縮。為避免誤導，本報告未將 PCA 圖列為正式 figure。

### 7.5 Pre-classifier → logits → prediction

**Table 7.5** Prediction 層級之比較（`classifier_transition_summary.csv`、Phase 5 manifest `prediction_level`）。

{{TABLE:transition}}

Pre-classifier embedding（L7）與 logits（L8）中，candidate 與 noise-only 之 H 均未低於前段各層（Drift L7 {{V:H_drift_L7}}、L8 {{V:H_drift_L8}}）；平均 softmax distribution 之 TV distance 為 {{V:msoft_drift}}（Drift）與 {{V:msoft_burst}}（Burst），而 argmax prediction 之 TV distance 僅 {{V:ptv_drift}} 與 {{V:ptv_burst}}。

由比較結果可知：candidate 與 noise-only 在 pre-classifier embedding、logits 與平均 softmax distribution 中仍存在差異，但多數樣本未跨越至不同的 modulation decision region，因此最終 prediction 高度集中於 AM-DSB。第 3 節 Table 3.2 中，energy-detected 與 fixed-reference 視窗之差異同樣表現在 AM-DSB 機率之高低，而非類別之改變。

此結果不表示 classifier 是唯一 root cause。第 7.4 節之結果指出，real-RF 在 L2 之後即已位於 RadioML reference 之外；AWN 之訓練資料僅涵蓋 RadioML，此區域未受 real-RF 資料約束。輸入表徵（第 5 節）、中後層 representation 之位置與 classifier 之 decision boundary 三者均與目前之輸出同時出現，本輪資料無法區分三者各自之貢獻，亦未建立其中任何一項與 AM-DSB 集中之因果關係。Phase 5 預先登錄之描述語句「separation present before classifier but reduced at the classifier output」僅於 Drift 場景成立（判定規則包含 prediction collapse），manifest 亦明確記錄 `no_root_cause_claim`。

### 7.6 Optional linear probe（representation diagnostic）

Linear probe 為 candidate vs noise-only 之 L2-regularized logistic regression，僅用於量化各層 representation 是否含可線性分離之資訊，不參與第 7.4 節之 case 判定。設定為：依 chunk 分組、依時間連續切 5 fold 之 cross-validation；跨場景設定為一個場景訓練、另一場景評估；對照組為 chunk 層級打亂標籤。

**Table 7.6** Probe ROC AUC（`optional_linear_probe.csv`）。

{{TABLE:probe}}

1. **AUC。** L1 至 L8 之 Drift CV AUC 介於 {{V:auc_dcv_min_L1_L8}} 至 {{V:auc_dcv_max_L1_L8}}；L0 原始 IQ 為 {{V:auc_dcv_L0}}，低於 0.5，與第 7.3 節 L0 H 最低之結果一致。
2. **Cross-scenario。** Drift → Burst 與 Burst → Drift 之 AUC 在 L1 至 L8 均不低於 {{V:auc_cross_min_L1_L8}}，以一個場景學到之方向可用於另一場景。
3. **Shuffled-label control。** Drift 打亂對照之 AUC 介於 {{V:auc_dshuf_min}} 至 {{V:auc_dshuf_max}}；Burst 打亂對照波動大（L7 {{V:auc_bcvs_L7}}，L4 {{V:auc_bcvs_L4}}），反映 Burst 僅 {{V:burst_probe_n}} 個樣本、{{V:n_chunks_burst_c}} + {{V:n_chunks_burst_n}} 個 chunk 之小樣本變異。L4 之 Burst 打亂對照 AUC 接近真實標籤 AUC（{{V:auc_bcv_L4}}），該層之 Burst probe 結果不具解讀價值。
4. **Time-dependent confounding。** Candidate 與 noise-only 來自不同時間之 chunk，probe 可能利用與錄波時間相關、而非與訊號有無相關之差異；chunk 分組與時間連續切分可降低但無法排除此效應。

Linear probe 之結果只說明 AWN representation 中存在可線性區分 candidate chunk 與 noise-only chunk 之資訊，不構成 detector，也不能視為新的 modulation classifier；其訓練標籤為「是否偵測到 region」，與調變類型無關。

---

## 8. 五階段結果之研究鏈結

五個階段不是彼此獨立之實驗，而是逐步縮小研究問題之過程。每一階段之結果決定下一階段需要回答之問題：

```mermaid
flowchart TD
    P1["Phase 1：clean inference<br/>{{V:p1_eligible}} candidate 全部 AM-DSB<br/>background／fixed-reference 亦以 AM-DSB 為主"] --> Q1{"prediction 集中<br/>是否影響攻擊評估？"}
    Q1 --> P2["Phase 2：四攻擊<br/>{{V:p2_calls}} 次呼叫，prediction change {{V:p2_changed_total}}<br/>FGSM／PGD 擾動已施加；CW／EAD 回傳輸入副本"]
    P2 --> Q2{"0 change 來自攻擊設定，<br/>或來自輸入落在何處？"}
    Q2 --> P3["Phase 3：輸入端<br/>取樣率改變使 prediction 大幅移動<br/>noise-only 同步移動<br/>legacy-unit-power 對 RadioML 亦造成集中"]
    P3 --> Q3{"可否依 symbol rate<br/>建立 4／8／16 SPS？"}
    Q3 --> P4["Phase 4：characteristic rate<br/>Drift／Burst 均 unresolved<br/>positive control 對低速率 MSK 無法偵測"]
    P4 --> Q4{"輸入統計有差異但 prediction 無差異，<br/>差異在 AWN 何處消失？"}
    Q4 --> P5["Phase 5：internal representation<br/>candidate／noise 差異在 L1–L8 仍存在<br/>L2–L7 位於 RadioML reference 之外"]
    P5 --> N["下一步：具獨立 modulation specification<br/>與可驗證 source attribution 之被動接收錄波"]
```

**Figure 8.** 研究問題之推進。

逐層整理如下：

1. **Clean inference → prediction 集中。** Phase 1 之 {{V:p1_eligible}} 個 candidate segment 全部預測為 AM-DSB，background 與 fixed-reference 對照亦以 AM-DSB 為主。此結果本身不能說明 AWN 是否「看見」candidate 訊號。
2. **四攻擊 → 無 prediction change。** Phase 2 之 {{V:p2_calls}} 次攻擊呼叫未出現 prediction change。FGSM／PGD 之擾動已完整施加且使 confidence 下降；CW／EAD 未找到使 prediction 改變之候選。此結果之解讀取決於 clean 輸入位於 AWN 決策空間之何處，因此下一步檢查輸入端。
3. **取樣率與前處理 → noise-only 同步改變。** Phase 3 中，取樣率改變使 prediction 大幅移動，但 noise-only 同步移動；`legacy-unit-power` 使 prediction 改變，但在 RadioML 上同樣造成類別集中。兩種輸入端調整均未使 AWN 輸出區分 candidate 與 noise-only，這些 prediction change 不能解讀為 alignment improvement。
4. **Characteristic rate → unresolved。** 要以符合訓練慣例之方式（8 SPS）調整時間尺度，需先有 symbol rate。Phase 4 在預先登錄規則下，Drift 與 Burst 均為 unresolved；positive control 指出 estimator 對低速率 MSK／CPFSK 類無法偵測，因此 unresolved 不等於「無週期性」。在此情況下未建立 SPS 條件。
5. **Internal representation → 資訊仍在，但位於 reference 之外。** Phase 3、4 中，candidate 與 noise-only 之輸入統計有差異，但 prediction 沒有差異。Phase 5 指出，此差異在 AWN L1 至 L8 中仍然存在（Drift 全層 present），並未在 pre-classifier 之前消失；同時，real-RF 之中後層 representation（L2–L7）位於 RadioML reference 分布之外，至最近 RadioML cell 之距離為 held-out 之 {{V:ood_ratio_L2}} 至 {{V:ood_ratio_L7}} 倍。

綜合五個階段，問題由「為何攻擊沒有改變 prediction」逐步縮小為一組描述性觀察：real-RF 輸入在 AWN 中後層位於 RadioML reference distribution 之外，而 candidate 與 noise-only 在目前 decision boundary 下皆高度集中於 AM-DSB。本輪資料未建立 OOD 位置與 AM-DSB 集中之間的因果關係。要進一步判斷此區域中 AWN 之輸出是否有意義，需要一筆具有可信調變標籤之真實錄波；在缺乏標籤之情況下，任何 adaptation 或 alignment 均沒有可驗證之目標。

---

## 9. 本輪資料可以支持與不足以支持之結論

### 9.1 本輪資料可以支持

1. 2026-11-08 錄波經既有 front-end、energy sensing 與 max-energy segmentation 後，可穩定產生 {{V:p1_eligible}} 個 candidate segment；Phase 2 至 Phase 5 之 deterministic reconstruction 與 Phase 1 逐段一致（SHA-256、位置、clean prediction）。
2. 在 1 MS/s、`radioml-native` 條件下，AWN 對全部 candidate segment 之 clean prediction 為 AM-DSB，對 background 與 noise-only 對照亦以 AM-DSB 為主（fixed-reference 與 noise-only 視窗中有少量 8PSK）；candidate 與對照之差異主要表現在 confidence 與 softmax probability distribution，top-1 prediction distribution 僅有小幅差異。
3. 在研究選定之四個攻擊 profile 下，{{V:p2_calls}} 次攻擊呼叫未觀察到 AWN prediction change；FGSM／PGD 之 min-max 空間擾動等於 eps 0.03，CW／EAD 回傳輸入副本，其 ~1e-10 之 IQ 域差異為數值往返誤差。
4. 降低取樣率可使 AWN prediction distribution 大幅移動，但 noise-only 同步移動，candidate 與 noise-only 之 prediction TV distance 在所有納入取樣率下均低於 {{V:thr_tv}}。
5. `legacy-unit-power` 在 RadioML reference 上亦使 AWN 輸出集中於 QAM64，其對 real-RF 之效應不能解讀為 domain alignment。
6. 在預先登錄之規則與本輪 estimator 涵蓋範圍內，Drift 與 Burst 均未找到可接受之 characteristic rate。
7. Candidate 與 noise-only 之差異在 AWN L1 至 L8 中仍存在（Drift 全層 present；Burst L1–L5 present，L6–L8 之 H 同量級但 permutation p 未達門檻）。
8. Real-RF 之 AWN 中後層 representation（L2–L7）位於 RadioML held-out 參考分布之外；candidate 與 noise-only 位於同一區域。

### 9.2 本輪資料不足以支持

| 不足以支持之敘述 | 原因 |
|---|---|
| ISS candidate 之真實 modulation identity | 無 true label；本輪未做解調、封包解碼或來源比對 |
| Real-RF clean accuracy | 無 true label |
| Real-RF conditional ASR 或任何 formal attack success | 定義需要 clean_correct 與 true label |
| 「四種攻擊對衛星訊號無效」 | 0 prediction change 僅涵蓋單一 clean 類別、RadioML 選定之 profile，且輸入位於 AWN 訓練分布之外 |
| 「AWN 正確抵抗攻擊」 | 未知 clean prediction 是否正確；prediction 不變不等於正確 |
| 「AM-DSB 是真實 modulation」 | AM-DSB 為 RadioML 11 類輸出空間之一類；noise-only 亦得到 AM-DSB |
| 「Nearest RadioML class 是真實 modulation」 | Nearest cell 隨層改變，且 candidate 與 noise-only 之 nearest cell 相同 |
| 「Sample-rate 改變後之 prediction 為調變辨識結果」 | Noise-only 同步移動，prediction 未區分 candidate 與雜訊 |
| 「Classifier 是唯一 root cause」 | 輸入表徵、中後層 representation 位置與 decision region 三者無法以本輪資料分離 |
| 「已完成 domain adaptation 或 alignment」 | 本輪未做任何 adaptation；輸入端調整未提升 candidate／noise separation |
| 「Candidate 不存在 characteristic rate」 | Estimator 對低速率 MSK／CPFSK 類之 positive control 無法偵測 |
| 「Digital perturbation 結果代表 OTA 攻擊效果」 | 擾動未經發射、通道與接收鏈 |

---

## 10. 研究限制

1. **無 true modulation ground truth。** 被動接收之錄波沒有調變標籤，本輪所有 AWN 輸出均只能作為模型行為之描述。任何以正確率為基礎之指標（accuracy、ASR、defense recovery）在本資料上均無法計算。
2. **Field recording 之 source attribution。** 437.805125 MHz 與 437.821250 MHz 僅為依頻譜觀察選定之 candidate centre frequency；本輪未進行 Doppler 擬合、TLE 比對、解調或封包解碼，訊號來源未經獨立驗證。Drift 通道內另有一個在 background 區段即已存在之持續窄帶成分（第 2.2 節），candidate segment 之內容可能混有此成分。
3. **Sample dependence。** {{V:p1_eligible}} 個 candidate segment 來自 {{V:n_chunks_drift_c}} + {{V:n_chunks_burst_c}} 個有偵測之 1 秒 chunk，同一 chunk 內之 segment 高度相關；以 segment 為單位之比例（例如 100% AM-DSB）之有效樣本數遠小於 segment 數。Phase 5 以 chunk 層級 permutation 處理此問題，Phase 1 至 Phase 3 之比例統計未做此修正。
4. **Drift／Burst 不平衡。** Drift 有 {{V:p2_n_drift}} 個 candidate segment，Burst 僅 {{V:p2_n_burst}} 個；Burst 之比例、latency p95 與 probe 結果之不確定度高於 Drift。
5. **Burst chunk 數之檢定力。** Burst 僅 {{V:n_chunks_burst_c}} 個 candidate chunk 與 {{V:n_chunks_burst_n}} 個 noise-only chunk。Chunk 層級 permutation（{{V:n_perm}} 次）之 p 值在此樣本數下波動大，L6–L8 未達門檻之結果與「無差異」不同；chunk 半分 H 之差異亦反映此限制。
6. **Estimator coverage。** Characteristic-rate estimator 為 envelope 與 phase-difference 類之頻譜週期性方法；positive control 中，MSK 於 1200、2400 Hz 及 4800 Hz／5 dB 之條件無法偵測。低速率 CPFSK／MSK 類訊號即使存在，本輪方法亦無法偵測，unresolved 對此類條件不具排除力。F1 以整個 chunk 計算，chunk 內未佔用部分會稀釋週期性；F2 僅使用 ≥ 8192 samples 之 region，頻率解析度受觀測長度限制。
7. **RadioML 與 real-RF 之 representation 差異。** Real-RF 在 AWN L2–L7 位於 RadioML reference 之外，AWN 在此區域之輸出（包含 prediction、confidence 與攻擊下之 decision boundary 行為）未經訓練資料約束。RadioML 之絕對取樣率未記錄於 repo，僅有 8 SPS 慣例，本輪任何取樣率均不代表已與 RadioML 對齊。
8. **振幅尺度未分離。** Real-RF RMS 約為 RadioML SNR 18 dB 之 1/{{V:rms_ratio}}；repo 內無可單獨檢驗此效應之既有 preprocessing，本輪未自行建立新的 normalization，振幅尺度之個別影響未分離。
9. **攻擊設定之來源。** 四個攻擊 profile 選定於 RadioML AMC-only 資料域；本輪未針對 real-RF 之振幅範圍或 confidence 分布調整 eps 或迭代預算。
10. **Digital attack 與 OTA 之差異。** 所有擾動直接作用於記憶體中之 AWN 輸入張量，未經發射機、空中通道、接收機前端、AGC 與量化。本輪結果不代表 over-the-air adversarial transmission 之效果，也不涉及任何發射行為。
11. **Latency 平台。** Attack latency 為 Raspberry Pi 5 CPU 單次執行之量測，未設 thermal gate、governor 調整或 cooldown，僅作描述性紀錄。
12. **單一錄波。** 所有結果來自單一接收機、單一錄波與兩個候選時間窗。

---

## 11. 下一步

本研究維持接收端研究情境，不建立發射機。依本輪結果，下一階段之前提條件是取得一筆可由外部公開技術規格與接收結果支持 modulation label 之 passive real-RF capture。

1. **取得具標籤依據之被動接收錄波。** 下一階段規劃取得具有獨立 modulation specification 與可驗證 source attribution 的被動接收衛星訊號。Source attribution 需在進入 AWN 評估之前獨立成立（例如以公開技術規格、接收時間與頻率之一致性為依據），並與 AWN 輸出無關。
2. **Attribution gate 成立後之評估順序。** 僅在 attribution gate 成立後，依序進行：clean accuracy → 四攻擊 → formal attack success → conditional ASR → defense evaluation。Attribution gate 不成立時，維持本輪之 prediction-change 描述方式。
3. **以相同之預先登錄規則重新評估 characteristic rate。** 若新錄波具有已知之 symbol rate，可直接作為 Phase 4 estimator 之真實訊號 positive control，並在 rate 已知之條件下建立 4／8／16 SPS 條件，取代本輪之任意取樣率掃描。
4. **以 Phase 5 之方法檢查新錄波之 representation 位置。** 在進行任何 adaptation 之前，先以相同之 hook 與 OOD 指標檢查新錄波於 AWN 中後層是否仍位於 RadioML reference 之外，作為後續是否需要 adaptation 之判斷依據。

---

## 12. Reproducibility 與 validation

**Table 12.1** 五階段之 validation 與 reproducibility（各結果目錄之 `validation.json`、`manifest.json`）。

{{TABLE:repro}}

- **Git 狀態。** Phase 2 至 Phase 5 執行時之 git HEAD 為 `{{V:git_head_runs}}`；tracked modifications 之 `git diff` SHA-256 於各階段執行前後均為 `{{V:git_diff_sha_short}}…`，與本報告撰寫時之 working tree 相同。Phase 1 執行於 commit `{{V:p1_commit}}`。
- **受保護路徑。** `external/AWN`、`external/adversarial-rf`、checkpoint（SHA-256 `{{V:ckpt_sha_short}}…`）、原始 IQ 與既有 `results/` 目錄於各階段前後之狀態一致；Phase 2 至 Phase 5 之 validation 均記錄對應檢查為 True。
- **Phase 1 validation。** Phase 1 未輸出獨立之 `validation.json`；其 real backend gate 記錄於 manifest（`awn_status = ok`、`fallback_allowed = false`、fallback {{V:p1_fallback}} 筆、failure {{V:p1_fail}} 筆）。Phase 2 之 clean parity 對 Phase 1 之 {{V:p1_eligible}} 個 candidate segment 逐段重建一致，間接驗證 Phase 1 結果之可重現性。
- **本報告之重算。** Table 4.3 由 `attack_results.csv` 逐列重新計算，與 `attack_summary.csv` 之差異為 {{V:p2_summary_vs_raw_mismatch}} 項；Table 3.1、3.2 由 `awn_predictions.csv` 逐列重新計算；Table 5.2 之 candidate／noise-only TV distance 由 `prediction_counts` 重新計算。

---

## 13. File index 與 provenance

### 13.1 Scripts

**Table 13.1** 產生來源結果之 script（SHA-256 前 16 碼；完整值見 `SOURCE_MANIFEST.csv`）。

{{TABLE:scripts}}

本報告之 builder 為 `docs/research/real_rf_20261111_review/build_real_rf_progress_report.py`（只讀取上述結果目錄，不執行任何實驗），audit 為 `docs/research/real_rf_20261111_review/audit_real_rf_progress_report.py`。

### 13.2 結果目錄

**Table 13.2** 結果目錄與 manifest／validation 雜湊。

{{TABLE:resultdirs}}

`results/` 於 `.gitignore` 中排除，上述目錄不在 git 版本控制內；`SOURCE_MANIFEST.csv` 記錄本報告使用之每個來源檔案之路徑、大小與 SHA-256，供結果查核與重現性檢視。

### 13.3 報告資料與 figures

| 路徑 | 內容 |
|---|---|
| `docs/research/real_rf_20261111_review/SOURCE_MANIFEST.csv` | 來源檔案、結果目錄、用途、大小、SHA-256 |
| `docs/research/real_rf_20261111_review/RESULT_DATA_INDEX.md` | 報告各表格、figure 與正文數值之來源對照 |
| `docs/research/real_rf_20261111_review/data/` | 本報告衍生之彙整 CSV、figure 資料、`report_values.json`、`report_tables.md` |
| `docs/research/real_rf_20261111_review/report_template.md` | 報告模板（數值以 placeholder 表示，由 builder 填入） |
| `docs/research/figures/real_rf_20261111/` | 本報告 figures（SVG） |

**Table 13.3** Figures。

{{TABLE:figures}}
