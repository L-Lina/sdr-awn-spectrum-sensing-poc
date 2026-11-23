# 研究進度紀錄 2026-11-23

本紀錄整理 2026-11-11 meeting 之後完成之正式實驗與 audit。所有數值取自正式 artifact，來源路徑列於各節；上次 meeting 之 Raspberry Pi 數值取自 `real_rf_20261111` package（68 個檔案與 `PACKAGE_SHA256SUMS.txt` 逐一核對一致；`phase2_four_attacks/` 8 個原始檔與 repo `docs/research/real_rf_20261111_review/SOURCE_MANIFEST.csv` 記錄之 SHA-256 一致；`REAL_RF_PROGRESS_20261111.md` 與 repo 同名檔 SHA-256 相同）。

## 1. 本次進度摘要

- 2026-11-08 real-RF（Drift 1335 + Burst 101 = 1436 segments）已於 x86 VM 完成正式重跑（四種攻擊 × 六種防禦 × 4 次 deterministic replication），並與上次 Raspberry Pi 結果逐段比對。
- 2026-11-16 real-RF 錄波之 R2 窗（real narrowband RF candidate，15 segments，unknown-label）已完成正式 attack／defense。
- Real-RF unique-segment audit：PASS（rep0 至 rep3 之輸出逐段一致，不一致數為 0）。
- Synthetic sensing-integrated full chain（payload 至 CRC／frame validation）已完成正式實驗：275 frames、11 個有效 modulation／FEC cell；final audit：PASS。
- 兩項實驗之 formal latency 已整理；final research package `research_results_20261123_final` 已建立並通過驗證。

Threat model：本研究之攻擊皆為 digital-domain AWN-input attack，擾動直接作用於記憶體中之 AWN 輸入窗，未經發射機、空中通道與接收前端；不是 OTA attack、RF over-the-air transmission attack 或 satellite uplink attack。Synthetic 實驗中 guard 區段未受攻擊。

## 2. 11/8 real-RF：Raspberry Pi 與 VM 結果比較

### 2.1 實驗資料與設定對照

| 項目 | Raspberry Pi（2026-11-10 phase2） | x86 VM（2026-11-23 formal） | 是否相同 |
|---|---|---|---|
| Segment 數 | Drift 1335、Burst 101 | Drift 1335、Burst 101 | 相同 |
| Segment 位置（scenario, elapsed_sec, region_idx） | 1436 | 1436 | 相同（1436／1436） |
| Segment 起訖 sample | 見 phase2 `attack_results.csv` | 見 freeze `segments.csv` | 1435／1436 相同；1 段相差 1 sample |
| AWN 輸入 SHA-256 | | | 相同 0／1436 |
| Front-end 參數 | DDC、FIR 12500 Hz／2049 taps、resample 125／128、sensing window 8192、factor 1.5、max-energy、radioml-native | 同左（重用同一 front-end 程式） | 相同 |
| Attack profiles | FGSM eps 0.03；PGD eps 0.03／alpha 0.0075／7 steps；CW c 1／15 steps／lr 0.01；EADL1 bss 5 × max_it 10 | 同左 | 相同 |
| Seed 公式 | derive_seed(42, scenario, elapsed_sec, region_idx, 'iss_real_rf\|attack\|profile') | 同左 | 相同 |
| 平台／軟體 | aarch64、torch 2.14.0+cpu、numpy 2.5.2、scipy 1.18.1 | x86_64、torch 2.10.0+cu128（CPU）、numpy 2.4.3、scipy 1.17.1 | 不同 |
| Threads | intra-op 4／inter-op 1 | intra-op 1／inter-op 1 | 不同 |
| Latency 量測 | 每 segment × attack 1 次；每 scenario × profile 1 次 untimed warm-up；無 thermal gate | 每 segment × attack 4 次（replication）；每 profile pass 3 次 untimed warm-up | 不同 |
| Timer 範圍 | AttackAdapter.apply() | AttackAdapter.apply() | 相同 |

兩平台之 segment 選取與參數一致，但 AWN 輸入之 SHA-256 於 1436 段皆不相同，且 drift 場景 t = 449 s、region 81 之 segment 起點為 Pi 563531、VM 563530（相差 1 sample）。根據研究紀錄，兩平台之 numpy／scipy 版本與 CPU 架構不同，front-end（FIR、resample）之浮點運算結果可能不完全相同；本次資料未分離此差異之來源。兩平台之 clean prediction 於 1436 段逐段一致（皆為 AM-DSB），clean confidence 最大絕對差為 0.0026。

### 2.2 Attack behavior

兩份資料皆為 unknown-label，以下僅為 AWN prediction 之變化（prediction-change rate = attacked prediction ≠ clean prediction）。

| Attack | Pi prediction change | VM prediction change（unique segments） | Attacked prediction 逐段一致 |
|---|---|---|---|
| FGSM | 0／1436 | 0／1436 | 1436／1436 |
| PGD | 0／1436 | 0／1436 | 1436／1436 |
| CW | 0／1436 | 0／1436 | 1436／1436 |
| EAD | 0／1436 | 0／1436 | 1436／1436 |

兩平台四種攻擊之 prediction change 皆為 0／1436，attacked prediction 逐段相同。x_adv 之 SHA-256 於兩平台間皆不相同（0／1436），與輸入非 bit-identical 一致。

### 2.3 Perturbation

兩平台之 perturbation 定義相同：L∞ = max|x_adv − x|、L2 = ‖x_adv − x‖₂，於 [1, 2, 128] AWN 輸入以 float64 計算；min-max 空間 L∞ 為 adapter 逐段 min-max 映射後之擾動。下表以 (scenario, elapsed_sec, region_idx) 逐段對齊，VM 取 rep 0。

| Attack | Pi L∞ median | VM L∞ median | Pi L2 median | VM L2 median | 逐段 L∞ 最大差 | 逐段 L2 最大差 | min-max L∞ median（Pi／VM） |
|---|---|---|---|---|---|---|---|
| FGSM | 9.073e-05 | 9.073e-05 | 1.431e-03 | 1.431e-03 | 4.5e-08 | 5.9e-07 | 0.030／0.030 |
| PGD | 9.073e-05 | 9.073e-05 | 1.380e-03 | 1.380e-03 | 4.4e-08 | 1.5e-05 | 0.030／0.030 |
| CW | 1.746e-10 | 1.746e-10 | 8.407e-10 | 8.385e-10 | 2.3e-10 | 1.7e-09 | 0.000／0.000 |
| EAD | 1.746e-10 | 1.746e-10 | 8.407e-10 | 8.385e-10 | 2.3e-10 | 1.7e-09 | 0.000／0.000 |

FGSM、PGD 於兩平台之 min-max 空間 L∞ 中位數皆等於 eps 0.03；IQ 域 L∞ 中位數於表列精度內相同，逐段差異在 1e-7 以下。CW、EAD 於兩平台皆回傳輸入副本（min-max 空間 L∞ = 0），IQ 域約 1e-10 之差異為映射往返之數值誤差。圖：`figures/fig02_pi_vs_vm_perturbation.png`。

![11/8 real-RF perturbation：Raspberry Pi 與 VM](figures/fig02_pi_vs_vm_perturbation.png)

### 2.4 Latency

| Attack | Pi median（ms） | VM median（ms） | Pi p95（ms） | VM p95（ms） | Median 比（Pi／VM） | p95 比（Pi／VM） |
|---|---|---|---|---|---|---|
| FGSM | 8.00 | 2.44 | 11.20 | 3.19 | 3.28 | 3.51 |
| PGD | 36.27 | 10.96 | 47.18 | 17.62 | 3.31 | 2.68 |
| CW | 17.57 | 5.54 | 45.11 | 11.66 | 3.17 | 3.87 |
| EAD | 191.67 | 61.51 | 277.65 | 101.87 | 3.12 | 2.73 |

Pi 之 n = 1436 次呼叫（每 segment 1 次），VM 之 n = 5744 次呼叫（1436 × 4 replications），皆合併 Drift 與 Burst。Pi 數值由 `phase2_four_attacks/attack_results.csv` 之 `attack_latency_ms` 重算；VM 數值由 `formal_run/attack_calls.csv` 之 `T_attack_ms` 重算，與 `latency_summary_final.csv` 一致。兩平台之 thread 設定、torch 版本、CPU 架構、warm-up 與 replication 皆不同，上述比值為跨平台實測 latency 差異，不是 controlled hardware benchmark，亦未分離硬體以外之因素。圖：`figures/fig01_pi_vs_vm_attack_latency.png`。

![11/8 real-RF attack latency：Raspberry Pi 與 VM](figures/fig01_pi_vs_vm_attack_latency.png)

### 2.5 跨平台結果整理

| Attack | Pi prediction behavior | VM prediction behavior | Perturbation comparison | Pi median latency | VM median latency | Approx. latency ratio |
|---|---|---|---|---|---|---|
| FGSM | 0／1436 change | 0／1436 change | L∞／L2 median 相同至 1e-7 以下 | 8.00 ms | 2.44 ms | 3.28× |
| PGD | 0／1436 change | 0／1436 change | L∞／L2 median 相同至 1e-7 以下 | 36.27 ms | 10.96 ms | 3.31× |
| CW | 0／1436 change | 0／1436 change | 兩平台皆回傳輸入副本（residual ~1e-10） | 17.57 ms | 5.54 ms | 3.17× |
| EAD | 0／1436 change | 0／1436 change | 兩平台皆回傳輸入副本（residual ~1e-10） | 191.67 ms | 61.51 ms | 3.12× |

可觀察到：兩平台之 segment 選取（1435／1436 起訖相同）、clean prediction、attack behavior 與 perturbation 結果一致，差異集中於 latency；四種攻擊之 median latency 比值介於 3.12 至 3.31。輸入非 bit-identical 之事實需保留於後續跨平台比較之說明中。

## 3. 11/16 real-RF candidate

### 3.1 候選訊號定位

- 2026-11-16 錄波（145.935 MHz、1.024 MS/s、interleaved uint8）以頻譜 candidate discovery 選出 R2 窗：offset 416,768,000 samples、長度 3,072,000 samples（約 407 至 410 s），其頻譜特徵為約 −2 kHz 處之短暫窄頻成分。
- Scientific status：unknown-label real narrowband RF candidate；R2 共 15 segments。
- 在本次錄製資料中，未找到足以將候選訊號辨識為 AO-73 1200-baud BPSK 的可靠依據。R2 不得稱為 AO-73，亦不得標為 BPSK。
- AWN 對 R2 之 clean prediction 分布為 {"QAM64": 15}（confidence 皆約 1.0）。此為 AWN 之 model prediction，不代表訊號之 modulation；該 prediction 亦不構成排除 BPSK 之依據。

### 3.2 Attack behavior

| Attack | Prediction change（n = 15） | Prediction-change rate | L∞ median（IQ） | L2 median（IQ） | VM T_attack median（ms） |
|---|---|---|---|---|---|
| FGSM | 0／15 | 0.00% | 4.212e-02 | 6.699e-01 | 3.58 |
| PGD | 0／15 | 0.00% | 4.446e-02 | 4.546e-01 | 18.27 |
| CW | 9／15 | 60.00% | 4.193e-02 | 4.744e-01 | 31.77 |
| EAD | 13／15 | 86.67% | 2.371e-01 | 9.427e-01 | 73.07 |

以上為 prediction-change rate，不是 ASR，亦不是 accuracy。R2 之 IQ 域擾動量級高於 11/8 segments，因 R2 未經 DDC／channel filter，振幅範圍不同；兩者之 eps 皆定義於逐段 min-max 空間。

![Real-RF prediction-change rate（11/8 與 R2）](figures/fig01_real_rf_attack_effect.png)

### 3.3 Defense behavior

Prediction restored to clean prediction：attack 改變 prediction 之樣本中，defense 後之 prediction 回到 clean prediction 之比例；不是 recovery accuracy，亦不是回到 ground truth。Defense-induced change：attack 未改變 prediction，defense 後與 clean prediction 不同。

| Attack | Defense | 改變之樣本 | Restored to clean prediction | Defense-induced change |
|---|---|---|---|---|
| FGSM | Top-K10 | 0／15 | N/A | 2／15 |
| FGSM | Top-K20 | 0／15 | N/A | 1／15 |
| PGD | Top-K10 | 0／15 | N/A | 2／15 |
| CW | Top-K10 | 9／15 | 8／9 | 0／6 |
| CW | Top-K20 | 9／15 | 9／9 | 0／6 |
| CW | Top-K30 | 9／15 | 9／9 | 0／6 |
| CW | Top-K40 | 9／15 | 9／9 | 0／6 |
| CW | Adaptive-K | 9／15 | 7／9 | 0／6 |
| EAD | Top-K10 | 13／15 | 3／13 | 0／2 |
| EAD | Top-K20 | 13／15 | 2／13 | 0／2 |
| EAD | Top-K30 | 13／15 | 6／13 | 0／2 |
| EAD | Top-K40 | 13／15 | 6／13 | 0／2 |
| EAD | Adaptive-K | 13／15 | 3／13 | 0／2 |

未列出之 attack × defense 組合，prediction change 與 defense-induced change 皆為 0。

### 3.4 解讀限制

1. R2 n = 15，結果為 exploratory，樣本數有限，未進行統計檢定。
2. 無 ground truth，不計算 accuracy、attack_success、ASR 或 recovery accuracy。
3. 15 segments 來自同一約 3 s 窗，彼此高度相關。
4. AWN clean prediction 全為 QAM64 且 confidence 飽和，與 11/8 之 AM-DSB 集中同屬 AWN 於 real-RF 輸入上之輸出行為，不可作為 modulation 判斷。

## 4. Synthetic sensing-integrated full-chain

### 4.1 Pipeline 與實驗範圍

payload → CRC-8 → convolutional FEC（rate 1/2、K = 7）→ interleave → modulation → channel → capture stream → energy sensing → region extraction → segmentation → AWN clean → attack → AWN attacked → defense → AWN defended → demodulation → deinterleave → soft Viterbi → CRC／frame validation。

- 275 frames：11 個有效 modulation／FEC cell × 25 bursts。FEC off：BPSK、QPSK、8PSK、QAM16、QAM64、PAM4、CPFSK、GFSK；FEC on：8PSK、QAM16、QAM64（QPSK、PAM4 於 FEC on 時 payload 為 0 bits，BPSK、CPFSK、GFSK 無法套用 FEC，皆不在 formal matrix）。
- Sensing success 275/275；exact alignment 273/275。
- Attack profiles 與 real-RF 相同；每個 burst × attack 一次量測；同一 x_adv 依序送入 none、Top-K 10／20／30／40、Adaptive-K。
- Receiver 使用 known frame／window placement、pilot metadata、fec_coded_len 與 clean guard，不是 blind synchronization receiver，亦不是完整 OTA blind receiver。Energy sensing 決定送入 AWN 與後續 attack／defense 之 128-sample 內容；frame placement 與 pilot／FEC metadata 仍為 genie-known，因此本實驗評估 sensing-window alignment error，未評估 blind frame synchronization。

### 4.2 Clean AMC

| Cell | Clean AMC correct | Oracle CRC pass | Predicted CRC pass | Oracle FER | Predicted FER |
|---|---|---|---|---|---|
| BPSK／FEC off | 23／25 | 25／25 | 23／25 | 0.0% | 8.0% |
| QPSK／FEC off | 24／25 | 25／25 | 24／25 | 0.0% | 4.0% |
| 8PSK／FEC off | 23／25 | 25／25 | 23／25 | 0.0% | 8.0% |
| QAM16／FEC off | 17／25 | 25／25 | 17／25 | 0.0% | 32.0% |
| QAM64／FEC off | 20／25 | 8／25 | 8／25 | 68.0% | 68.0% |
| PAM4／FEC off | 25／25 | 25／25 | 25／25 | 0.0% | 0.0% |
| CPFSK／FEC off | 25／25 | 25／25 | 25／25 | 0.0% | 0.0% |
| GFSK／FEC off | 0／25 | 23／25 | 20／25 | 8.0% | 20.0% |
| 8PSK／FEC on | 22／25 | 25／25 | 22／25 | 0.0% | 12.0% |
| QAM16／FEC on | 10／25 | 25／25 | 10／25 | 0.0% | 60.0% |
| QAM64／FEC on | 19／25 | 25／25 | 19／25 | 0.0% | 24.0% |

Clean AMC correct：FEC off 157／200、FEC on 51／75。GFSK 之 clean correct 為 0。FEC off 之 QAM64 於此 effective SNR 下 clean oracle CRC pass 為 8／25。

### 4.3 Conditional ASR

attack_success = clean_correct AND attacked_prediction ≠ true_label；conditional ASR = attack-success／clean-correct。

| Attack | FEC off | FEC on |
|---|---|---|
| FGSM | 85／157（54.1%） | 50／51（98.0%） |
| PGD | 107／157（68.2%） | 51／51（100.0%） |
| CW | 126／157（80.3%） | 51／51（100.0%） |
| EAD | 156／157（99.4%） | 51／51（100.0%） |

FEC off 與 FEC on 之 modulation composition 不同（FEC on 只有 8PSK、QAM16、QAM64），aggregate 差異不得解讀為 FEC 之 causal effect。GFSK 之 clean-correct 為 0，其 conditional ASR 為 N/A。圖：`figures/fig02_synthetic_conditional_asr.png`。

![Synthetic conditional ASR](figures/fig02_synthetic_conditional_asr.png)

### 4.4 Defense recovery（AMC）

Defense recovery = attack-success 樣本中，defended prediction 回到 true label 之比例；分母 = attack-success 樣本數。

| Attack | FEC | Top-K10 | Top-K20 | Top-K30 | Top-K40 | Adaptive-K |
|---|---|---|---|---|---|---|
| FGSM | off | 21／85（24.7%） | 16／85（18.8%） | 9／85（10.6%） | 6／85（7.1%） | 6／85（7.1%） |
| FGSM | on | 16／50（32.0%） | 8／50（16.0%） | 5／50（10.0%） | 2／50（4.0%） | 4／50（8.0%） |
| PGD | off | 27／107（25.2%） | 18／107（16.8%） | 6／107（5.6%） | 8／107（7.5%） | 8／107（7.5%） |
| PGD | on | 18／51（35.3%） | 5／51（9.8%） | 0／51（0.0%） | 0／51（0.0%） | 0／51（0.0%） |
| CW | off | 28／126（22.2%） | 39／126（31.0%） | 36／126（28.6%） | 30／126（23.8%） | 34／126（27.0%） |
| CW | on | 17／51（33.3%） | 18／51（35.3%） | 18／51（35.3%） | 20／51（39.2%） | 20／51（39.2%） |
| EAD | off | 40／156（25.6%） | 59／156（37.8%） | 57／156（36.5%） | 55／156（35.3%） | 58／156（37.2%） |
| EAD | on | 17／51（33.3%） | 22／51（43.1%） | 19／51（37.3%） | 19／51（37.3%） | 18／51（35.3%） |

各組合之 recovery rate 介於 0 至 43.1%。圖：`figures/fig03_synthetic_defense_recovery.png`。

![Synthetic AMC defense recovery](figures/fig03_synthetic_defense_recovery.png)

### 4.5 Payload-level CRC／FER／BER

frame_correct = CRC pass 且 recovered frame bit-exact；FER = 1 − frame_correct rate；CRC pass 不等於 frame success。

| Attack | FEC | Defense | Oracle FER | Predicted FER | Oracle BER mean | Predicted BER mean | CRC false accept（oracle／predicted） |
|---|---|---|---|---|---|---|---|
| FGSM | off | none | 20.0% | 56.0% | 0.0151 | 0.2489 | 0／0 |
| FGSM | off | Top-K10 | 71.0% | 100.0% | 0.1285 | 0.3909 | 2／0 |
| FGSM | off | Top-K20 | 26.5% | 65.5% | 0.0233 | 0.2575 | 1／0 |
| FGSM | off | Adaptive-K | 22.0% | 60.0% | 0.0160 | 0.2533 | 0／0 |
| FGSM | on | none | 1.3% | 69.3% | 0.0052 | 0.3547 | 0／0 |
| FGSM | on | Top-K10 | 37.3% | 94.7% | 0.1147 | 0.4162 | 0／0 |
| FGSM | on | Top-K20 | 4.0% | 74.7% | 0.0126 | 0.3712 | 0／0 |
| FGSM | on | Adaptive-K | 1.3% | 69.3% | 0.0052 | 0.3565 | 0／0 |
| PGD | off | none | 18.5% | 66.5% | 0.0118 | 0.3056 | 0／0 |
| PGD | off | Top-K10 | 70.0% | 99.0% | 0.1250 | 0.3847 | 2／0 |
| PGD | off | Top-K20 | 22.0% | 68.5% | 0.0184 | 0.2763 | 0／1 |
| PGD | off | Adaptive-K | 21.0% | 65.0% | 0.0136 | 0.2885 | 0／2 |
| PGD | on | none | 1.3% | 70.7% | 0.0052 | 0.3503 | 0／0 |
| PGD | on | Top-K10 | 36.0% | 97.3% | 0.1104 | 0.4273 | 0／0 |
| PGD | on | Top-K20 | 1.3% | 69.3% | 0.0048 | 0.3487 | 0／0 |
| PGD | on | Adaptive-K | 0.0% | 70.7% | 0.0000 | 0.3587 | 0／0 |
| CW | off | none | 14.5% | 73.0% | 0.0063 | 0.3480 | 0／0 |
| CW | off | Top-K10 | 69.0% | 98.5% | 0.1218 | 0.4117 | 1／0 |
| CW | off | Top-K20 | 20.0% | 72.5% | 0.0141 | 0.2728 | 0／1 |
| CW | off | Adaptive-K | 14.0% | 67.5% | 0.0071 | 0.2642 | 0／0 |
| CW | on | none | 1.3% | 70.7% | 0.0041 | 0.3513 | 0／0 |
| CW | on | Top-K10 | 33.3% | 93.3% | 0.1009 | 0.4297 | 0／0 |
| CW | on | Top-K20 | 4.0% | 70.7% | 0.0104 | 0.3488 | 0／0 |
| CW | on | Adaptive-K | 0.0% | 60.0% | 0.0000 | 0.3002 | 0／0 |
| EAD | off | none | 18.5% | 92.5% | 0.0157 | 0.4577 | 0／0 |
| EAD | off | Top-K10 | 71.0% | 99.0% | 0.1309 | 0.3910 | 2／0 |
| EAD | off | Top-K20 | 26.0% | 79.5% | 0.0225 | 0.2908 | 0／0 |
| EAD | off | Adaptive-K | 20.0% | 75.5% | 0.0158 | 0.2777 | 1／1 |
| EAD | on | none | 1.3% | 70.7% | 0.0067 | 0.3582 | 0／0 |
| EAD | on | Top-K10 | 34.7% | 93.3% | 0.1068 | 0.4253 | 0／0 |
| EAD | on | Top-K20 | 1.3% | 61.3% | 0.0063 | 0.3147 | 0／0 |
| EAD | on | Adaptive-K | 1.3% | 66.7% | 0.0070 | 0.3502 | 0／0 |

Top-K30、Top-K40 之完整數值見 `research_results_20261123_final/synthetic_full_chain/audit_final/payload_summary.csv`；圖：`figures/fig04_synthetic_payload_fer.png`。

![Synthetic payload FER](figures/fig04_synthetic_payload_fer.png)

Top-K10 之兩面結果（FEC off）：FGSM defended AMC accuracy 相對 none -20.0 pp、oracle FER 20.0% → 71.0%；PGD defended AMC accuracy 相對 none -9.5 pp、oracle FER 18.5% → 70.0%；CW defended AMC accuracy 相對 none -4.0 pp、oracle FER 14.5% → 69.0%；EAD defended AMC accuracy 相對 none +14.0 pp、oracle FER 18.5% → 71.0%。Top-K10 可使部分原先遭攻擊改變之樣本恢復至 true label，但同時可能使其他樣本分類結果惡化，且 oracle receiver FER 升高。因此 defense 不能只依 attack-success subset 的 recovery rate 評估。

### 4.6 Oracle 與 predicted receiver

Oracle receiver 以真實 modulation 解調；predicted receiver 以 AWN（defended）prediction 決定解調方式，prediction 為非數位或不同 family 之調變時不解調（frame failure）。

- 無 defense 時，oracle FER：FEC off 14.5% 至 20.0%、FEC on 1.3% 至 1.3%；predicted FER：FEC off 56.0% 至 92.5%、FEC on 69.3% 至 70.7%。
- 在本實驗條件下，AMC attack 改變 classification 之後，以真實 modulation 解調之 oracle receiver 多數 frame 仍為 frame_correct；classification failure 不等同 payload failure。
- Predicted receiver 因 AMC prediction 錯誤（含不解調）而產生額外 frame failure。此觀察限於本實驗之 genie receiver 與 sensing-integrated 條件，不作一般化推論。

### 4.7 Sensing alignment 與 effective SNR

- Sensing success 275/275；exact alignment 273/275；offset 分布 {"-2": 1, "0": 273, "1": 1}（PAM4 FEC off burst 12 為 +1 sample、QAM16 FEC on burst 3 為 −2 samples），兩者保留於所有分母。
- Configured channel SNR 18 dB；capture stream 背景噪聲（margin 20 linear）使 realized effective SNR 為 min 10.70、p5 11.20、median 11.77、p95 12.41、max 12.82 dB（n = 275，以 noiseless signal 與實際 noise 分量精確分解）。
- 此 sensing-integrated condition 與歷史 synthetic 18 dB benchmark 不是同一輸入條件，數值不直接比較。

## 5. Latency

### 5.1 Synthetic stage latency

x86 VM、CPU、torch intra-op 1／inter-op 1；每 burst × attack 一次量測；單位 ms（median／p95）。

| Stage | FEC off | FEC on |
|---|---|---|
| Modulation（含 pulse shaping） | 0.228／0.285 | 0.230／0.279 |
| Channel | 0.068／0.105 | 0.067／0.088 |
| Sensing（energy） | 0.206／0.267 | 0.201／0.232 |
| Segmentation | 0.619／0.683 | 0.606／0.659 |
| AWN clean | 0.814／1.350 | 0.791／1.049 |
| T_attack FGSM | 2.76／4.74 | 3.02／3.66 |
| T_attack PGD | 10.67／12.71 | 10.87／14.21 |
| T_attack CW | 19.61／35.43 | 11.97／20.05 |
| T_attack EAD | 68.07／93.36 | 55.11／80.16 |
| AWN attacked（FGSM x_adv） | 0.639／1.020 | 0.634／0.851 |
| T_defense Top-K20（FGSM x_adv） | 0.131／0.328 | 0.208／0.477 |
| T_defense Adaptive-K（FGSM x_adv） | 0.563／0.817 | 0.731／1.117 |
| Demodulation（predicted receiver） | 0.313／0.381 | 0.575／0.853 |
| FEC decode（soft Viterbi）（predicted receiver） | N/A | 2.100／3.511 |
| T_total FGSM（defense none） | 5.87／8.30 | 8.38／10.37 |
| T_total PGD（defense none） | 13.81／16.09 | 16.74／20.14 |
| T_total CW（defense none） | 22.42／38.55 | 17.71／25.42 |
| T_total EAD（defense none） | 71.04／95.90 | 60.31／85.45 |

T_total 為適用之 TX、sensing、preprocessing、AWN、attack、defense 與 predicted-receiver RX stage timer 之加總，不是 wall-clock。FEC off 無 FEC decode（N/A）。完整 stage 見 `latency_summary_final.csv`；圖：`figures/fig05_latency.png`。

![Synthetic latency](figures/fig05_latency.png)

### 5.2 40 ms 參考門檻分析

來源：2026-09-28 meeting 紀錄（`reports/meeting_20260928/meeting_report.md` §3.1）記載 attack acceleration 實驗腳本以 40 ms 作為 B=1 單樣本 attack generation latency 之判準（`accel_phase1b` validation notes、`accel_phase1d0b` 之 `gap_to_40ms`）。另一份研究文件（`docs/research/SATELLITE_APPLICATION_AND_LATENCY_REQUIREMENTS_ZH_TW.md`）說明 3GPP 端到端延遲數字不構成本 pipeline 之 computation deadline。因此 40 ms 僅作為 reference threshold，不是已驗證之系統 requirement。

| Attack | Synthetic T_attack median／p95（FEC off；FEC on） | Synthetic T_total median／p95（none；FEC off；FEC on） | ≤ 40 ms（median 與 p95） |
|---|---|---|---|
| FGSM | 2.76／4.74；3.02／3.66 | 5.87／8.30；8.38／10.37 | 是 |
| PGD | 10.67／12.71；10.87／14.21 | 13.81／16.09；16.74／20.14 | 是 |
| CW | 19.61／35.43；11.97／20.05 | 22.42／38.55；17.71／25.42 | 是 |
| EAD | 68.07／93.36；55.11／80.16 | 71.04／95.90；60.31／85.45 | 否 |

若以 40 ms 作為參考門檻：VM 上之 synthetic FGSM、PGD、CW 之 T_attack 與 T_total（median 與 p95）皆在 40 ms 以內，EAD 之 median 已超過。作為對照，11/8 real-RF 於 Raspberry Pi 之 attack latency：PGD median 36.27 ms、p95 47.18 ms；CW median 17.57 ms、p95 45.11 ms；EAD median 191.67 ms。VM 與 Pi 之量測條件不同（見 2.4）。

## 6. 本次研究觀察

1. 11/8 real-RF 於 Raspberry Pi 與 x86 VM 之 segment 選取、clean prediction、prediction change（四種攻擊皆 0／1436）與 perturbation 結果一致；兩平台之 AWN 輸入非 bit-identical（SHA-256 0／1436 相同，1 段起點相差 1 sample），差異來源未分離。
2. 跨平台實測 attack latency 之 median 比值（Pi／VM）約 3.1 至 3.3，量測條件不同，不視為 hardware benchmark。
3. 11/16 R2（n = 15）之 CW、EAD 於多數 segment 改變 AWN prediction（9／15、13／15），FGSM、PGD 為 0／15；與 11/8 之 0／1436 不同，但兩者輸入前處理鏈（R2 未經 DDC／channel filter）與 AWN clean prediction 行為皆不同，不作直接比較。
4. Synthetic full chain 中，攻擊可大幅改變 AMC 結果（FEC off conditional ASR 54.1% 至 99.4%），而 oracle receiver 之 payload 多數仍為 frame_correct；predicted receiver 之 FER 較高。AMC robustness 與 payload robustness 需分開評估。
5. Top-K10 可使部分原先遭攻擊改變之樣本恢復至 true label，但同時可能使其他樣本分類結果惡化，且 oracle receiver FER 升高；Top-K20 至 Top-K40 與 Adaptive-K 於 FEC on 時 oracle FER 維持於 0% 至 4.0%。
6. Synthetic VM latency 中，EAD 為主要成本；FEC on 之 receiver 以 soft Viterbi 為主要 RX 成本。

## 7. 研究限制

1. Real-RF 兩筆資料無 ground truth，只描述 AWN prediction 行為；R2 樣本數 15，為 exploratory。
2. Pi 與 VM 之 latency 量測條件不同（CPU 架構、torch 版本、threads、warm-up、replication），比值不代表純硬體差異。
3. Synthetic receiver 使用 genie frame／pilot／FEC metadata 與 clean guard，不是 blind synchronization receiver；sensing-integrated condition 之 effective SNR（約 10.7 至 12.8 dB）與歷史 18 dB benchmark 不同。
4. Synthetic 每 cell 25 bursts、單一 SNR、單次量測；FEC on 只含三種調變，GFSK conditional ASR 為 N/A。
5. 攻擊為 digital-domain AWN-input attack，attack profile 選定於 RadioML 資料域，未針對 real-RF 振幅尺度調整。
6. T_total 為 stage 加總，不是 wall-clock。

## 附錄：圖與來源

| 圖 | 檔案 | 數據來源 |
|---|---|---|
| Pi vs VM attack latency（本次新增） | `figures/fig01_pi_vs_vm_attack_latency.{png,pdf}` | `figure_data/fig01_pi_vs_vm_attack_latency.csv` |
| Pi vs VM perturbation（本次新增） | `figures/fig02_pi_vs_vm_perturbation.{png,pdf}` | `figure_data/fig02_pi_vs_vm_perturbation.csv` |
| Real-RF prediction-change rate（11/8、R2）（final package 原圖） | `figures/fig01_real_rf_attack_effect.{png,pdf}` | `figure_data/fig01_real_rf_attack_effect.csv` |
| Synthetic conditional ASR（final package 原圖） | `figures/fig02_synthetic_conditional_asr.{png,pdf}` | `figure_data/fig02_synthetic_conditional_asr.csv` |
| Synthetic AMC defense recovery（final package 原圖） | `figures/fig03_synthetic_defense_recovery.{png,pdf}` | `figure_data/fig03_synthetic_defense_recovery.csv` |
| Synthetic payload FER（final package 原圖） | `figures/fig04_synthetic_payload_fer.{png,pdf}` | `figure_data/fig04_synthetic_payload_fer.csv` |
| Synthetic latency（final package 原圖） | `figures/fig05_latency.{png,pdf}` | `figure_data/fig05_latency.csv` |

來源資料：`real_rf_20261111/`（REAL_RF_PROGRESS_20261111.md、phase2_four_attacks/attack_results.csv、manifest.json）、`research_results_20261123_final/`（real_rf/、synthetic_full_chain/、figures/、figure_data/）、`reports/meeting_20260928/meeting_report.md`。

