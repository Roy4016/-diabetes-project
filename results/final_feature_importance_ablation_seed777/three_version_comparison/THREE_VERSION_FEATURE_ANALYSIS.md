# 三版本 Feature Importance 與 Ablation

同一 UCI 99,343 次就醫／69,990 位病人、seed 777 病人互斥五折。HGB 均為 Raw + CCS；CatBoost 分別為 49 欄 Clinical、50 欄 CDC CatBoost Teacher、51 欄 MEPS 全疾病 Teacher。機率固定 50/50 融合。六指標為外層五折平均；Precision、Recall、F1 使用每折最高風險 10%。

## 三版本整體成績

| Version | PR_AUC_mean | AUROC_mean | Precision_mean | Recall_mean | F1_mean | Brier_mean |
| --- | --- | --- | --- | --- | --- | --- |
| Clinical-only | 0.247388 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 |
| CDC | 0.247640 | 0.683454 | 0.288520 | 0.253225 | 0.269722 | 0.095047 |
| MEPS All-Disease | 0.247526 | 0.683539 | 0.288721 | 0.253402 | 0.269911 | 0.095043 |

三個完整模型的 OOF 皆以 encounter、patient、fold、label 對齊，並重訓 CatBoost 檢查預測機率。詳細稽核在 `three_version_oof_audit.csv`。

## 同一批 5,000 筆測試就醫的 CatBoost TreeSHAP

每折以 seed 777 + fold×100，從同一外層測試列抽 1,000 筆。CatBoost 原生 SHAP 與 RawFormulaVal 相加核對，單位為 raw log-odds，不能當作機率或因果效應；本分析只解釋 CatBoost 分支。

### Clinical-only Top 15

| Rank | Feature | MeanAbsSHAP_logodds | Group |
| --- | --- | --- | --- |
| 1 | number_inpatient | 0.243861 | Other Clinical |
| 2 | discharge_disposition_id | 0.137111 | Other Clinical |
| 3 | diag_1 | 0.074689 | Raw ICD-9 |
| 4 | payer_code | 0.041853 | Other Clinical |
| 5 | diag_3 | 0.036883 | Raw ICD-9 |
| 6 | ccs_diag_3 | 0.033724 | CCS |
| 7 | number_emergency | 0.031832 | Other Clinical |
| 8 | insulin | 0.031593 | Other Clinical |
| 9 | number_diagnoses | 0.030207 | Other Clinical |
| 10 | age | 0.029624 | Other Clinical |
| 11 | diabetesMed | 0.028559 | Other Clinical |
| 12 | diag_2 | 0.024550 | Raw ICD-9 |
| 13 | medical_specialty | 0.023769 | Other Clinical |
| 14 | ccs_diag_2 | 0.023494 | CCS |
| 15 | num_medications | 0.022378 | Other Clinical |

### CDC Top 15

| Rank | Feature | MeanAbsSHAP_logodds | Group |
| --- | --- | --- | --- |
| 1 | number_inpatient | 0.249161 | Other Clinical |
| 2 | discharge_disposition_id | 0.144285 | Other Clinical |
| 3 | diag_1 | 0.072204 | Raw ICD-9 |
| 4 | payer_code | 0.041641 | Other Clinical |
| 5 | diag_3 | 0.034107 | Raw ICD-9 |
| 6 | ccs_diag_3 | 0.033892 | CCS |
| 7 | number_emergency | 0.031686 | Other Clinical |
| 8 | insulin | 0.031670 | Other Clinical |
| 9 | number_diagnoses | 0.030504 | Other Clinical |
| 10 | diabetesMed | 0.027142 | Other Clinical |
| 11 | age | 0.025747 | Other Clinical |
| 12 | medical_specialty | 0.023283 | Other Clinical |
| 13 | diag_2 | 0.023228 | Raw ICD-9 |
| 14 | ccs_diag_2 | 0.022577 | CCS |
| 15 | num_medications | 0.021253 | Other Clinical |

External features regardless of rank:

| Rank | Feature | MeanAbsSHAP_logodds |
| --- | --- | --- |
| 23 | cdc_poor_health | 0.007074 |

### MEPS All-Disease Top 15

| Rank | Feature | MeanAbsSHAP_logodds | Group |
| --- | --- | --- | --- |
| 1 | number_inpatient | 0.240628 | Other Clinical |
| 2 | discharge_disposition_id | 0.138839 | Other Clinical |
| 3 | diag_1 | 0.071946 | Raw ICD-9 |
| 4 | payer_code | 0.039963 | Other Clinical |
| 5 | meps_30d_teacher_risk | 0.038067 | External |
| 6 | diag_3 | 0.036178 | Raw ICD-9 |
| 7 | insulin | 0.032927 | Other Clinical |
| 8 | ccs_diag_3 | 0.032089 | CCS |
| 9 | number_emergency | 0.031127 | Other Clinical |
| 10 | diabetesMed | 0.029619 | Other Clinical |
| 11 | number_diagnoses | 0.028491 | Other Clinical |
| 12 | diag_2 | 0.023603 | Raw ICD-9 |
| 13 | medical_specialty | 0.022105 | Other Clinical |
| 14 | age | 0.022000 | Other Clinical |
| 15 | ccs_diag_2 | 0.021389 | CCS |

External features regardless of rank:

| Rank | Feature | MeanAbsSHAP_logodds |
| --- | --- | --- |
| 5 | meps_30d_teacher_risk | 0.038067 |
| 24 | meps_ccs_log_support | 0.009760 |

### 特徵群組 SHAP

| Version | Group | SumMeanAbsSHAP_logodds | Share_of_Total |
| --- | --- | --- | --- |
| Clinical-only | CCS | 0.070029 | 0.071351 |
| Clinical-only | Other Clinical | 0.775319 | 0.789957 |
| Clinical-only | Raw ICD-9 | 0.136122 | 0.138692 |
| CDC | CCS | 0.070217 | 0.071027 |
| CDC | External | 0.007074 | 0.007156 |
| CDC | Other Clinical | 0.781772 | 0.790785 |
| CDC | Raw ICD-9 | 0.129539 | 0.131033 |
| MEPS All-Disease | CCS | 0.066039 | 0.065635 |
| MEPS All-Disease | External | 0.047827 | 0.047534 |
| MEPS All-Disease | Other Clinical | 0.760561 | 0.755909 |
| MEPS All-Disease | Raw ICD-9 | 0.131727 | 0.130921 |

Raw ICD-9 為 `diag_1/2/3`；CCS 為 `ccs_diag_1/2/3`；External 為各版本附加欄位；其餘為 Other Clinical。群組份額是各欄平均絕對 SHAP 的總和比例。

## 真正重新訓練的特徵消融

A1–A4 對 Clinical 和 CDC 的 HGB、CatBoost 兩分支重新訓練；A5 刪除 CDC 後重用之前已訓練的 Clinical CatBoost。HGB 按原流程做病人互斥內層選參；CatBoost 固定原本由外層訓練資料決定的每折參數。CDC A2/A4 只刪主模型直接診斷碼，**保留** `cdc_poor_health` 原有的高血壓／高血脂 ICD-9 代理訊號；因此不等於完全移除所有診斷衍生資訊。MEPS A3/A4 既有實驗則重訓無 CCS 的 MEPS Teacher 並移除其 CCS support，兩者介入範圍不同，AP Drop 僅作描述性比較。原始 `number_diagnoses` 是 UCI 提供的診斷數量欄，並非由三個診斷碼欄即時計算，故保留。

| Ablation | Clinical-only AP Drop | CDC AP Drop | MEPS AP Drop |
| --- | --- | --- | --- |
| A1_no_number_inpatient | 0.026270 | 0.026388 | 0.026423 |
| A2_no_raw_diagnoses | 0.003030 | 0.003104 | 0.003005 |
| A3_no_ccs_diagnoses | 0.001706 | 0.002233 | 0.001908 |
| A4_no_raw_or_ccs_diagnoses | 0.008768 | 0.009573 | 0.009010 |
| External feature(s) | nan | 0.000252 | 0.000138 |

各版本對自身 Full 的 2,000 次病人分折配對 bootstrap：

| Control | Delta_PR_AUC | PR_AUC_CI95_Lower | PR_AUC_CI95_Upper |
| --- | --- | --- | --- |
| A1_no_number_inpatient | 0.026270 | 0.021000 | 0.031575 |
| A2_no_raw_diagnoses | 0.003030 | 0.001250 | 0.004944 |
| A3_no_ccs_diagnoses | 0.001706 | 0.000669 | 0.002929 |
| A4_no_raw_or_ccs_diagnoses | 0.008768 | 0.006229 | 0.011284 |

CDC：

| Control | Delta_PR_AUC | PR_AUC_CI95_Lower | PR_AUC_CI95_Upper |
| --- | --- | --- | --- |
| A1_no_number_inpatient | 0.026388 | 0.021189 | 0.031644 |
| A2_no_raw_diagnoses | 0.003104 | 0.001236 | 0.004916 |
| A3_no_ccs_diagnoses | 0.002233 | 0.001222 | 0.003314 |
| A4_no_raw_or_ccs_diagnoses | 0.009573 | 0.007019 | 0.012054 |
| A5_no_cdc_poor_health | 0.000252 | -0.000394 | 0.000796 |

MEPS：

| Control | Delta_PR_AUC | PR_AUC_CI95_Lower | PR_AUC_CI95_Upper |
| --- | --- | --- | --- |
| A1_no_number_inpatient | 0.026423 | 0.021275 | 0.031802 |
| A2_no_raw_diagnoses | 0.003005 | 0.001160 | 0.004994 |
| A3_no_ccs_diagnoses | 0.001908 | 0.000896 | 0.003076 |
| A4_no_raw_or_ccs_diagnoses | 0.009010 | 0.006490 | 0.011609 |
| A5_no_meps_teacher_risk | 0.000292 | -0.000278 | 0.000910 |
| A6_no_meps_ccs_log_support | 0.000537 | -0.000065 | 0.001123 |
| A7_no_meps_features | 0.000138 | -0.000487 | 0.000750 |

### 三版本直接配對比較

| Treatment | Control | Delta_PR_AUC | PR_AUC_CI95_Lower | PR_AUC_CI95_Upper |
| --- | --- | --- | --- | --- |
| CDC | Clinical-only | 0.000252 | -0.000394 | 0.000796 |
| MEPS All-Disease | Clinical-only | 0.000138 | -0.000487 | 0.000750 |
| MEPS All-Disease | CDC | -0.000114 | -0.000705 | 0.000587 |

版本間 AP Drop 的差異未做直接差中差 bootstrap，故不作統計優劣宣稱。SHAP 歸因與外部資料 AP 增益是不同問題；MEPS 與 CDC 對 Clinical 的 CI 若跨零，不能說已證實改善。

## English slide-ready text

- Three matched five-fold models share the same UCI cohort, HGB branch, and 50:50 fusion.
- CatBoost TreeSHAP compares the same 5,000 held-out encounters in raw log-odds.
- Retraining ablations quantify within-model AP changes; cross-version drop sizes are descriptive.

## 重現

```bash
cd /media/synology/G/314554044/diabetes_project
python scripts/experiments/run_three_version_feature_analysis.py --threads 8 --bootstrap 2000
```
