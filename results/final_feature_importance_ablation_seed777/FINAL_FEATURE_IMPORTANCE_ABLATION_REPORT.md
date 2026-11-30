# Final feature importance and ablation (seed 777)

UCI 99,343 encounters / 69,990 patients; patient-disjoint five outer folds. PR-AUC is sklearn average precision; six metrics are five-fold arithmetic means. Precision, recall, and F1 use the top 10% risk per outer fold. All paired intervals use 2,000 patient-within-fold bootstrap draws.

## Architecture and OOF verification

HGB receives 46 raw discharge fields plus 3 CCS diagnoses. CatBoost receives the same 49 UCI fields plus `meps_30d_teacher_risk` and `meps_ccs_log_support` (51 fields). Final risk is 0.5 × HGB + 0.5 × CatBoost, without recalibration. Saved A0/AP=0.247526; saved A7/AP=0.247388. Maximum refitted A0 CatBoost OOF probability difference: 0. A0 and A7 use verified prior OOF, not a test-time feature deletion.

## CatBoost TreeSHAP

Explanations use up to 1,000 held-out encounters per fold. Native CatBoost SHAP values sum to RawFormulaVal; units are raw log-odds, not probability. This explains the CatBoost branch only. The four groups are exactly: `diag_1/2/3`; `ccs_diag_1/2/3`; the two MEPS columns; all remaining input columns. Group shares sum mean absolute SHAP, not per-person causal effects.

| Rank | Feature | MeanAbsSHAP_logodds | Group |
| --- | --- | --- | --- |
| 1.000000 | number_inpatient | 0.240628 | Other clinical features |
| 2.000000 | discharge_disposition_id | 0.138839 | Other clinical features |
| 3.000000 | diag_1 | 0.071946 | Raw ICD-9 diagnoses |
| 4.000000 | payer_code | 0.039963 | Other clinical features |
| 5.000000 | meps_30d_teacher_risk | 0.038067 | MEPS external |
| 6.000000 | diag_3 | 0.036178 | Raw ICD-9 diagnoses |
| 7.000000 | insulin | 0.032927 | Other clinical features |
| 8.000000 | ccs_diag_3 | 0.032089 | CCS diagnoses |
| 9.000000 | number_emergency | 0.031127 | Other clinical features |
| 10.000000 | diabetesMed | 0.029619 | Other clinical features |
| 11.000000 | number_diagnoses | 0.028491 | Other clinical features |
| 12.000000 | diag_2 | 0.023603 | Raw ICD-9 diagnoses |
| 13.000000 | medical_specialty | 0.022105 | Other clinical features |
| 14.000000 | age | 0.022000 | Other clinical features |
| 15.000000 | ccs_diag_2 | 0.021389 | CCS diagnoses |

MEPS features regardless of rank:

| Rank | Feature | MeanAbsSHAP_logodds |
| --- | --- | --- |
| 5.000000 | meps_30d_teacher_risk | 0.038067 |
| 24.000000 | meps_ccs_log_support | 0.009760 |

Group attribution:

| Group | SumMeanAbsSHAP_logodds | Share_of_Total_MeanAbsSHAP |
| --- | --- | --- |
| CCS diagnoses | 0.066039 | 0.065635 |
| MEPS external | 0.047827 | 0.047534 |
| Other clinical features | 0.760561 | 0.755909 |
| Raw ICD-9 diagnoses | 0.131727 | 0.130921 |

## Retraining feature ablation

A1–A4 retrain both HGB and CatBoost. A5–A6 retrain CatBoost only; HGB is the saved full model. A7 reuses the previously trained no-MEPS CatBoost and must reproduce the clinical-only OOF. CatBoost retains the original outer-train-only selected hyperparameters in every variant; HGB repeats the original patient-disjoint inner validation and candidate selection. A2 removes raw diagnosis codes but retains their CCS representations and MEPS features. For A3/A4, removing CCS also removes `meps_ccs_log_support` and refits the MEPS teacher using only age, sex, race, and length of stay; this prevents CCS information returning through external features. `number_diagnoses` is a native UCI count, not computed from the three diagnosis code fields, and remains in A2–A4. Therefore these tests remove specified diagnosis code fields, not all possible diagnosis information. A3/A4 also change the teacher representation and should be interpreted as removing CCS and its descendants together. No UCI test labels enter tuning.

| Model | PR_AUC_mean | AUROC_mean | Precision_mean | Recall_mean | F1_mean | Brier_mean |
| --- | --- | --- | --- | --- | --- | --- |
| A0_full | 0.247526 | 0.683539 | 0.288721 | 0.253402 | 0.269911 | 0.095043 |
| A1_no_number_inpatient | 0.221102 | 0.659954 | 0.254683 | 0.223526 | 0.238090 | 0.096642 |
| A2_no_raw_diagnoses | 0.244521 | 0.680502 | 0.284391 | 0.249600 | 0.265862 | 0.095237 |
| A3_no_ccs_diagnoses | 0.245617 | 0.682625 | 0.286808 | 0.251722 | 0.268122 | 0.095152 |
| A4_no_raw_or_ccs_diagnoses | 0.238516 | 0.674403 | 0.279053 | 0.244917 | 0.260873 | 0.095602 |
| A5_no_meps_teacher_risk | 0.247233 | 0.683315 | 0.288520 | 0.253225 | 0.269722 | 0.095063 |
| A6_no_meps_ccs_log_support | 0.246988 | 0.683371 | 0.287613 | 0.252429 | 0.268875 | 0.095065 |
| A7_no_meps_features | 0.247388 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 |

AP drop is A0 minus each ablation; positive means the ablation performed worse.

| Treatment | Control | Delta_PR_AUC | PR_AUC_CI95_Lower | PR_AUC_CI95_Upper |
| --- | --- | --- | --- | --- |
| A0_full | A1_no_number_inpatient | 0.026423 | 0.021275 | 0.031802 |
| A0_full | A2_no_raw_diagnoses | 0.003005 | 0.001160 | 0.004994 |
| A0_full | A3_no_ccs_diagnoses | 0.001908 | 0.000896 | 0.003076 |
| A0_full | A4_no_raw_or_ccs_diagnoses | 0.009010 | 0.006490 | 0.011609 |
| A0_full | A5_no_meps_teacher_risk | 0.000292 | -0.000278 | 0.000910 |
| A0_full | A6_no_meps_ccs_log_support | 0.000537 | -0.000065 | 0.001123 |
| A0_full | A7_no_meps_features | 0.000138 | -0.000487 | 0.000750 |

## Ensemble component ablation (saved OOF, no retraining)

| Model | PR_AUC_mean | AUROC_mean | Precision_mean | Recall_mean | F1_mean | Brier_mean |
| --- | --- | --- | --- | --- | --- | --- |
| HGB_Raw_CCS | 0.239179 | 0.678333 | 0.284491 | 0.249688 | 0.265956 | 0.095470 |
| CatBoost_Raw_CCS | 0.246917 | 0.682729 | 0.285096 | 0.250219 | 0.266521 | 0.095059 |
| CatBoost_Raw_CCS_MEPS | 0.247298 | 0.682883 | 0.286002 | 0.251015 | 0.267369 | 0.095035 |
| Clinical_Ensemble | 0.247388 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 |
| MEPS_Ensemble | 0.247526 | 0.683539 | 0.288721 | 0.253402 | 0.269911 | 0.095043 |

| Treatment | Control | Delta_PR_AUC | PR_AUC_CI95_Lower | PR_AUC_CI95_Upper |
| --- | --- | --- | --- | --- |
| Clinical_Ensemble | HGB_Raw_CCS | 0.008209 | 0.006279 | 0.010162 |
| Clinical_Ensemble | CatBoost_Raw_CCS | 0.000471 | -0.001156 | 0.002284 |
| MEPS_Ensemble | CatBoost_Raw_CCS_MEPS | 0.000227 | -0.001465 | 0.002037 |
| MEPS_Ensemble | Clinical_Ensemble | 0.000138 | -0.000487 | 0.000750 |

## Clinical-only：完全沒有 External Data 的 SHAP 與消融

此版本的 HGB 與 CatBoost 均使用 46 個原始 UCI 欄位加上 3 個 CCS 診斷群組，固定 50:50 機率融合；**沒有 CDC、MEPS 或 CMS 特徵**。五折整體 AP 為 **0.247388**，其他五項指標見上方 `Clinical_Ensemble` 表格。CatBoost 分支原生 TreeSHAP 使用外層測試樣本，單位為 raw log-odds；前五名為 `number_inpatient`（0.243861）、`discharge_disposition_id`（0.137111）、`diag_1`（0.074689）、`payer_code`（0.041853）、`diag_3`（0.036883）。完整 [全域排名](three_version_comparison/shap_clinical.csv) 與 [各折排名](three_version_comparison/shap_clinical_only_by_fold.csv) 已保存。

下表為真正移除指定特徵後重新訓練兩個分支的結果。AP drop = Clinical-only Full − Ablation；區間來自 2,000 次 patient-within-fold 配對 bootstrap。

| Ablation | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier | AP drop | AP drop 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0.247388 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 | 0 | — |
| Remove `number_inpatient` | 0.221117 | 0.659844 | 0.254683 | 0.223526 | 0.238090 | 0.096634 | 0.026270 | [0.021000, 0.031575] |
| Remove raw diagnoses | 0.244358 | 0.680070 | 0.283082 | 0.248451 | 0.264638 | 0.095252 | 0.003030 | [0.001250, 0.004944] |
| Remove CCS diagnoses | 0.245682 | 0.682485 | 0.287714 | 0.252517 | 0.268969 | 0.095153 | 0.001706 | [0.000669, 0.002929] |
| Remove raw + CCS diagnoses | 0.238620 | 0.674466 | 0.279658 | 0.245447 | 0.261438 | 0.095595 | 0.008768 | [0.006229, 0.011284] |

以上四項 AP drop 的配對 95% CI 均大於零；這是特定重新訓練設定下的預測貢獻，並非因果效應。完整 [消融指標](three_version_comparison/clinical_ablation_summary.csv) 與 [配對區間](three_version_comparison/clinical_ablation_paired_bootstrap.csv) 已保存。

## CDC CatBoost Teacher：SHAP 與消融補充

CDC 版本的完整分析另存於 [三版本比較報告](three_version_comparison/THREE_VERSION_FEATURE_ANALYSIS.md)；下列數字皆使用相同的 99,343 筆 UCI 隊列、seed 777 病人互斥五折，以及每折最高風險 10% 的分類規則。HGB 為 Raw + CCS 臨床模型；CDC CatBoost 額外使用由 **CatBoost Teacher** 產生的 `cdc_poor_health`，兩分支固定 50:50 機率融合。

| Model | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clinical-only ensemble | 0.247388 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 |
| CDC ensemble | 0.247640 | 0.683454 | 0.288520 | 0.253225 | 0.269722 | 0.095047 |

CDC CatBoost 分支的原生 TreeSHAP 以相同的外層測試樣本計算，每折最多 1,000 筆，共最多 5,000 筆；歸因單位是 **raw log-odds**。前五名依平均絕對 SHAP 排序為 `number_inpatient`（0.249161）、`discharge_disposition_id`（0.144285）、`diag_1`（0.072204）、`payer_code`（0.041641）和 `diag_3`（0.034107）。外部特徵 `cdc_poor_health` 為第 **23** 名（0.007074）。完整 [CDC 全域排名](three_version_comparison/shap_cdc.csv)、[各折排名](three_version_comparison/shap_cdc_by_fold.csv) 與 [三版本比較圖](three_version_comparison/shap_three_models.png) 已保存。

移除 `cdc_poor_health` 後，CDC ensemble 的 AP 回到 Clinical-only 的 0.247388；AP drop 為 **0.000252**，2,000 次病人分折配對 bootstrap 95% CI 為 **[−0.000394, 0.000796]**。因此 CDC 特徵具有 SHAP 歸因，但其整體 AP 增益尚無統計支持。CDC 其他重新訓練的特徵消融與區間見上述三版本比較報告。

## Limitations

SHAP attribution is neither causal effect nor retraining ablation. Small AP differences should be read with paired intervals; intervals were not adjusted for multiple comparisons. The MEPS teacher uses externally labeled events and cannot establish that its signal transports causally to UCI. A3/A4 are broader than deleting one column because CCS-dependent MEPS features must also be changed.

## English slide-ready summary

- Full MEPS ensemble: five-fold AP 0.2475; clinical-only ensemble: 0.2474.
- TreeSHAP ranks held-out CatBoost features in raw log-odds; feature removal is assessed separately by retraining.
- Patient-level paired bootstrap intervals quantify AP changes under the fixed five-fold split.

## Reproduce

```bash
cd /media/synology/G/314554044/diabetes_project
python scripts/experiments/run_final_feature_importance_ablation.py --threads 8 --bootstrap 2000 --shap-sample 1000
```
