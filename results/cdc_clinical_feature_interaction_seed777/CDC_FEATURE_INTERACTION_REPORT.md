# CDC 與臨床特徵使用方式：探索性分析

同一 UCI 99,343 次就醫／69,990 位病人，seed 777 病人互斥五折。HGB 保持 Raw + CCS，CatBoost 分別使用 49 個臨床欄位或再加 CDC CatBoost Teacher score。兩分支固定 50:50 融合；Precision、Recall、F1 使用每折最高風險 10%。

## 既有 OOF 稽核

Clinical-only 五折平均 AP: 0.247388；CDC 五折平均 AP: 0.247640。Encounter、patient、fold、label 完全對齊。CDC Teacher 為 CatBoost，其輸入欄位不包含 number_inpatient 或 discharge_disposition_id。

## A. 配對 TreeSHAP

每折從相同 1,000 筆外層測試就醫計算 CatBoost 原生 SHAP。單位為 raw log-odds，不能當作機率或因果效應。差值為 CDC 減 Clinical-only。normalized share 為該特徵平均絕對 SHAP 除以所有特徵平均絕對 SHAP 總和。

| Feature | Clinical_MeanAbsSHAP | CDC_MeanAbsSHAP | Delta_MeanAbsSHAP | Clinical_Share | CDC_Share | Delta_Share | Folds_Positive | Relative_Change_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| discharge_disposition_id | 0.137111 | 0.144285 | 0.007174 | 0.139711 | 0.145973 | 0.006262 | 4 | 5.232066 |
| payer_code | 0.041853 | 0.041641 | -0.000212 | 0.042633 | 0.042104 | -0.000529 | 2 | -0.505886 |
| number_inpatient | 0.243861 | 0.249161 | 0.005300 | 0.248419 | 0.252133 | 0.003714 | 4 | 2.173360 |
| diag_1 | 0.074689 | 0.072204 | -0.002484 | 0.076154 | 0.073024 | -0.003130 | 3 | -3.326278 |
| diag_3 | 0.036883 | 0.034107 | -0.002777 | 0.037554 | 0.034480 | -0.003074 | 0 | -7.527932 |
| ccs_diag_1 | 0.012811 | 0.013748 | 0.000937 | 0.013079 | 0.013894 | 0.000815 | 3 | 7.315094 |

病人分折配對 bootstrap 95% CI；全特徵與逐折資料見 CSV。

| Feature | Delta_MeanAbsSHAP | CI95_Lower | CI95_Upper | FractionPositive | BootstrapReplicates | ResamplingUnit |
| --- | --- | --- | --- | --- | --- | --- |
| discharge_disposition_id | 0.007174 | 0.006644 | 0.007705 | 1.000000 | 2000 | patient within fold |
| payer_code | -0.000212 | -0.000472 | 0.000046 | 0.057500 | 2000 | patient within fold |
| number_inpatient | 0.005300 | 0.004855 | 0.005735 | 1.000000 | 2000 | patient within fold |
| diag_1 | -0.002484 | -0.002805 | -0.002137 | 0.000000 | 2000 | patient within fold |
| diag_3 | -0.002777 | -0.003024 | -0.002537 | 0.000000 | 2000 | patient within fold |
| ccs_diag_1 | 0.000937 | 0.000701 | 0.001158 | 1.000000 | 2000 | patient within fold |
| __TOTAL__ | 0.007133 | 0.005799 | 0.008572 | 1.000000 | 2000 | patient within fold |

## B. 模型內交互作用

使用 CatBoost native Interaction strength，並非 SHAP interaction values。SHAP dependence 圖亦屬模型內描述，不能單獨證明風險排序改善。

| Pair | Mean_Strength | SD_Strength | Folds_Reported | Rank | Method |
| --- | --- | --- | --- | --- | --- |
| cdc_poor_health × number_emergency | 0.228486 | 0.096607 | 5 | 90 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × num_medications | 0.154985 | 0.078544 | 5 | 165 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × discharge_disposition_id | 0.125890 | 0.042725 | 5 | 212 | CatBoost Interaction strength, not SHAP interaction values |
| admission_source_id × cdc_poor_health | 0.099453 | 0.110604 | 5 | 253 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × number_inpatient | 0.087927 | 0.052204 | 5 | 292 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × num_lab_procedures | 0.079976 | 0.030045 | 5 | 315 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × diag_3 | 0.077199 | 0.061778 | 4 | 326 | CatBoost Interaction strength, not SHAP interaction values |
| ccs_diag_1 × cdc_poor_health | 0.074266 | 0.070209 | 5 | 337 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × time_in_hospital | 0.066857 | 0.026416 | 5 | 371 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × payer_code | 0.062977 | 0.038172 | 5 | 390 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × medical_specialty | 0.060005 | 0.046576 | 5 | 407 | CatBoost Interaction strength, not SHAP interaction values |
| admission_type_id × cdc_poor_health | 0.051384 | 0.012817 | 5 | 446 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × diag_1 | 0.049799 | 0.034005 | 5 | 458 | CatBoost Interaction strength, not SHAP interaction values |
| A1Cresult × cdc_poor_health | 0.048656 | 0.065332 | 5 | 464 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × diag_2 | 0.048312 | 0.026745 | 5 | 466 | CatBoost Interaction strength, not SHAP interaction values |
| age × cdc_poor_health | 0.047115 | 0.020443 | 5 | 474 | CatBoost Interaction strength, not SHAP interaction values |
| acarbose × cdc_poor_health | 0.043182 | 0.049070 | 3 | 501 | CatBoost Interaction strength, not SHAP interaction values |
| ccs_diag_2 × cdc_poor_health | 0.041378 | 0.051139 | 5 | 514 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × number_diagnoses | 0.040533 | 0.027846 | 4 | 522 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × number_outpatient | 0.038495 | 0.021919 | 5 | 529 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × insulin | 0.033158 | 0.019150 | 4 | 564 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × nateglinide | 0.032420 | 0.050992 | 3 | 567 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × glimepiride | 0.031102 | 0.006789 | 3 | 576 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × race | 0.027473 | 0.024122 | 5 | 597 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × metformin | 0.026866 | 0.015422 | 5 | 602 | CatBoost Interaction strength, not SHAP interaction values |
| ccs_diag_3 × cdc_poor_health | 0.026168 | 0.015800 | 4 | 606 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × tolazamide | 0.024609 | 0.016714 | 3 | 616 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × max_glu_serum | 0.023126 | 0.028856 | 5 | 632 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × pioglitazone | 0.022654 | 0.020036 | 4 | 634 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × glipizide | 0.019749 | 0.018027 | 5 | 651 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × glyburide | 0.018546 | 0.017851 | 4 | 666 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × gender | 0.015248 | 0.013130 | 4 | 697 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × num_procedures | 0.013877 | 0.008281 | 3 | 708 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × rosiglitazone | 0.009723 | 0.011332 | 3 | 716 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × repaglinide | 0.008438 | 0.005716 | 3 | 722 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × glyburide-metformin | 0.008298 | 0.003356 | 3 | 723 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × miglitol | 0.007011 | — | 1 | 728 | CatBoost Interaction strength, not SHAP interaction values |
| cdc_poor_health × chlorpropamide | 0.004302 | — | 1 | 740 | CatBoost Interaction strength, not SHAP interaction values |

## C. 重新訓練特徵消融

Full 與 No_number_inpatient 重用已驗證 OOF；另外兩組真正重訓 HGB 與 CatBoost。HGB 在外層訓練資料內做病人互斥內層選參；CatBoost 固定原外層訓練選得參數。

| Version | Ablation | PR_AUC_mean | PR_AUC_std | AUROC_mean | AUROC_std | Precision_mean | Precision_std | Recall_mean | Recall_std | F1_mean | F1_std | Brier_mean | Brier_std | AP_Drop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clinical-only | Full | 0.247388 | 0.005828 | 0.683406 | 0.006215 | 0.288016 | 0.008589 | 0.252783 | 0.007480 | 0.269252 | 0.007996 | 0.095055 | 0.000276 | 0.000000 |
| Clinical-only | No_number_inpatient | 0.221117 | 0.007468 | 0.659844 | 0.005609 | 0.254683 | 0.009198 | 0.223526 | 0.008003 | 0.238090 | 0.008559 | 0.096634 | 0.000302 | 0.026270 |
| Clinical-only | No_discharge_disposition_id | 0.214166 | 0.002656 | 0.661370 | 0.003360 | 0.252064 | 0.003727 | 0.221230 | 0.003234 | 0.235643 | 0.003463 | 0.096861 | 0.000106 | 0.033222 |
| Clinical-only | No_both | 0.180350 | 0.004177 | 0.633790 | 0.005687 | 0.212286 | 0.007267 | 0.186317 | 0.006361 | 0.198456 | 0.006784 | 0.098512 | 0.000207 | 0.067038 |
| CDC | Full | 0.247640 | 0.005811 | 0.683454 | 0.006215 | 0.288520 | 0.008335 | 0.253225 | 0.007252 | 0.269722 | 0.007756 | 0.095047 | 0.000270 | 0.000000 |
| CDC | No_number_inpatient | 0.221251 | 0.007309 | 0.659552 | 0.005647 | 0.254079 | 0.010536 | 0.222996 | 0.009174 | 0.237525 | 0.009808 | 0.096635 | 0.000306 | 0.026388 |
| CDC | No_discharge_disposition_id | 0.214658 | 0.002820 | 0.661386 | 0.003227 | 0.251662 | 0.003638 | 0.220876 | 0.003144 | 0.235266 | 0.003373 | 0.096850 | 0.000110 | 0.032982 |
| CDC | No_both | 0.180226 | 0.004423 | 0.633784 | 0.005769 | 0.211178 | 0.007091 | 0.185345 | 0.006189 | 0.197420 | 0.006609 | 0.098515 | 0.000211 | 0.067414 |

同一次 patient-within-fold bootstrap 保留四組模型的配對結構，直接計算 Difference-in-AP-Drop = CDC AP drop 減 Clinical-only AP drop。

| Comparison | Observed | CI95_Lower | CI95_Upper | FractionPositive | BootstrapReplicates | ResamplingUnit |
| --- | --- | --- | --- | --- | --- | --- |
| Clinical-only|No_number_inpatient|AP_Drop | 0.026270 | 0.021221 | 0.031683 | 1.000000 | 2000 | patient within fold |
| Clinical-only|No_discharge_disposition_id|AP_Drop | 0.033222 | 0.028481 | 0.038183 | 1.000000 | 2000 | patient within fold |
| Clinical-only|No_both|AP_Drop | 0.067038 | 0.060154 | 0.073483 | 1.000000 | 2000 | patient within fold |
| CDC|No_number_inpatient|AP_Drop | 0.026388 | 0.021363 | 0.031775 | 1.000000 | 2000 | patient within fold |
| CDC|No_discharge_disposition_id|AP_Drop | 0.032982 | 0.028229 | 0.037863 | 1.000000 | 2000 | patient within fold |
| CDC|No_both|AP_Drop | 0.067414 | 0.060481 | 0.073898 | 1.000000 | 2000 | patient within fold |
| No_number_inpatient|Difference_in_AP_Drop | 0.000118 | -0.000708 | 0.000904 | 0.553500 | 2000 | patient within fold |
| No_discharge_disposition_id|Difference_in_AP_Drop | -0.000239 | -0.000956 | 0.000506 | 0.272500 | 2000 | patient within fold |
| No_both|Difference_in_AP_Drop | 0.000375 | -0.000419 | 0.001056 | 0.785000 | 2000 | patient within fold |

## D. 風險排序

排名與 Top 10% 篩選以 encounter 為單位；bootstrap 以 patient 為單位。

| Fold | Encounters | Top10_Size | Overlap | Overlap_Fraction | Entered | Exited | Entered_TP | Entered_FP | Exited_TP | Exited_FP | Entered_Positive_Rate | Exited_Positive_Rate | Net_TP_Change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 19869.000000 | 1986 | 1923.000000 | 0.968278 | 63.000000 | 63.000000 | 15.000000 | 48.000000 | 12.000000 | 51.000000 | 0.238095 | 0.190476 | 3 |
| 2 | 19869.000000 | 1986 | 1930.000000 | 0.971803 | 56.000000 | 56.000000 | 12.000000 | 44.000000 | 11.000000 | 45.000000 | 0.214286 | 0.196429 | 1 |
| 3 | 19868.000000 | 1986 | 1927.000000 | 0.970292 | 59.000000 | 59.000000 | 10.000000 | 49.000000 | 8.000000 | 51.000000 | 0.169492 | 0.135593 | 2 |
| 4 | 19869.000000 | 1986 | 1928.000000 | 0.970796 | 58.000000 | 58.000000 | 13.000000 | 45.000000 | 12.000000 | 46.000000 | 0.224138 | 0.206897 | 1 |
| 5 | 19868.000000 | 1986 | 1926.000000 | 0.969789 | 60.000000 | 60.000000 | 8.000000 | 52.000000 | 10.000000 | 50.000000 | 0.133333 | 0.166667 | -2 |
| Mean | 19868.600000 | 1986 | 1926.800000 | 0.970191 | 59.200000 | 59.200000 | 11.600000 | 47.600000 | 10.600000 | 48.600000 | 0.195869 | 0.179212 | 1 |

| Comparison | Observed | CI95_Lower | CI95_Upper | FractionPositive | BootstrapReplicates | ResamplingUnit |
| --- | --- | --- | --- | --- | --- | --- |
| CDC_minus_Clinical_Top10_Precision | 0.000504 | -0.001413 | 0.002910 | 0.728500 | 2000 | patient within fold |

## 解讀限制

子群比較、特徵 SHAP 與交互作用均屬探索性。95% CI 未做多重比較校正。即使 Difference-in-AP-Drop CI 大於零，也只能說 CDC 版本移除該特徵的效能損失較大，不能證明 CDC 造成預測改善。CDC 對整體 AP 的已保存配對增益為 0.000252，95% CI [-0.000394, 0.000796]，包含零。

## 重現

cd /media/synology/G/314554044/diabetes_project
python scripts/experiments/run_cdc_clinical_feature_interaction.py --threads 8 --bootstrap 2000
