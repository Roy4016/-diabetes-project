# 最終方法與文獻復現基線之配對比較

## 實驗設定與 OOF 對齊

UCI 糖尿病 99,343 次就醫／69,990 位病人，seed 777、五折病人互斥。所有模型在同一 encounter、patient、label 與 outer fold 上比較，OOF 機率均為外層測試折預測。AP = sklearn average_precision_score；Precision、Recall、F1 使用每折最高風險 10%；各指標為五折算術平均。Pooled OOF AP 另列，不混作五折平均。

| Model | Rows | Unique_Patients | Duplicate_Encounters | Missing_Encounters | Extra_Encounters | Encounter_Patient_Label_Fold_Exact_Match |
| --- | --- | --- | --- | --- | --- | --- |
| Salim XGBoost | 99343 | 69990 | 0 | 0 | 0 | True |
| Rajpoot HGB | 99343 | 69990 | 0 | 0 | 0 | True |
| Raw+CCS CatBoost | 99343 | 69990 | 0 | 0 | 0 | True |
| Clinical-only Ensemble | 99343 | 69990 | 0 | 0 | 0 | True |
| Final MEPS Ensemble | 99343 | 69990 | 0 | 0 | 0 | True |
| CDC Ensemble | 99343 | 69990 | 0 | 0 | 0 | True |

## 六項五折平均指標

| Model | PR_AUC_mean | PR_AUC_std | AUROC_mean | Precision_mean | Recall_mean | F1_mean | Brier_mean | Pooled_OOF_PR_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Salim XGBoost | 0.211323 | 0.003056 | 0.659999 | 0.248640 | 0.218225 | 0.232442 | 0.096990 | 0.209700 |
| Rajpoot HGB | 0.228703 | 0.002883 | 0.671776 | 0.272004 | 0.238729 | 0.254282 | 0.096042 | 0.227821 |
| Raw+CCS CatBoost | 0.246917 | 0.005892 | 0.682729 | 0.285096 | 0.250219 | 0.266521 | 0.095059 | 0.245780 |
| Clinical-only Ensemble | 0.247388 | 0.005828 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 | 0.245871 |
| Final MEPS Ensemble | 0.247526 | 0.005591 | 0.683539 | 0.288721 | 0.253402 | 0.269911 | 0.095043 | 0.246085 |
| CDC Ensemble | 0.247640 | 0.005811 | 0.683454 | 0.288520 | 0.253225 | 0.269722 | 0.095047 | 0.246090 |

## 事先指定的四項 AP 比較

差值方向為 Proposed Final MEPS 減各 baseline；相對改善百分比以 baseline AP 為分母。每折內以 patient 有放回抽樣，保留其所有 encounters；同一次抽樣套用所有模型。每次重算各折 AP，再取五折平均差。重複 patient 的 encounters 以抽樣權重計入 AP；加權實作與 sklearn average_precision_score 的 sample_weight 公式一致。95% CI 為 percentile 區間。四個事先指定主要 AP 比較另提供 Bonferroni 98.75% 同時區間，作多重比較敏感度分析。

| Comparison | Observed_Difference | Relative_AP_Improvement_pct | CI95_Lower | CI95_Upper | CI98_75_Lower_Bonferroni | CI98_75_Upper_Bonferroni | Successful_Replicates | Failed_Attempts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Final MEPS Ensemble - Salim XGBoost | 0.036203 | 17.131595 | 0.031496 | 0.041059 | 0.030137 | 0.043079 | 2000 | 0 |
| Final MEPS Ensemble - Rajpoot HGB | 0.018822 | 8.230044 | 0.015637 | 0.022157 | 0.014667 | 0.023309 | 2000 | 0 |
| Final MEPS Ensemble - Raw+CCS CatBoost | 0.000609 | 0.246637 | -0.001039 | 0.002425 | -0.001801 | 0.002944 | 2000 | 0 |
| Final MEPS Ensemble - Clinical-only Ensemble | 0.000138 | 0.055691 | -0.000479 | 0.000755 | -0.000652 | 0.000873 | 2000 | 0 |

其餘輔助 AP 比較及 AUROC、F1、Brier 配對區間存於 final_sota_paired_bootstrap.csv。Brier 越低越好，其負差表示 Proposed 的 Brier 較低。

## 各折差值與方向

| Fold | Final MEPS Ensemble - Salim XGBoost | Final MEPS Ensemble - Rajpoot HGB | Final MEPS Ensemble - Raw+CCS CatBoost | Final MEPS Ensemble - Clinical-only Ensemble |
| --- | --- | --- | --- | --- |
| 1 | 0.037750 | 0.022643 | -0.002782 | -0.000625 |
| 2 | 0.026214 | 0.012898 | 0.001408 | 0.000856 |
| 3 | 0.038634 | 0.015151 | 0.002414 | 0.000551 |
| 4 | 0.042155 | 0.029863 | 0.002615 | 0.000348 |
| 5 | 0.036261 | 0.013556 | -0.000610 | -0.000441 |

## 公平性與解讀

Salim XGBoost 對應 unweighted、5 outer / 3 inner patient-disjoint AUROC 選參版本（AP 約 0.211323）。其 run.json 明載論文未公開精確的 55 特徵映射及完整 grid，因此是 paper-derived approximation，不應稱為逐項完全相同的原論文重現。先前 weighted XGBoost（AP 約 0.210817）屬另一版本，未混入本比較。Rajpoot HGB 使用真正的 bhuvan_hgb 固定文獻式設定（AP 約 0.228703），不是本專題 CCS HGB。不同模型的前處理、特徵與調參預算並不相同；文獻復現比較與我們自己的組件對照應分開理解。

固定五折與本隊列下，Final MEPS 對兩個 reproduced literature baselines 的 AP 改善具有 95% 配對 bootstrap 支持。
四項主要比較的 Bonferroni 98.75% 區間仍支持上述兩個文獻比較。
這不代表在其他醫院、年代或未見資料上保證優於所有 SOTA。Bootstrap 成功 2000 次、失敗抽樣 0 次。

## English PPT-ready key findings

- The final MEPS ensemble achieved a five-fold mean AP of 0.2475 on matched patient-disjoint folds.
- Paired patient bootstrap supports higher AP than both reproduced literature baselines; this persists under four-comparison Bonferroni sensitivity intervals.
- Its small AP difference versus the clinical-only ensemble is not supported by the paired interval.

## 重現

cd /media/synology/G/314554044/diabetes_project
OPENBLAS_NUM_THREADS=1 python scripts/experiments/analyze_final_sota_comparison.py --bootstrap 2000 --seed 777
