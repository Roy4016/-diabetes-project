# 專題

糖尿病 30 天再住院預測

本專題以 UCI 糖尿病住院資料預測出院後 30 天內再住院，並檢驗真實外部資料能否改善預測。主要指標是 **PR-AUC (Average Precision, AP)**：程式使用 `sklearn.metrics.average_precision_score`，與以梯形法積分 PR 曲線的數值可能不同。AUROC、F1、Brier 為輔助指標。以下數字均取自 `results/` 或 `logs/` 中已完成的執行紀錄；尚未執行的程式不列為結果。完整方法、所有已保存指標、論文復現、SHAP 與比較限制見 [實驗結果總報告](RESULTS_ANALYSIS.md)。

## 目前結論

- **沒有接外部病人資料的固定 50/50 融合中，最高五折平均 AP 是 CCS HGB＋原始 ICD-9 與 CCS 並用的 CatBoost：0.247388**；與原始 ICD-9 CatBoost 融合的 0.247374 相差 +0.000014，病人配對 bootstrap 95% CI 跨零。另以同一組 OOF 探索固定 HGB/CatBoost **30/70** 得到 AP **0.248238**，但權重是在測試折結果中比較，尚不能當成獨立驗證的最佳權重。[CCS CatBoost](results/ccs_catboost_5fold_seed777/summary.csv)｜[權重對照](results/hgb_catboost_blend_weights_baseline_seed777/summary.csv)
- **最終外部資料採用全疾病 MEPS 30 天 Teacher**：它把 `meps_30d_teacher_risk` 與 `meps_ccs_log_support` 兩欄加入 CCS CatBoost，再與 CCS HGB 50/50 融合。五折平均 AP **0.247526**，相同無 MEPS 基線 **0.247388**（ΔAP +0.000138；病人配對 95% CI **[-0.000494, +0.000712]**）。採用理由是 MEPS 標籤由實際 30 天再住院事件日期推得，與研究問題較接近；**不能宣稱 AP 已有可靠提升**。[結果](results/meps_all_disease_30d_transfer_seed777/summary.csv)｜[配對比較](results/meps_all_disease_30d_transfer_seed777/paired_ap_bootstrap.csv)
- **新版單來源對照**：CDC 以 CatBoost Teacher 輸出 **1 欄**，CMS 輸出疾病彙總率與映射旗標 **2 欄**，全疾病 MEPS 輸出 Teacher 風險與 CCS 支持度 **2 欄**。同架構 CCS HGB＋CCS CatBoost 的 AP 分別為 CDC **0.247640**、CMS **0.247473**、MEPS **0.247526**，各自對無外部資料基線的配對 CI 均跨零。CDC 的點估計稍高於 MEPS，不能據此認定方法排序。[完整接法與六項指標](RESULTS_ANALYSIS.md#最終-external-data-單來源接法cdc-1-欄meps-2-欄cms-2-欄)
- 跨三個 seed 的 HGB＋XGBoost 機率平均實驗中，**有 MEPS** 的 pooled OOF AP 為 0.238312，**無外部資料** 為 0.237798，差 +0.000514（病人 bootstrap 95% CI +0.000108 至 +0.000924）。這是不同於上項的「先跨 seed 平均預測，再計算 pooled AP」，不能與五折平均 AP 混排。[結果](results/meps_hgb_xgb_ensemble/summary.csv)｜[配對比較](results/meps_hgb_xgb_ensemble/patient_bootstrap.csv)
- 使用者提供的 Rajpoot (2026) 圖片報告 **20% held-out test AP 0.237**，樣本為 99,340 encounters／69,987 patients；不能直接與本專題五折比較。後續已在相同 99,343 筆與 seed 777 五折上重跑 Rajpoot HGB 復現（AP **0.228703**）並完成同折配對比較，見下方「最新實驗」。

最終簡報的外部資料流程如下；特徵數只計新增到 CatBoost 的欄位，三組都可與未接收外部特徵的 CCS HGB 做 50/50 機率融合。**最終採用 MEPS 單來源**；下方舊三來源聯合結果留作歷史比較。

| 來源 | 新增外部特徵 | 資料對齊方式 |
|---|---|---|
| CDC BRFSS：1 欄 | `cdc_poor_health` | 糖尿病受訪者的自評健康標籤訓練 **CatBoost Teacher**，以 UCI 年齡、性別及 ICD-9 高血壓／高血脂代理值推論 |
| MEPS 2008–2012 全疾病：2 欄 | `meps_30d_teacher_risk`, `meps_ccs_log_support` | 用實際事件日期推得的 30 天再住院標籤訓練 CatBoost Teacher，再以年齡、性別、種族、住院日數與 CCS 群組對齊 UCI |
| CMS HRRP：2 欄 | `cms_readmission_rate`, `cms_mapped` | 四類全國疾病別再住院率只按 UCI 主要診斷 CCS 比對；未命中填 `-1`、`0` |

三個新版來源的**單獨、兩兩及三來源 CatBoost 組合均已完成**；三來源 50/50 融合 AP **0.247521**，相對同架構無外部資料基線 +0.000133，病人配對 95% CI **[-0.000445, +0.000711]**。這些組合目前作延伸對照；最終簡報仍以 MEPS 單來源 50/50 為預先指定的外部方法。詳細公式、缺值處理、六項指標與配對 CI 見 [結果總報告](RESULTS_ANALYSIS.md#最終-external-data-單來源接法cdc-1-欄meps-2-欄cms-2-欄)及[新版組合結果](results/final_external_combinations_catboost_seed777/summary.csv)。

從早期 CDC XGBoost 健康代理分數、MEPS 年度利用率／CCS 統計／預訓練與 Joint NN，到目前 CDC CatBoost Teacher、MEPS 全疾病 30 天 Teacher、CMS 四疾病國家率，**每種接法使用的標籤、對應 UCI 欄位、新增特徵與接收模型**已統整於[外部資料接法演進](RESULTS_ANALYSIS.md#external-data-接法演進來源對齊與模型輸入)。NHANES 雙來源屬歷史對照；HCUPnet 尚無可核對的正式五折模型結果。

## 最新實驗：最終模型、消融與可靠度

以下均沿用 99,343 次就醫、69,990 位病人、seed 777 的相同病人互斥五折；AP 是五折平均，Precision／Recall／F1 依各折最高風險 10% 計算。

| 模型 | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Salim-style XGBoost（論文啟發式近似復現） | 0.211323 | 0.659999 | 0.248640 | 0.218225 | 0.232442 | 0.096990 |
| Rajpoot HGB 復現 | 0.228703 | 0.671776 | 0.272004 | 0.238729 | 0.254282 | 0.096042 |
| Raw＋CCS CatBoost | 0.246917 | 0.682729 | 0.285096 | 0.250219 | 0.266521 | 0.095059 |
| Clinical-only HGB＋CatBoost 50/50 | 0.247388 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 |
| **最終 MEPS HGB＋CatBoost 50/50** | 0.247526 | **0.683539** | **0.288721** | **0.253402** | **0.269911** | **0.095043** |
| CDC HGB＋CatBoost 50/50 | **0.247640** | 0.683454 | 0.288520 | 0.253225 | 0.269722 | 0.095047 |

最終 MEPS 相對 Salim-style XGBoost 與 Rajpoot HGB 的配對 ΔAP 分別為 **+0.036203**（95% CI **[+0.031496, +0.041059]**）及 **+0.018822**（**[+0.015637, +0.022157]**）；四組預定比較的 Bonferroni 敏感度區間仍為正。相對 Clinical-only 的 **+0.000138** 則跨零。這支持在本隊列、同折協定下優於兩個**文獻復現基線**，不代表外部資料本身已有可靠增益。[完整配對報告](results/final_sota_comparison_seed777/FINAL_SOTA_COMPARISON_REPORT.md)。

最終 MEPS CatBoost 的 TreeSHAP 前五名是 `number_inpatient`、`discharge_disposition_id`、`diag_1`、`payer_code`、`meps_30d_teacher_risk`；MEPS 另一欄 `meps_ccs_log_support` 排第 24。對完整 MEPS Ensemble 重新訓練消融後，移除過去住院次數、原始診斷碼、CCS 診斷群的 AP 分別下降 **0.026423／0.003005／0.001908**；兩個 MEPS 欄位全部移除則下降 **0.000138**。SHAP 解釋 CatBoost 分支的模型使用情形；消融以完整融合模型作對照。[最終特徵報告](results/final_feature_importance_ablation_seed777/FINAL_FEATURE_IMPORTANCE_ABLATION_REPORT.md)。

新版三版本校準分析使用原始 OOF 機率。Clinical-only／CDC／MEPS 的五折平均 **Brier** 為 **0.095055／0.095047／0.095043**，10 等頻箱 **ECE** 為 **0.007626／0.007126／0.007446**。外部版本相對 Clinical-only 的 Brier 與 ECE 配對 95% CI 均跨零；三者最高風險 10% 的實際再住院率皆高於平均預測機率約 **0.015–0.016**。[新版校準報告](results/final_calibration_three_versions_seed777/FINAL_CALIBRATION_REPORT.md)。

以既有同折 OOF 探索融合權重時，Clinical-only 的 **HGB/CatBoost 30/70** AP 為 **0.248238**，MEPS 版為 **0.248453**；這個固定比例是看過外層測試結果後提出，不能作獨立選參證據。[權重探索](results/hgb_catboost_blend_weights_baseline_seed777/summary.csv)。後續改用**每個外層訓練折內的患者互斥 validation**，從 HGB 權重 0.0–1.0（間隔 0.1）按 AP 選比例，再套用已保存的外層測試 OOF：Clinical-only 選出 30/70、20/80、30/70、30/70、30/70，五折 AP **0.248138**；MEPS 選出 40/60、20/80、30/70、30/70、40/60，五折 AP **0.248302**。對固定 50/50 的病人分折配對 ΔAP 分別為 **+0.000750**（95% CI **[−0.000139, +0.001575]**）與 **+0.000776**（**[+0.000015, +0.001528]**）。MEPS 的名義區間僅略高於零；MEPS 與 Clinical-only 都採驗證集選比例時，差 **+0.000164**（**[−0.000606, +0.001032]**），仍無外部資料增益的可靠證據。這是後續探索性選權重分析，正式預先指定的 50/50 結果仍保留。[六指標與逐折權重](results/validation_selected_ensemble_seed777/summary.csv)｜[配對 Bootstrap](results/validation_selected_ensemble_seed777/paired_ap_bootstrap.csv)。

## 資料與評估口徑

| 資料／資源 | 在專題中的用途 | 注意 |
|---|---|---|
| UCI 糖尿病住院資料 | 主要預測資料；五折流程使用 99,343 筆、69,990 位病人，30 天再住院率約 11.39% | 同一病人不能跨訓練與測試折 |
| MEPS | **真實外部病人資料**；年度追蹤、住院／急診事件與疾病紀錄 | 2008–2024 年度表有 45,436 person-years、21,176 個連續年度配對；2008–2012 全疾病住院事件中，13,178 筆具有可確定的 30 天標籤（9,672 人、1,215 正例） |
| CDC BRFSS | 真實外部調查資料，用來估計人口群健康風險或訓練編碼器 | 沒有 UCI 的 30 天再住院標籤 |
| CMS HRRP | 四類疾病的全國彙總 30 天再住院率，依主要診斷 CCS 對齊 UCI | 只覆蓋 16,413／99,343 筆（16.5%），不是患者級外部資料 |
| NHANES | 真實外部調查資料，1,747 位自述糖尿病受訪者 | 結果是「過去一年曾住院」，不是 30 天再住院 |
| AHRQ CCS | ICD 診斷的公開分級／對照表 | **不是外部病人 dataset**；CCS-only 不符合「加入外部病人資料」的要求 |

主要分析固定外層 **5-fold stratified patient-disjoint**，最新 HGB／MEPS 比較以 seed 777 為主。外層每折約 79,474 筆訓練、19,869 筆測試；超參數、融合權重或門檻應只用訓練側資料選取。下表的「五折平均 AP」是各折 AP 的算術平均；「pooled OOF AP」是把所有測試折預測合併後再算一次 AP；兩者不相等。舊的固定 holdout 是 train／validation／test 69,613／14,779／14,948 筆，亦不可與五折結果直接比較。

本專題還保留兩套特徵流程：早期較保守的 15 個衍生臨床特徵流程，其 Clinical XGBoost 約 **0.209917**；後期的出院時 46 個原始欄位及延伸臨床特徵流程，Clinical XGBoost 約 **0.234919**。兩套的絕對 AP 不代表同一模型的前後進步。

## 近期完整五折比較

以下沿用 **99,343 次就醫／69,990 位病人、seed 777、相同 patient-disjoint 五折**。六項指標皆為五個測試折的算術平均；Precision、Recall、F1 固定取每折風險最高 **10%**。PR-AUC (Average Precision, AP) 使用 `average_precision_score`。表內各欄最佳數值以粗體標示（Brier 越低越好）；粗體不代表模型間差異具統計顯著性。這裡的 Rajpoot HGB 是在本專題五折上重跑的復現，與原論文單次 holdout AP 0.237 不能直接排名。完整模型表見[正式五折指標](results/final_presentation_completion/final_experiment_metrics.csv)，方法與結果解讀見[實驗結果總報告](RESULTS_ANALYSIS.md)。

| 方法 | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Rajpoot HGB 復現 | 0.228703 | 0.671776 | 0.272004 | 0.238729 | 0.254282 | 0.096042 |
| 原始 46 欄 HGB | 0.237261 | 0.676968 | 0.279355 | 0.245182 | 0.261155 | 0.095577 |
| 原始 HGB＋Raw CatBoost 50/50 | 0.246225 | 0.682744 | 0.287412 | 0.252253 | 0.268687 | 0.095119 |
| CCS-only HGB | 0.239179 | 0.678333 | 0.284491 | 0.249688 | 0.265956 | 0.095470 |
| Raw ICD-9 CatBoost | 0.246506 | 0.682839 | 0.285196 | 0.250308 | 0.266616 | 0.095084 |
| CCS HGB＋Raw CatBoost 50/50 | 0.247374 | 0.683446 | 0.288620 | 0.253313 | 0.269817 | 0.095068 |
| Raw ICD-9＋CCS CatBoost | 0.246917 | 0.682729 | 0.285096 | 0.250219 | 0.266521 | 0.095059 |
| CCS HGB＋Raw ICD-9／CCS CatBoost 50/50 | 0.247388 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 |
| CCS HGB＋Raw ICD-9／CCS CatBoost 30/70（探索） | **0.248238** | **0.683815** | 0.285599 | 0.250661 | 0.266992 | **0.095006** |
| CDC CatBoost Teacher＋CCS CatBoost＋CCS HGB 50/50 | 0.247640 | 0.683455 | 0.288520 | 0.253225 | 0.269722 | 0.095047 |
| CMS＋CCS CatBoost＋CCS HGB 50/50 | 0.247473 | 0.683327 | 0.288218 | 0.252959 | 0.269440 | 0.095047 |
| **最終外部資料：全疾病 MEPS Teacher＋CCS CatBoost＋CCS HGB 50/50** | 0.247526 | 0.683539 | **0.288721** | **0.253402** | **0.269911** | 0.095043 |

三個新版單來源都只改 CatBoost 輸入，HGB 保持 CCS-only。表中 CDC、CMS、MEPS 的 CatBoost 基底均為原始 ICD-9 46 欄＋三個 CCS 欄位；相同無外部資料融合的 AP 為 **0.247388**，應以此作配對對照。30/70 使用現存 OOF 直接重算，權重選擇屬探索性。[完整接法與各來源結果](RESULTS_ANALYSIS.md#最終-external-data-單來源接法cdc-1-欄meps-2-欄cms-2-欄)。

### 近期補做：CCS、類別不平衡、全疾病 MEPS

CatBoost 的三個 ICD-9 欄位可保留原始碼並**再加**三個 AHRQ CCS 欄位，也可用 CCS **取代**原始診斷欄位。加欄位的 CatBoost AP **0.246917**，取代後 **0.244230**；前者與 CCS HGB 固定 50/50 為 **0.247388**，和原本 CCS HGB＋Raw CatBoost **0.247374** 幾乎相同（ΔAP +0.000014，95% CI **[-0.000681, +0.000934]**）。[完整六指標與配對比較](results/ccs_catboost_5fold_seed777/summary.csv)｜[bootstrap](results/ccs_catboost_5fold_seed777/paired_ap_bootstrap.csv)。

對上述 CCS HGB＋Raw ICD-9／CCS CatBoost，兩個分類器分別在**外層訓練折**使用負例／正例比作 class weight，或用 SMOTENC 將正負比增至 0.20；保留原先每折超參數，測試折未重採樣。兩種 50/50 融合皆低於無調整基線，且 class weight 的 Brier 明顯變差。[所有單模型與融合六指標](results/ccs_ensemble_imbalance_5fold_seed777/summary.csv)｜[配對 CI](results/ccs_ensemble_imbalance_5fold_seed777/paired_ap_bootstrap.csv)。

| 50/50 融合處理 | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| 無不平衡調整 | **0.247388** | **0.683406** | **0.288016** | **0.252783** | **0.269252** | **0.095055** |
| 兩模型 class weight | 0.239114 | 0.682805 | 0.283484 | 0.248806 | 0.265015 | 0.213780 |
| 兩模型 SMOTENC 0.20 | 0.237503 | 0.677175 | 0.282981 | 0.248364 | 0.264545 | 0.095756 |

全疾病 MEPS 2008–2012 的住院／急診事件以同一人出院後第 1–30 天是否再住院建立標籤；13,178 筆可確定標籤，來自 9,672 人，其中 1,215 正例。原糖尿病限定的 2,688 筆事件均能匹配且標籤相同。Teacher 以 MEPS 的年齡、性別、種族、住院日數與事件 CCS 群組預測 30 天再住院，再把 `meps_30d_teacher_risk` 與 `meps_ccs_log_support` 加到 UCI 的 CCS CatBoost；HGB 本身不接收這兩欄。全疾病 teacher 融合相對無 MEPS 基線 +0.000138（CI **[-0.000494, +0.000712]**），相對糖尿病限定 teacher 融合 +0.000041（CI **[-0.000663, +0.000704]**）；均不足以確立增益。Joint Training 在同架構 NN 上為 0.219110，UCI-only NN 為 0.218535（CI 跨零），仍低於樹模型。[六項指標](results/meps_all_disease_30d_transfer_seed777/summary.csv)｜[配對結果](results/meps_all_disease_30d_transfer_seed777/paired_ap_bootstrap.csv)｜[來源、欄位、公式與融合](results/final_external_data_audit/EXTERNAL_DATA_FINAL_AUDIT.md)。

### 既存 OOF 的 HGB／CatBoost 固定權重探索

下面比例為 **HGB／CatBoost**，以同一組五折 OOF 直接重算，沒有重新訓練。AP 以 30/70 最高，但權重是在外層測試結果上比較，應視為探索，尚不能用這個數字宣稱泛化提升。[完整結果](results/hgb_catboost_blend_weights_baseline_seed777/summary.csv)。

| 比例 | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| 30/70 | **0.248238** | **0.683815** | 0.285599 | 0.250661 | 0.266992 | **0.095006** |
| 40/60 | 0.248036 | 0.683724 | 0.287210 | 0.252076 | 0.268499 | 0.095022 |
| 50/50 | 0.247388 | 0.683406 | 0.288016 | 0.252783 | 0.269252 | 0.095055 |
| 60/40 | 0.246502 | 0.682878 | **0.288419** | **0.253136** | **0.269628** | 0.095104 |
| 70/30 | 0.245193 | 0.682130 | 0.287915 | 0.252694 | 0.269157 | 0.095170 |

### 已完成的五折 LR、RF、XGBoost

早期 LR／RF／XGBoost 已在同一五折切分重跑。下表與上表採相同 **Top 10%** 規則；完整六指標與其他加權／SMOTENC 比例見[重跑結果](results/classic_5fold_recheck_seed777/summary.csv)。

| 方法 | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| LR 標準權重 | 0.212744 | 0.656468 | 0.261128 | 0.229185 | 0.244116 | 0.097284 |
| RF 標準權重 | 0.222174 | 0.670451 | 0.267976 | 0.235194 | 0.250517 | 0.098313 |
| XGBoost 標準權重 | 0.230520 | 0.673929 | 0.273817 | 0.240320 | 0.255977 | 0.095958 |
| XGBoost 類別加權 | 0.221244 | 0.668693 | 0.263041 | 0.230865 | 0.245905 | 0.224077 |
| XGBoost＋SMOTENC 0.20 | 0.206220 | 0.645952 | 0.244310 | 0.214424 | 0.228394 | 0.097684 |

另以相同 99,343 筆、seed 777 五折，把原始 `diag_1/2/3` **替換**成 `ccs_diag_1/2/3`，完成 LR／RF／XGBoost 的 CCS Replacement。下表採 Top 10% 門檻；這是診斷表示法實驗，**沒有加入外部患者資料**。[結果](results/classic_ccs_replacement_5fold_seed777/summary.csv)｜[設定](results/classic_ccs_replacement_5fold_seed777/run.json)。

| CCS Replacement | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| LR | 0.213274 | 0.660160 | 0.260926 | 0.229007 | 0.243927 | 0.097085 |
| RF | 0.224593 | 0.672140 | 0.270292 | 0.237226 | 0.252682 | 0.097616 |
| XGBoost | 0.229885 | 0.674235 | 0.273817 | 0.240319 | 0.255977 | 0.095948 |

### CatBoost SHAP 引導的特徵消融

E0 沿用完整 Raw ICD-9 CatBoost 的五折 OOF；E1～E3 在**相同病人互斥五折**下移除指定欄位並重新訓練。六項指標為五個測試折的平均；Precision、Recall、F1 使用各折風險最高 **10%**。粗體為此表最佳值，Brier 越低越好。ΔAP 是完整模型 E0 減該消融模型的五折平均 AP。[原始六項指標](results/final_presentation_completion/final_ablation_metrics.csv)｜[病人配對 bootstrap](results/final_presentation_completion/final_bootstrap_comparisons.csv)。

| 實驗／移除欄位 | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier | E0 − 消融 ΔAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0：完整 Raw CatBoost | **0.246506** | **0.682839** | **0.285196** | **0.250308** | **0.266616** | **0.095084** | — |
| E1：`number_inpatient` | 0.220537 | 0.658885 | 0.251158 | 0.220433 | 0.234794 | 0.096609 | +0.025970 |
| E2：`diag_1`、`diag_2`、`diag_3` | 0.238047 | 0.673475 | 0.280060 | 0.245800 | 0.261814 | 0.095611 | +0.008460 |
| E3：E2 再移除 `number_diagnoses` | 0.236696 | 0.671660 | 0.277845 | 0.243855 | 0.259743 | 0.095702 | +0.009811 |

E0 − E1 的 ΔAP 病人配對 bootstrap 95% CI 為 **[+0.020712, +0.030794]**；E0 − E2 為 **[+0.005983, +0.010851]**；E0 − E3 為 **[+0.007082, +0.012389]**。三個消融的 AP 都低於完整模型。

這是**依 SHAP 結果挑選部分特徵**做的消融，尚非依排名逐一移除前五名。Raw CatBoost 的 SHAP 前五名依序是 `number_inpatient`、`discharge_disposition_id`、`diag_1`、`diag_3`、`payer_code`。目前已單獨測試第 1 名，也測試了三個原始診斷欄位的**整組**移除；`discharge_disposition_id`、`payer_code` 及各診斷欄位都沒有分別做單一特徵消融。因此診斷欄位整組 AP 下降，不能拆解為 `diag_1`、`diag_2`、`diag_3` 各自的效果。[Raw CatBoost SHAP 排名](results/paper_fair_comparison_seed777/shap_global.csv)。

## 歷史五折：早期外部資料接法與三來源聯合

下表使用相同 seed 777 五折，但不是上方最終選用的 1／2／2 接法。舊三來源實驗的 CDC 分數來自 **XGBoost Teacher**，MEPS 是 **四個** CCS 事件統計欄位，CMS 是兩欄；其 CatBoost 基底也與全疾病 MEPS Teacher 不同。各結果僅與自己的同架構基線比較。[舊三來源結果](results/cms_meps_cdc_catboost_seed777/summary.csv)。

| 舊實驗 | PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| MEPS event-CCS HGB＋Raw CatBoost | 0.247139 | 0.683233 | 0.286103 | 0.251104 | 0.267463 | 0.095087 |
| CMS HGB＋Raw CatBoost | 0.246741 | 0.683289 | 0.287714 | 0.252517 | 0.268969 | 0.095083 |
| CCS HGB＋CMS CatBoost | 0.247074 | 0.683315 | 0.289225 | 0.253844 | 0.270382 | 0.095072 |
| 舊 CDC＋MEPS＋CMS CatBoost | 0.246367 | 0.683025 | 0.287613 | 0.252429 | 0.268875 | 0.095080 |
| 舊 CDC＋MEPS＋CMS CatBoost＋CCS HGB 50/50 | 0.247091 | 0.683464 | 0.291138 | 0.255522 | 0.272170 | 0.095073 |
| 糖尿病限定 MEPS Teacher＋CCS HGB 50/50 | 0.247484 | 0.683300 | 0.287210 | 0.252075 | 0.268498 | 0.095052 |

舊三來源融合相對其無外部資料基線 0.247374 的平均 ΔAP 是 **−0.000283**，病人配對 bootstrap 95% CI **[-0.000993, +0.000543]**；不能因 Top 10% 的 F1 略高就宣稱 AP 改善。[配對分析](results/cms_meps_cdc_catboost_seed777/paired_ap_bootstrap.csv)。

### 既存 OOF 的機率校準

十等分位箱的五折校準分析未重新訓練或校準模型；定量 ECE 對同折模型共用原融合模型的箱界。Raw CatBoost／CCS HGB＋Raw CatBoost／CDC＋MEPS＋CMS 融合的五折平均 **Brier** 分別為 0.095084／0.095068／0.095073，**ECE** 分別為 0.006964／0.007441／0.007280。外部融合相對原融合的 ΔBrier **+0.000006**（95% CI **[-0.000036, +0.000053]**）、ΔECE **−0.000161**（CI **[-0.001567, +0.001684]**），沒有可靠的機率品質提升證據。ECE 依分箱方式而變。[完整校準分析](results/calibration_analysis_5fold_seed777/CALIBRATION_ANALYSIS_SUMMARY.md)。

### 警示比例與 SHAP

固定取每折最高風險的 **5%、10%、15%、20%、25%**，只重算既有五折 OOF，不重新訓練模型；AP、AUROC、Brier 因此不隨比例改變。[全部模型六指標](results/top_fractions_cms_meps_cdc_5fold_seed777/summary.csv)｜[相對 Top 10% 變化](results/top_fractions_cms_meps_cdc_5fold_seed777/comparison_vs_top10.csv)。

| 警示比例 | CCS HGB＋Raw CatBoost F1 | CDC＋MEPS＋CMS 融合 F1 |
|---|---:|---:|
| Top 5% | 0.216475 | **0.218440** |
| Top 10% | 0.269817 | **0.272170** |
| Top 15% | **0.289692** | 0.288166 |
| Top 20% | **0.293723** | 0.293466 |
| Top 25% | **0.293950** | 0.293728 |

另外，**Validation-Optimized F1 Threshold** 已對具有完整內層驗證預測的 16 個模型完成五折評估；其 Precision／Recall／F1 與固定 Top 10% 屬不同門檻口徑，不能混在同一表排名。CCS HGB＋Raw CatBoost 在此門檻下 F1 **0.293793**、平均警示比例約 **21.48%**。[完整可評估模型](results/validation_f1_threshold_seed777/summary.csv)｜[各折門檻](results/validation_f1_threshold_seed777/thresholds.csv)。

三來源聯合 CatBoost 的 SHAP 每折取 1,000 筆、共 5,000 筆。前三名依序為 `number_inpatient`（0.239822）、`discharge_disposition_id`（0.144187）、`diag_1`（0.070028）；外部特徵中 `meps_ccs_revisit_mean` 排第 15（0.019719）、`cdc_poor_health` 排第 24（0.007321）、`cms_readmission_rate` 排第 35（0.003490）。這說明模型用到外部特徵，不證明外部資料帶來 AP 增益。[完整 SHAP 排名](results/cms_meps_cdc_catboost_seed777/shap_global.csv)。

## 歷史紀錄：早期固定 holdout

LR、RF、XGBoost 當時使用**相同的單次固定 holdout 分割**，尚未採用五折；這項 LR 分割資訊由使用者確認。此處的 test AP 不與後來的五折平均 AP 混排。RF 和 XGBoost 的 AP 不受 0.5／驗證集 F1 門檻影響，因此每個模型只列一次。[RF 原始指標](results/rf_results/rf_metrics.csv)｜[XGBoost 原始指標](results/xgboost_results/xgb_metrics.csv)

| 方法 | Test AP | Test AUROC | 來源 |
|---|---:|---:|---|
| Logistic Regression (LR) | **0.2194** | 0.6461 | 使用者提供的早期結果；已確認與 RF／XGBoost 同一 holdout 分割，沒有保存 log，前處理細節無法由檔案核對 |
| Random Forest 標準權重 | 0.219298 | 0.647946 | [RF](results/rf_results/rf_metrics.csv) |
| Random Forest `class_weight=balanced` | 0.205252 | 0.649289 | [RF](results/rf_results/rf_metrics.csv) |
| XGBoost 標準權重 | **0.229119** | 0.655925 | [XGBoost](results/xgboost_results/xgb_metrics.csv) |
| XGBoost 類別加權 | 0.218236 | 0.641720 | [XGBoost](results/xgboost_results/xgb_metrics.csv) |
| XGBoost＋CCS（僅精確代碼） | 0.229160 | 0.653881 | [CCS](results/xgboost_ccs_results/metrics.csv) |
| XGBoost＋CCS（含唯一 ICD 前綴） | 0.229820 | 0.658246 | [CCS 前綴](results/xgboost_ccs_prefix_results/metrics.csv)；取代上列為較完整的 CCS 對照方式 |
| XGBoost＋CDC 群組統計 | 0.227831 | 0.653286 | [CDC](results/xgboost_cdc_results/metrics.csv) |
| XGBoost＋CDC＋CCS 前綴 | 0.229389 | 0.654592 | [CDC＋CCS](results/xgboost_cdc_ccs_prefix_results/metrics.csv) |
| XGBoost＋SMOTENC（少數／多數比 0.20） | 0.224612 | 0.653477 | [SMOTENC](results/xgboost_smote_0.20/xgb_metrics.csv) |
| XGBoost＋SMOTENC（0.35／0.50／1.00） | 0.213285／0.201799／0.194979 | 0.639436／0.628686／0.612077 | [0.35](results/xgboost_smote_0.35/xgb_metrics.csv)｜[0.50](results/xgboost_smote_0.50/xgb_metrics.csv)｜[1.00](results/xgboost_smote_1.00/xgb_metrics.csv) |

下表補齊 **XGBoost class weight 與各個 SMOTENC 比例的 test 全部六項指標**。Precision、Recall、F1 使用在 validation 選出的 F1 最佳門檻，再固定用於 test；AP、AUROC、Brier 不受分類門檻影響。這些是早期**單次固定 holdout**，不能與後期五折平均值直接比較。

| 方法 | Test PR-AUC (Average Precision, AP) | AUROC | Precision | Recall | F1 | Brier | Validation 選出門檻 |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost 標準權重 | 0.229119 | 0.655925 | 0.206793 | 0.419911 | 0.277115 | 0.101391 | 0.131729 |
| XGBoost class weight | 0.218236 | 0.641720 | 0.189797 | 0.488320 | 0.273350 | 0.242900 | 0.507230 |
| XGBoost＋SMOTENC 0.20 | 0.224612 | 0.653477 | 0.213095 | 0.383760 | 0.274027 | 0.101636 | 0.150355 |
| XGBoost＋SMOTENC 0.35 | 0.213285 | 0.639436 | 0.199886 | 0.390990 | 0.264534 | 0.104107 | 0.189829 |
| XGBoost＋SMOTENC 0.50 | 0.201799 | 0.628686 | 0.167984 | 0.508343 | 0.252521 | 0.108397 | 0.199494 |
| XGBoost＋SMOTENC 1.00 | 0.194979 | 0.612077 | 0.169000 | 0.469967 | 0.248603 | 0.132120 | 0.311395 |

來源：[XGBoost 指標](results/xgboost_results/xgb_metrics.csv)｜[SMOTENC 0.20](results/xgboost_smote_0.20/xgb_metrics.csv)｜[0.35](results/xgboost_smote_0.35/xgb_metrics.csv)｜[0.50](results/xgboost_smote_0.50/xgb_metrics.csv)｜[1.00](results/xgboost_smote_1.00/xgb_metrics.csv)。原 CSV 另保留 0.5 門檻、validation 指標及混淆矩陣。

LR 的其他使用者提供指標為 Precision **0.1818**、Recall **0.5072**、F1 **0.2677**、Brier **0.1020**。這組 LR 數字沒有可核對的 log／預測檔；早期 `logs/rf.log`、`logs/xgboost.log` 則與上述 RF／XGBoost CSV 相符。三者可在相同 holdout 分割下描述，但不能從現存紀錄證明 LR 的前處理和模型選擇流程也完全一致。後來的五折類別不平衡比較也沒有改善：無重採樣基線 AP **0.234825**，ROS **0.231277**、RUS **0.231955**、SMOTE **0.229811**、類別加權 **0.229549**。[完整 20 組設定](results/cdc_ih_5fold_results/summary_mean_std.csv)

## 五折出院時流程：CDC、MEPS 與模型比較

下列均為五折**平均 AP**，除非表格特別標明。重複的基線只列在同一方法家族內供配對，不應跨不同腳本直接推論微小差異。完整逐折值位於各來源目錄的 `fold_results.csv`。

### CDC 與早期 MEPS 表徵

| 方法／對照 | 平均 AP | 解讀與來源 |
|---|---:|---|
| 原始出院特徵 XGBoost | 0.234825 | [CDC 臨床比較](results/cdc_clinical_results/summary_mean_std.csv)的 `E1_Baseline` |
| 加入衍生臨床特徵 | 0.234919 | 同上 `E2_Clinical`；亦為多個 MEPS 實驗的 Clinical 基線 |
| CDC 健康統計 | **0.235256** | 同上 `E4_Clinical_CDCHealth`；相對 Clinical +0.000337 |
| CDC 疾病對齊／診斷感知 | 0.235090 | [診斷感知](results/cdc_diagnosis_aware_results/summary_mean_std.csv) `E6_DiagnosisAware`；其他可靠性／社經變體見 CSV |
| CDC 分布對齊 | 0.234849 | [分布對齊](results/cdc_distribution_alignment_results/summary_mean_std.csv) `E4_Aligned_Health`，未超過原 CDC 健康統計 |
| CDC DiffWalk 真／置換對照 | 0.235084／0.235028 | [置換對照](results/cdc_diffwalk_control_results/summary.csv)；微小差距不足以歸因於真實外部訊號 |
| CDC 表徵＋群組分數 | 0.234186 | [編碼器比較](results/cdc_encoder_cv_results/summary_mean_std.csv)；該腳本 Bridge 基線 0.232902 |
| MEPS 人口特徵直接加入 | 0.235104 | [Bridge8](results/meps_bridge8_results/summary.csv) `Direct_Bridge8` |
| MEPS ER/IP 風險＋人口特徵 | **0.235585** | 同上 `Direct8_MEPS_Both8`，對 Clinical +0.000666；單 seed 病人 bootstrap 區間跨零 |
| MEPS 人口／利用率分群統計 | 最高 0.235160 | [Cell](results/meps_cell_results/summary.csv)；最佳是直接人口特徵，`Cell_All` 0.235131 |
| MEPS 年度 ER/IP 風險直接加入 | 最高 0.234983 | [Utilization](results/meps_utilization_results/summary.csv) `MEPS_Both_2` |
| MEPS 預訓練／多任務 MLP | 0.222629／0.223721 | [多任務](results/meps_multitask_results/summary.csv)，該 MLP 基線 0.222066；不能和 XGBoost 絕對值當同模型比較 |

`Direct8_MEPS_Both8` 在 seed 777／2024／3407 的五折平均 AP 分別為 **0.235585／0.233741／0.234106**；各自 Clinical 為 **0.234919／0.232897／0.233321**。[三組輸出](results/meps_bridge8_results/summary.csv)｜[2024](results/meps_bridge8_seed2024/summary.csv)｜[3407](results/meps_bridge8_seed3407/summary.csv)。這些跨 seed 數值是穩健性檢查，不能用選最好的 seed 來宣稱 SOTA。

其他已執行的 CDC 檢查：較早的 [CDC proxy XGBoost 固定 holdout](results/cdc_proxy_xgb_results/experiment_results.csv)中，Baseline test AP 0.224499、CDC-All 0.226693；這套特徵與分割不同於上表，後續五折結果優先採用上表。[CDC domain-shift 診斷](results/cdc_domain_shift_analysis/domain_results.csv)的病人層來源辨識 AUC 在 seed 777 的完整特徵下為 0.909635，顯示 CDC 與醫院族群差異很大，但它**不是**再住院 PR-AUC (Average Precision, AP)。[CDC 編碼器／類別不平衡對照](results/cdc_encoder_control_results/summary_mean_std.csv)中，Bridge 0.232240、CDC-pretrained 0.232009、隨機編碼器 0.232117，SMOTENC 版本約 0.221–0.223；這些分數使用該腳本自己的基線。更早的 [CDC 五折](results/cdc_5fold_results/summary_mean_std.csv)與 [CDC＋不平衡 20 組](results/cdc_ih_5fold_results/summary_mean_std.csv)保留作歷史紀錄；同名方法以較新的臨床／診斷感知結果為主。

### 較保守的臨床特徵流程：MEPS 遷移學習

這組腳本的 Clinical XGBoost 多為 **0.209917**，與上節的 0.234919 是不同特徵流程。年度 MEPS 目標是次年 ER、住院與花費；2008–2012 年有 4,458 個連續年度配對。2008–2016／2008–2024 年增至 9,397／21,176 配對，但樣本變多沒有單調提升 UCI AP。

| 方法 | 五折平均 AP | 同腳本對照與來源 |
|---|---:|---|
| MEPS embedding＋XGBoost | 0.209831 | [五種控制](results/meps_embedding_xgb_results/summary.csv)：Clinical 0.209917、random 0.209019、pretrained 0.209534、shuffled 0.208424 |
| 巢狀調整多任務 embedding | 0.208415 | [巢狀調參](results/meps_embedding_tuned_results/summary.csv)：該腳本 Clinical 0.209449 |
| 年度縱向 MLP 預訓練／MTL | 0.201978／0.201502 | [縱向對齊](results/meps_longitudinal_aligned_results/summary.csv)：MLP `uci_only` 0.200808；真／shuffled 配對見 bootstrap |
| 早期直接共享／預訓練／縱向 MTL MLP | 0.201459／0.201408／0.201473 | [早期縱向](results/meps_longitudinal_results/summary.csv)；後來以上列對齊實作為主 |
| 縱向 MTL 風險直接加 XGBoost | 0.209080 | [風險與 embedding](results/meps_longitudinal_xgb_results/summary.csv)：Clinical 0.209917 |
| 僅加入縱向風險的 XGBoost | 0.209375 | [風險控制](results/meps_longitudinal_risk_xgb_results/summary.csv)：Clinical 0.209917；後續以融合實作為主 |
| 年度縱向 MTL＋XGBoost 驗證集融合 | **0.210155** | [2008–2012 主結果](results/meps_longitudinal_blend_results/summary.csv)：Clinical 0.209917；相對 Clinical 的 pooled delta +0.000275，95% CI −0.000284 至 0.000896 |
| 上項的 shuffled-label 控制 | 0.209519 | 真實融合減 shuffled 融合 pooled delta +0.001443，95% CI +0.000334 至 +0.002628；[matched bootstrap](results/meps_longitudinal_blend_results/external_signal_bootstrap.csv) |
| 保守搜尋融合權重 | 0.209894 | [巢狀權重](results/meps_longitudinal_tuned_blend_results/summary.csv) |
| 縱向融合，擴至 2008–2016／2008–2024 | 0.210137／0.210002 | [2016](results/meps_longitudinal_blend_2008_2016_results/summary.csv)｜[2024](results/meps_longitudinal_blend_2008_2024_results/summary.csv)；未改善 2008–2012 主結果 |
| 跨三 seed 平均縱向 OOF 預測 | 0.210191 | [ensemble](results/meps_longitudinal_blend_ensemble_results/summary.csv)：Clinical 平均預測 0.210040；差距的 CI 跨零 |
| 精確 30 天 MEPS 事件預訓練 | 0.208973 | [事件遷移](results/meps_event_transfer_results/summary.csv)：Clinical 0.209917 |
| MEPS 事件風險直接融合 | 0.209904 | [事件融合](results/meps_event_blend_results/summary.csv)：Clinical 0.209917；單獨事件風險 0.111573／AUROC 0.494876，跨資料域失配 |
| 年度＋事件多來源 MTL | 0.209600 | [多來源融合](results/meps_multisource_blend_results/summary.csv)：Clinical 0.209917；外部事件標籤對 shuffled 有訊號，但未提高最終 AP |

### HGB、XGBoost 集成與 CCS 群組

HGB 使用 46 個原始出院欄位；CCS 方法另加三個診斷分組。這裡使用相同 seed 777 五折。`CCS-only` 的提升主要來自診斷分組表示，**不是 MEPS 外部資料的增益**。

| 方法 | 五折平均 AP | 相同流程的比較與來源 |
|---|---:|---|
| 基本 Clinical HGB／MEPS HGB | 0.235741／0.235495 | [HGB](results/meps_hgb_results/summary.csv)；MEPS 風險沒有改善 |
| 調參後 46 欄 HGB | 0.237247 | [nested HGB](results/meps_nested_hgb_blend_seed777/fold_mean_summary.csv) |
| MEPS XGBoost 調參 | 0.234601 | 同上；低於 HGB |
| HGB＋MEPS XGBoost 固定 50/50 融合 | 0.237485 | 同上；相對 HGB +0.000238，逐折病人 bootstrap CI −0.001029 至 0.001544 |
| 驗證集選權重的 nested 融合 | 0.237015 | 同上；比固定 50/50 低 0.000470，CI −0.000848 至 −0.000085 |
| **CCS-only HGB** | **0.239179** | [CCS 分組](results/meps_ccs_group_hgb_seed777/summary.csv)；目前同組最高 |
| MEPS 次年利用率＋CCS 群組 HGB | 0.238943 | 同上；對 CCS-only −0.000236，CI 跨零 |
| **MEPS 真實 30 天住院事件＋CCS 群組 HGB** | **0.239077** | [事件 CCS](results/meps_event_ccs_group_hgb_seed777/summary.csv)；對 CCS-only −0.000102，CI 跨零；目前同組最高外部病人資料方法 |
| MEPS event-CCS 模糊前綴／階層群組 | 0.237349 | [soft prefix](results/meps_event_ccs_soft_seed777/summary.csv)；shuffled 對照 0.234799；真實訊號存在，但低於簡單 CCS 群組 |
| MEPS 風險特徵擴充 HGB | 0.236877 | [augmented HGB](results/meps_augmented_hgb_seed777/summary.csv)；對 46 欄 HGB −0.000370，CI 跨零 |
| MEPS domain-weighted residual 校正 | 0.237102 | [加權 residual](results/meps_harmonized_weighted_residual_seed777/summary.csv)；對 46 欄 HGB −0.000145，CI 跨零 |
| 未加權的早期 residual 校正 | 0.237245 | [早期 residual](results/meps_residual_correction_seed777/summary.csv)；近似 HGB 0.237247，後續以上列加權版本為主 |
| 醫院群組率先驗／MEPS 群組率先驗 | 0.237010／0.235659 | [群組先驗](results/meps_group_prior_hgb_seed777/summary.csv)；MEPS 版對 CCS-only −0.003520，CI −0.005493 至 −0.001545 |
| 固定 HGB／MEPS 固定排名校正／驗證集門控校正 | 0.238865／0.238504／0.238734 | [排名校正](results/meps_event_rank_correction_seed777/summary.csv)；五折中四折門控選 0，未改善 |
| 擴充 MEPS 2008–2024／NHANES／兩者同加 | 0.238625／0.237414／0.238111 | [真實外部資料比較](results/real_external_sources_hgb_seed777/summary.csv)；均低於同腳本 CCS-only 0.239179；NHANES 下降 CI −0.003545 至 −0.000067 |
| MEPS＋NHANES 分層群組統計／外部多任務編碼器 | 0.237757／0.238303 | [雙來源五折結果](results/meps_nhanes_dual_external_seed777/summary.csv)；單來源消融、六指標及與 CatBoost 原始 ICD-9 融合見[方法與分析](docs/dual_external_meps_nhanes.md)。最佳雙來源融合 0.246877，仍低於 CCS-only＋CatBoost 0.247374；配對 CI 跨零 |
| MEPS 真實 30 天共同訓練／群組專家 CatBoost | 0.219264／0.246291 | [五折結果](results/meps_30d_joint_transfer_seed777/summary.csv)；共同訓練比同架構 UCI-only 神經網路 +0.002644，CI +0.000035 至 +0.005273；群組專家比原始 CatBoost −0.000215，CI 跨零；兩者皆未超過最佳 CCS-only HGB＋CatBoost。[方法、六指標及 SHAP](docs/meps_30d_joint_transfer.md) |
| TabPFN 3.5：CCS-only／CCS＋MEPS | 0.212706／0.210531 | [完整五折與六指標](docs/tabpfn35_results.md)；每折 5,000 筆 context。MEPS 對 CCS-only −0.002175，95% CI −0.003569 至 −0.000832；同 context 的固定 HGB 約 0.191，完整訓練折 HGB／CatBoost 約 0.239／0.247 |

跨 seed 的 HGB／XGBoost OOF 平均是**另一種統計口徑**：[三 seed pooled 結果](results/meps_hgb_xgb_ensemble/summary.csv)為 HGB 0.238323、無外部資料集成 0.237798、有 MEPS 集成 0.238312。配對病人 bootstrap 顯示有 MEPS 對無外部資料 +0.000514（95% CI +0.000108 至 +0.000924），但有 MEPS 與 HGB 相差 −0.000011（CI −0.001417 至 0.001413）。

## 重現與檔案位置

公開倉庫保留程式、執行 log 與小型指標摘要。原始／處理後資料、逐筆預測和模型權重不納入 Git；取得資料後放到下列目錄，依 `scripts/experiments/` 的準備腳本重建處理資料。README 連結的結果摘要會隨程式一併上傳。

本專題自行撰寫的程式以 [MIT License](LICENSE) 授權。UCI、MEPS、CDC、NHANES、AHRQ 等第三方資料與對照表不受此授權涵蓋，使用時須遵守各來源的條款。

| 路徑 | 用途 |
|---|---|
| `data/raw/` | UCI、MEPS、CDC、NHANES 與 AHRQ 原始資料 |
| `data/processed/` | 已整理的年度 MEPS、MEPS 事件、NHANES 與 UCI 分割資料 |
| `results/` | 每折指標、OOF 預測、bootstrap、模型與設定；本 README 的數字來源 |
| `logs/` | 早期執行 log；`rf.log`、`xgboost.log` 可核對舊 holdout 結果 |
| `src/diabetes_project/` | 共用資料處理、分割、特徵與模型程式 |
| `scripts/experiments/` | CDC、MEPS、CCS、HGB、TabPFN 專題實驗 |
| `archive/legacy_scripts/` | 舊版單一方法腳本，僅保留追溯用途 |

從本目錄重建 patient-disjoint 五折資料：

```bash
python preprocess.py
```

輸出於 `data/processed/uci_5fold/`，含 outer train／test、inner train／validation 與 `fold_assignments.csv`；預處理器只在相應訓練側擬合。`--overwrite` 只在確定要重建時使用。早期固定 holdout 的結果來自另一組已存的 train／validation／test，不是上述五折的單一折。

要在已建立的某一折執行 LR、RF、XGBoost 共用 baseline：

```bash
python train_baselines.py --fold 1 --models lr rf xgb
```

要在**近期論文比較使用的 99,343 筆、69,990 位病人五折分割**上，一次重跑早期 LR（標準與 balanced）、RF（標準與 balanced）、XGBoost（標準、class weight、四種 SMOTENC 比例），使用：

```bash
CUDA_VISIBLE_DEVICES=5 python scripts/experiments/run_classic_5fold.py \
  --reference-oof results/meps_ccs_group_hgb_seed777/oof_all.csv \
  --outdir results/classic_5fold_recheck_seed777 \
  --max-folds 5 --device cuda --seed 777
```

這支腳本核對近期 OOF 的 encounter、病人、標籤與 fold，並產生十種方法的 `summary.csv`、`fold_metrics.csv` 和 `oof_long.csv`。現有 `data/processed/uci_5fold/` 是較早的 **99,340 筆**版本，不能直接和近期 99,343 筆結果混為同一分割比較。LR、RF 使用 CPU，XGBoost 使用指定的 GPU。詳見 [實驗指令](scripts/experiments/README.md)。

原始實驗與完整數字請以各結果目錄的 `config.json`、`summary.csv`／`summary_mean_std.csv`、`fold_results.csv`、`oof_all.csv` 和 bootstrap CSV 為準。對外報告時請同時寫明**資料定義、分割方式、平均或 pooled AP、是否使用外部病人資料**。
