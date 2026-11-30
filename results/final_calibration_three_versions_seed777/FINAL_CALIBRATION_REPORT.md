# 三版本正式校準分析：Clinical-only、CDC、MEPS

## 實驗與 OOF 稽核

99,343 次就醫、69,990 位病人；seed 777、病人互斥五折。三組使用完全相同的 encounter、patient、fold、label。CDC 為 CatBoost Teacher 版本；MEPS 為 All-Disease 版本。僅使用外層測試折保存的原始預測機率；沒有重新訓練、重新校準或調整融合權重。

## 主要校準指標：五折算術平均

| Model | Brier | ECE_quantile | Log_Loss | Calibration_Intercept | Calibration_Slope | Calibration_in_the_Large |
| --- | --- | --- | --- | --- | --- | --- |
| Clinical-only | 0.095055 | 0.007626 | 0.330559 | 0.192372 | 1.095229 | 0.009258 |
| CDC | 0.095047 | 0.007126 | 0.330541 | 0.193033 | 1.095596 | 0.009233 |
| MEPS | 0.095043 | 0.007446 | 0.330514 | 0.194723 | 1.096066 | 0.009977 |

Pooled OOF 指標另列，不與五折平均混用。

| Model | Brier | ECE_quantile | ECE_equal_width | Log_Loss | Calibration_Intercept | Calibration_Slope | Calibration_in_the_Large |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clinical-only | 0.095055 | 0.005132 | 0.003627 | 0.330559 | 0.189027 | 1.093615 | 0.009244 |
| CDC | 0.095047 | 0.004860 | 0.003549 | 0.330541 | 0.189870 | 1.094075 | 0.009217 |
| MEPS | 0.095043 | 0.005095 | 0.003673 | 0.330514 | 0.191545 | 1.094531 | 0.009964 |

AP、AUROC 與 Top 10% 的 Precision、Recall、F1 也存於校準指標 CSV，但校準指標全由原始預測機率計算。

## 分箱與模型定義

主 ECE 使用每個模型、每個外層測試折各自的 10 個等頻分箱；pooled OOF 則使用全部對齊預測重新分箱。直接比較模型時遵守同一個預先指定的等頻規則，但模型間與 fold 間的實際邊界不同；每個 bin 的上下界、樣本數、正例數、平均預測值與觀察率均存於 bins CSV。另提供 10 個 [0,1] 等寬分箱 ECE 作敏感度分析。ECE 依分箱方式而變，不能當作門檻無關的排序指標。

Logistic recalibration 診斷擬合 logit(Y) = intercept + slope × logit(p)，理想 intercept=0、slope=1。獨立的 calibration-in-the-large 是固定 logit(p) 係數為 1 的 offset-only 截距。只為估計診斷值而擬合，**不將調整後機率回填為新 OOF**。數值穩定所需的輸入截斷為 [1e-12, 1−1e-12]。

五折圖依各折的等頻 bin **分位排名** 對齊，繪製每個分位排名的五折座標平均與觀察率標準差；不同折的分箱邊界不被誤認為同一機率範圍。局部放大圖之範圍由所有 pooled bin 的預測值與觀察率最大值決定。

## 病人層級配對 bootstrap

每折有放回抽樣病人 2,000 次，同一抽樣用於三組模型與三組配對差值；病人旗下 encounters 一起保留。每次對重抽樣 encounters 重新決定等頻分箱，重新估計 logistic intercept、slope 與 offset intercept。差值為五折算術平均差；95% CI 為 2.5 與 97.5 百分位。若 fit 失敗，診斷檔逐一記錄且比較表列成功與失敗次數。

| Comparison | Metric | Observed_Difference | CI95_Lower | CI95_Upper | Successful_Replicates | Failed_Replicates |
| --- | --- | --- | --- | --- | --- | --- |
| CDC - Clinical-only | Brier | -0.000007 | -0.000028 | 0.000013 | 2000 | 0 |
| CDC - Clinical-only | ECE_quantile | -0.000500 | -0.001325 | 0.000532 | 2000 | 0 |
| CDC - Clinical-only | Log_Loss | -0.000019 | -0.000081 | 0.000046 | 2000 | 0 |
| CDC - Clinical-only | Calibration_Intercept | 0.000661 | -0.002897 | 0.004213 | 2000 | 0 |
| CDC - Clinical-only | Calibration_Slope | 0.000367 | -0.001434 | 0.002168 | 2000 | 0 |
| CDC - Clinical-only | Calibration_in_the_Large | -0.000024 | -0.000300 | 0.000274 | 2000 | 0 |
| MEPS - Clinical-only | Brier | -0.000011 | -0.000034 | 0.000011 | 2000 | 0 |
| MEPS - Clinical-only | ECE_quantile | -0.000180 | -0.001097 | 0.000929 | 2000 | 0 |
| MEPS - Clinical-only | Log_Loss | -0.000045 | -0.000121 | 0.000028 | 2000 | 0 |
| MEPS - Clinical-only | Calibration_Intercept | 0.002351 | -0.001543 | 0.006580 | 2000 | 0 |
| MEPS - Clinical-only | Calibration_Slope | 0.000838 | -0.001140 | 0.003007 | 2000 | 0 |
| MEPS - Clinical-only | Calibration_in_the_Large | 0.000720 | 0.000394 | 0.001047 | 2000 | 0 |
| MEPS - CDC | Brier | -0.000004 | -0.000027 | 0.000018 | 2000 | 0 |
| MEPS - CDC | ECE_quantile | 0.000321 | -0.000625 | 0.001267 | 2000 | 0 |
| MEPS - CDC | Log_Loss | -0.000026 | -0.000104 | 0.000047 | 2000 | 0 |
| MEPS - CDC | Calibration_Intercept | 0.001690 | -0.002323 | 0.005643 | 2000 | 0 |
| MEPS - CDC | Calibration_Slope | 0.000471 | -0.001558 | 0.002522 | 2000 | 0 |
| MEPS - CDC | Calibration_in_the_Large | 0.000744 | 0.000424 | 0.001056 | 2000 | 0 |

Bootstrap logistic/binning failures: 0。區間跨零不代表等效；Brier 同時受 discrimination 與 calibration 影響。Slope 差值本身沒有單調好壞，應看它與 1 的距離；intercept 則看與 0 的距離。

## Top 10% 高風險機率品質

每折依各模型原始 OOF 機率選出最高 10% encounters；此處的 calibration gap = 觀察再住院率 − 平均預測機率。三組 Top 10% 名單並非完全相同；各組 gap 是各自選中群體的描述。

| Model | Mean_Predicted | Observed_Rate | Gap_ObservedMinusPredicted | Encounters | Positives |
| --- | --- | --- | --- | --- | --- |
| Clinical-only | 0.272873 | 0.288016 | 0.015143 | 9930 | 2860 |
| CDC | 0.272739 | 0.288520 | 0.015781 | 9930 | 2865 |
| MEPS | 0.272521 | 0.288721 | 0.016200 | 9930 | 2867 |

各折 Top 10% 名單交集：

| Fold | Model_1 | Model_2 | Top10_Each | Intersection | Fraction_Of_Top10 |
| --- | --- | --- | --- | --- | --- |
| 1 | CDC | Clinical-only | 1986 | 1923 | 0.968278 |
| 1 | MEPS | Clinical-only | 1986 | 1915 | 0.964250 |
| 1 | MEPS | CDC | 1986 | 1913 | 0.963243 |
| 2 | CDC | Clinical-only | 1986 | 1930 | 0.971803 |
| 2 | MEPS | Clinical-only | 1986 | 1916 | 0.964753 |
| 2 | MEPS | CDC | 1986 | 1911 | 0.962236 |
| 3 | CDC | Clinical-only | 1986 | 1927 | 0.970292 |
| 3 | MEPS | Clinical-only | 1986 | 1920 | 0.966767 |
| 3 | MEPS | CDC | 1986 | 1923 | 0.968278 |
| 4 | CDC | Clinical-only | 1986 | 1928 | 0.970796 |
| 4 | MEPS | Clinical-only | 1986 | 1925 | 0.969285 |
| 4 | MEPS | CDC | 1986 | 1918 | 0.965760 |
| 5 | CDC | Clinical-only | 1986 | 1926 | 0.969789 |
| 5 | MEPS | Clinical-only | 1986 | 1913 | 0.963243 |
| 5 | MEPS | CDC | 1986 | 1914 | 0.963746 |

Bootstrap 每次對重複的 encounters 視為重複觀察，依原先預測分數重新選取最高 10%。Top 10% gap 的區間見 top10_risk_calibration_bootstrap.csv。

## 英文 PPT 表格

| Model | Brier | ECE_quantile | Log_Loss | Calibration_Slope |
| --- | --- | --- | --- | --- |
| Clinical-only | 0.095055 | 0.007626 | 0.330559 | 1.095229 |
| CDC | 0.095047 | 0.007126 | 0.330541 | 1.095596 |
| MEPS | 0.095043 | 0.007446 | 0.330514 | 1.096066 |

## English slide-ready observations

- MEPS has the lowest observed five-fold Brier score; CDC has the lowest observed quantile ECE.
- No external-versus-clinical Brier or quantile-ECE 95% interval excludes zero.
- Top-decile encounters show underprediction; model-specific high-risk groups differ, so their gaps describe different selected encounters.

## 限制與重現

校準曲線與上述差異屬同一固定五折 OOF 的描述與抽樣不確定性；沒有獨立外部測試集，也沒有多重比較校正。SHAP 或特徵消融重要性不能推論機率校準改善。本報告沒有在外層測試 OOF 上擬合後評估 Platt 或 isotonic 轉換。

cd /media/synology/G/314554044/diabetes_project
python scripts/experiments/analyze_final_calibration_three_versions.py --bootstrap 2000 --seed 777
