#!/usr/bin/env python3
"""Clinical, CDC CatBoost teacher, and MEPS feature analyses on fixed UCI folds.

Reuses the completed MEPS SHAP/ablation and all three saved full-model OOF files.
Clinical and CDC CatBoost models are refit for held-out TreeSHAP verification;
their diagnosis ablations retrain CatBoost and HGB on each outer training fold.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.paper_comparison import catboost_shap_sample  # noqa: E402
from run_ccs_catboost_5fold import prepare_features  # noqa: E402
from run_ccs_ensemble_imbalance_5fold import aligned_baseline, selected_catboost_trials  # noqa: E402
from run_ccs_external_catboost_5fold import cdc_catboost_proxy  # noqa: E402
from run_cms_meps_cdc_catboost import aligned_saved  # noqa: E402
from run_dual_external_meps_nhanes import hospital_frame, load_reference  # noqa: E402
from run_final_feature_importance_ablation import (  # noqa: E402
    CCS_DIAG, KEYS, MEPS, RAW_DIAG, catboost_fit, hgb_ablation, metric_tables,
    paired_comparisons,
)

CLINICAL = "ccs_hgb_catboost_raw_plus_ccs_50"
CDC = "ccs_hgb_ccs_catboost_cdc_cbteacher_50"
MEPS_MODEL = "all_disease_meps_teacher_hgb50"
DIAG_ABLATIONS = {
    "A1_no_number_inpatient": ["number_inpatient"],
    "A2_no_raw_diagnoses": RAW_DIAG,
    "A3_no_ccs_diagnoses": CCS_DIAG,
    "A4_no_raw_or_ccs_diagnoses": RAW_DIAG + CCS_DIAG,
}
VERSIONS = {"Clinical-only": CLINICAL, "CDC": CDC, "MEPS All-Disease": MEPS_MODEL}


def preflight(args):
    if args.seed != 777 or args.bootstrap < 1 or args.shap_sample != 1000 or args.threads < 1:
        raise ValueError("Saved comparison requires seed 777, 1,000 SHAP rows/fold, and positive bootstrap/threads")
    for name in ("hospital", "ccs_file", "cdc_data", "reference_oof", "clinical_oof",
                 "cdc_oof", "meps_oof", "catboost_trials", "meps_result_dir"):
        path = getattr(args, name)
        if not path.exists():
            raise FileNotFoundError(path)
    needed = ["ablation_oof_all.csv.gz", "ablation_summary.csv", "ablation_paired_bootstrap.csv",
              "shap_global.csv", "shap_by_fold.csv", "run.json"]
    for name in needed:
        if not (args.meps_result_dir / name).is_file():
            raise FileNotFoundError(args.meps_result_dir / name)
    reference = load_reference(args.reference_oof)
    clinical = aligned_baseline(reference, args.clinical_oof)
    cdc = aligned_saved(reference, args.cdc_oof, ["ccs_hgb_ccs_catboost_50", CDC])
    meps = aligned_saved(reference, args.meps_oof, [CLINICAL, MEPS_MODEL, "ccs_only_hgb"])
    if not np.allclose(clinical[CLINICAL], cdc.ccs_hgb_ccs_catboost_50, rtol=0, atol=1e-12):
        raise ValueError("CDC experiment uses a different clinical baseline")
    if not np.allclose(clinical[CLINICAL], meps[CLINICAL], rtol=0, atol=1e-12):
        raise ValueError("MEPS experiment uses a different clinical baseline")
    if not np.allclose(clinical.ccs_only_hgb, meps.ccs_only_hgb, rtol=0, atol=1e-12):
        raise ValueError("MEPS experiment uses a different HGB branch")
    cdc_config = json.loads((args.cdc_oof.parent / "run.json").read_text())
    meps_config = json.loads((args.meps_result_dir / "run.json").read_text())
    if cdc_config.get("cdc_teacher") != "catboost" or cdc_config.get("seed") != 777:
        raise ValueError("CDC OOF is not from the current CatBoost teacher")
    cdc_features = cdc_config.get("features", {}).get("cdc", [])
    if len(cdc_features) != 50 or cdc_features[-1] != "cdc_poor_health" or \
            not set(RAW_DIAG + CCS_DIAG).issubset(cdc_features):
        raise ValueError("Saved CDC input is not 49 raw+CCS fields plus CDC CatBoost score")
    if meps_config.get("shap_sample_per_fold") != 1000 or meps_config.get("seed") != 777:
        raise ValueError("Saved MEPS SHAP sample does not match this comparison")
    meps_features = json.loads((args.meps_result_dir / "feature_sets.json").read_text())
    meps_catboost = meps_features.get("A0_full", {}).get("catboost", [])
    if len(meps_catboost) != 51 or not set(RAW_DIAG + CCS_DIAG + MEPS).issubset(meps_catboost):
        raise ValueError("Saved MEPS input is not 49 raw+CCS fields plus two MEPS features")
    meps_oof = pd.read_csv(args.meps_result_dir / "ablation_oof_all.csv.gz",
                           usecols=KEYS + ["A0_full", "A7_no_meps_features"])
    if len(meps_oof) != len(reference) or not meps_oof[KEYS].equals(reference[KEYS]):
        raise ValueError("Saved MEPS ablation cohort, patients, labels or folds differ")
    if not np.allclose(meps_oof.A0_full, meps[MEPS_MODEL], rtol=0, atol=1e-12) or \
            not np.allclose(meps_oof.A7_no_meps_features, clinical[CLINICAL], rtol=0, atol=1e-12):
        raise ValueError("MEPS A0/A7 do not reproduce saved full/clinical OOF")
    shap_meps = pd.read_csv(args.meps_result_dir / "shap_by_fold.csv")
    rows_per_fold = shap_meps.groupby("Fold").Explained_Rows.first()
    if rows_per_fold.to_dict() != {i: 1000 for i in range(1, 6)}:
        raise ValueError("Saved MEPS SHAP does not use 1,000 test rows in every fold")
    return reference, clinical, cdc, meps, meps_config


def shap_group(name):
    if name in RAW_DIAG:
        return "Raw ICD-9"
    if name in CCS_DIAG:
        return "CCS"
    if name in MEPS or name == "cdc_poor_health":
        return "External"
    return "Other Clinical"


def shap_aggregate(fold_table, version):
    rows = []
    for feature, part in fold_table.groupby("Feature", sort=False):
        weights = part.Explained_Rows.to_numpy(dtype=float)
        rows.append({"Version": version, "Feature": feature,
                     "MeanAbsSHAP_logodds": float(np.average(part.MeanAbsSHAP_logodds, weights=weights)),
                     "MeanSHAP_logodds": float(np.average(part.MeanSHAP_logodds, weights=weights)),
                     "Explained_Rows": int(weights.sum()), "Group": shap_group(feature)})
    result = pd.DataFrame(rows).sort_values("MeanAbsSHAP_logodds", ascending=False)
    result["Rank"] = np.arange(1, len(result) + 1)
    return result


def save_shap_comparison(tables, outdir):
    global_tables = {}
    for version, folds in tables.items():
        by_fold = pd.concat(folds, ignore_index=True)
        by_fold["Rank"] = by_fold.groupby("Fold").MeanAbsSHAP_logodds.rank(
            method="first", ascending=False).astype(int)
        by_fold.to_csv(outdir / f"shap_{version.lower().replace(' ', '_').replace('-', '_')}_by_fold.csv", index=False)
        global_tables[version] = shap_aggregate(by_fold, version)
    for version, filename in (("Clinical-only", "shap_clinical.csv"), ("CDC", "shap_cdc.csv"),
                              ("MEPS All-Disease", "shap_meps.csv")):
        global_tables[version].to_csv(outdir / filename, index=False)
    groups = []
    for version, table in global_tables.items():
        sub = table.groupby("Group", as_index=False).agg(
            SumMeanAbsSHAP_logodds=("MeanAbsSHAP_logodds", "sum"), Feature_Count=("Feature", "size"))
        sub["Version"] = version
        sub["Share_of_Total"] = sub.SumMeanAbsSHAP_logodds / sub.SumMeanAbsSHAP_logodds.sum()
        groups.append(sub)
    group_table = pd.concat(groups, ignore_index=True)
    group_table.to_csv(outdir / "shap_group_comparison.csv", index=False)
    max_value = max(table.MeanAbsSHAP_logodds.max() for table in global_tables.values())
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), sharex=True)
    for axis, (version, table) in zip(axes, global_tables.items()):
        top = table.head(10).iloc[::-1]
        axis.barh(top.Feature, top.MeanAbsSHAP_logodds, color="#17648a")
        axis.set_title(version, fontsize=16)
        axis.set_xlim(0, max_value * 1.15)
        axis.tick_params(labelsize=10)
        axis.grid(axis="x", alpha=.2)
    fig.supxlabel("Mean absolute TreeSHAP (raw log-odds)", fontsize=14)
    fig.suptitle("Held-out CatBoost feature importance: same 5,000 encounters", fontsize=18)
    fig.tight_layout(rect=(0, 0.02, 1, .96))
    fig.savefig(outdir / "shap_three_models.png", dpi=170)
    plt.close(fig)
    return global_tables, group_table


def markdown_table(frame, columns):
    subset = frame[columns]
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in subset.itertuples(index=False, name=None):
        cells = [f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value)
                 for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(args, comparison, group_table, ap_drop, all_shap, cdc_ci, clinical_ci, meps_ci,
                 three_ci, audit):
    cols = ["Version", "PR_AUC_mean", "AUROC_mean", "Precision_mean", "Recall_mean", "F1_mean", "Brier_mean"]
    text = (
        "# 三版本 Feature Importance 與 Ablation\n\n"
        "同一 UCI 99,343 次就醫／69,990 位病人、seed 777 病人互斥五折。HGB 均為 Raw + CCS；"
        "CatBoost 分別為 49 欄 Clinical、50 欄 CDC CatBoost Teacher、51 欄 MEPS 全疾病 Teacher。"
        "機率固定 50/50 融合。六指標為外層五折平均；Precision、Recall、F1 使用每折最高風險 10%。\n\n"
        "## 三版本整體成績\n\n" + markdown_table(comparison, cols) + "\n\n"
        "三個完整模型的 OOF 皆以 encounter、patient、fold、label 對齊，並重訓 CatBoost 檢查預測機率。"
        "詳細稽核在 `three_version_oof_audit.csv`。\n\n"
        "## 同一批 5,000 筆測試就醫的 CatBoost TreeSHAP\n\n"
        "每折以 seed 777 + fold×100，從同一外層測試列抽 1,000 筆。CatBoost 原生 SHAP 與 RawFormulaVal "
        "相加核對，單位為 raw log-odds，不能當作機率或因果效應；本分析只解釋 CatBoost 分支。\n\n"
    )
    for version in VERSIONS:
        table = all_shap[version]
        text += f"### {version} Top 15\n\n" + markdown_table(table.head(15),
            ["Rank", "Feature", "MeanAbsSHAP_logodds", "Group"]) + "\n\n"
        external = table.loc[table.Group.eq("External")]
        if len(external):
            text += "External features regardless of rank:\n\n" + markdown_table(external,
                ["Rank", "Feature", "MeanAbsSHAP_logodds"]) + "\n\n"
    text += ("### 特徵群組 SHAP\n\n" + markdown_table(group_table,
              ["Version", "Group", "SumMeanAbsSHAP_logodds", "Share_of_Total"]) + "\n\n"
             "Raw ICD-9 為 `diag_1/2/3`；CCS 為 `ccs_diag_1/2/3`；External 為各版本附加欄位；"
             "其餘為 Other Clinical。群組份額是各欄平均絕對 SHAP 的總和比例。\n\n"
             "## 真正重新訓練的特徵消融\n\n"
             "A1–A4 對 Clinical 和 CDC 的 HGB、CatBoost 兩分支重新訓練；A5 刪除 CDC 後重用之前已訓練的"
             " Clinical CatBoost。HGB 按原流程做病人互斥內層選參；CatBoost 固定原本由外層訓練資料決定的"
             "每折參數。CDC A2/A4 只刪主模型直接診斷碼，**保留** `cdc_poor_health` 原有的高血壓／高血脂"
             " ICD-9 代理訊號；因此不等於完全移除所有診斷衍生資訊。MEPS A3/A4 既有實驗則重訓無 CCS 的"
             " MEPS Teacher 並移除其 CCS support，兩者介入範圍不同，AP Drop 僅作描述性比較。"
             "原始 `number_diagnoses` 是 UCI 提供的診斷數量欄，並非由三個診斷碼欄即時計算，故保留。\n\n"
             + markdown_table(ap_drop, ["Ablation", "Clinical-only AP Drop", "CDC AP Drop", "MEPS AP Drop"])
             + "\n\n各版本對自身 Full 的 2,000 次病人分折配對 bootstrap：\n\n"
             + markdown_table(clinical_ci, ["Control", "Delta_PR_AUC", "PR_AUC_CI95_Lower", "PR_AUC_CI95_Upper"])
             + "\n\nCDC：\n\n" + markdown_table(cdc_ci,
               ["Control", "Delta_PR_AUC", "PR_AUC_CI95_Lower", "PR_AUC_CI95_Upper"])
             + "\n\nMEPS：\n\n" + markdown_table(meps_ci,
               ["Control", "Delta_PR_AUC", "PR_AUC_CI95_Lower", "PR_AUC_CI95_Upper"])
             + "\n\n### 三版本直接配對比較\n\n" + markdown_table(three_ci,
               ["Treatment", "Control", "Delta_PR_AUC", "PR_AUC_CI95_Lower", "PR_AUC_CI95_Upper"])
             + "\n\n版本間 AP Drop 的差異未做直接差中差 bootstrap，故不作統計優劣宣稱。"
             "SHAP 歸因與外部資料 AP 增益是不同問題；MEPS 與 CDC 對 Clinical 的 CI 若跨零，不能說已證實改善。\n\n"
             "## English slide-ready text\n\n"
             "- Three matched five-fold models share the same UCI cohort, HGB branch, and 50:50 fusion.\n"
             "- CatBoost TreeSHAP compares the same 5,000 held-out encounters in raw log-odds.\n"
             "- Retraining ablations quantify within-model AP changes; cross-version drop sizes are descriptive.\n\n"
             "## 重現\n\n```bash\n"
             "cd /media/synology/G/314554044/diabetes_project\n"
             "python scripts/experiments/run_three_version_feature_analysis.py --threads 8 --bootstrap 2000\n"
             "```\n")
    (args.outdir / "THREE_VERSION_FEATURE_ANALYSIS.md").write_text(text, encoding="utf-8")


def report_only(args):
    """Finish reporting from a completed run without fitting or bootstrapping."""
    outdir = args.outdir
    required = ["three_version_summary.csv", "shap_group_comparison.csv",
                "three_version_ap_drop_comparison.csv", "shap_clinical.csv", "shap_cdc.csv",
                "shap_meps.csv", "clinical_ablation_summary.csv", "cdc_ablation_summary.csv",
                "meps_ablation_summary.csv", "clinical_ablation_paired_bootstrap.csv",
                "cdc_ablation_paired_bootstrap.csv", "meps_ablation_paired_bootstrap.csv",
                "three_version_paired_bootstrap.csv", "three_version_oof_audit.csv", "run.json"]
    missing = [name for name in required if not (outdir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Completed run artifacts missing from {outdir}: {missing}")
    read = lambda name: pd.read_csv(outdir / name)
    version_summary = read("three_version_summary.csv")
    group_table = read("shap_group_comparison.csv")
    ap_drop = read("three_version_ap_drop_comparison.csv")
    if "MEPS AP Drop" not in ap_drop and "MEPS All-Disease AP Drop" in ap_drop:
        ap_drop = ap_drop.rename(columns={"MEPS All-Disease AP Drop": "MEPS AP Drop"})
        ap_drop.to_csv(outdir / "three_version_ap_drop_comparison.csv", index=False)
    shap_tables_global = {"Clinical-only": read("shap_clinical.csv"),
                          "CDC": read("shap_cdc.csv"),
                          "MEPS All-Disease": read("shap_meps.csv")}
    clinical_summary = read("clinical_ablation_summary.csv")
    cdc_summary = read("cdc_ablation_summary.csv")
    meps_summary = read("meps_ablation_summary.csv")
    clinical_ci = read("clinical_ablation_paired_bootstrap.csv")
    cdc_ci = read("cdc_ablation_paired_bootstrap.csv")
    meps_ci = read("meps_ablation_paired_bootstrap.csv")
    version_ci = read("three_version_paired_bootstrap.csv")
    audit_rows = read("three_version_oof_audit.csv").to_dict("records")
    write_report(args, version_summary, group_table, ap_drop, shap_tables_global,
                 cdc_ci, clinical_ci, meps_ci, version_ci, audit_rows)
    print_results(args, version_summary, shap_tables_global, clinical_summary, cdc_summary,
                  meps_summary, clinical_ci, cdc_ci, meps_ci, version_ci)


def run(args):
    if args.report_only:
        report_only(args)
        return
    reference, clinical, cdc, meps, meps_config = preflight(args)
    if args.audit_only:
        print(f"[Audit] {len(reference):,} encounters; {reference.patient_nbr.nunique():,} patients; "
              "clinical, CDC-CatBoost and MEPS OOF match the same five folds", flush=True)
        return
    args.outdir.mkdir(parents=True, exist_ok=True)
    hospital, hgb_columns = hospital_frame(args, reference)
    cat_clinical, categorical = prepare_features(args, reference)["append"]
    if len(hgb_columns) != 49 or len(cat_clinical.columns) != 49:
        raise ValueError("Expected 49 UCI fields for both clinical branches")
    cdc_score, cdc_teacher_audit = cdc_catboost_proxy(args, hospital)
    cat_cdc = cat_clinical.copy()
    cat_cdc["cdc_poor_health"] = cdc_score
    choices = selected_catboost_trials(args.catboost_trials)
    expected = {"Clinical-only": clinical[CLINICAL].to_numpy(dtype=float),
                "CDC": cdc[CDC].to_numpy(dtype=float),
                "MEPS All-Disease": meps[MEPS_MODEL].to_numpy(dtype=float)}
    oof_clinical = reference[KEYS].copy()
    oof_cdc = reference[KEYS].copy()
    oof_clinical["A0_full"] = expected["Clinical-only"]
    oof_cdc["A0_full"] = expected["CDC"]
    oof_cdc["A5_no_cdc_poor_health"] = expected["Clinical-only"]
    shap_tables = {"Clinical-only": [], "CDC": [], "MEPS All-Disease": []}
    shap_tables["MEPS All-Disease"] = [pd.read_csv(args.meps_result_dir / "shap_by_fold.csv")]
    sample_ids, hgb_choices, audit_rows = [], [], []

    for fold in range(1, 6):
        test = reference.Fold.eq(fold).to_numpy()
        n_test = int(test.sum())
        chosen = np.sort(np.random.default_rng(args.seed + fold * 100).choice(n_test, 1000, replace=False))
        samples = reference.loc[test, KEYS].iloc[chosen].copy()
        sample_ids.append(samples)
        for version, frame, saved_cat, saved_blend in (
            ("Clinical-only", cat_clinical, clinical.catboost_raw_plus_ccs.to_numpy(dtype=float),
             clinical[CLINICAL].to_numpy(dtype=float)),
            ("CDC", cat_cdc, 2 * cdc[CDC].to_numpy(dtype=float) - clinical.ccs_only_hgb.to_numpy(dtype=float),
             cdc[CDC].to_numpy(dtype=float)),
        ):
            columns = frame.columns.tolist()
            model, risk = catboost_fit(frame, categorical, columns, reference, fold, choices, args)
            discrepancy = float(np.max(np.abs(risk - saved_cat[test])))
            if discrepancy > 1e-8:
                (args.outdir / "verification_error.json").write_text(json.dumps({
                    "version": version, "fold": fold, "max_abs_probability_difference": discrepancy,
                }, indent=2) + "\n")
                raise ValueError(f"{version} CatBoost refit differs from saved OOF on fold {fold}: {discrepancy}")
            shap = catboost_shap_sample(model, frame.loc[test, columns].reset_index(drop=True),
                                        categorical, 1000, args.seed + fold * 100)
            shap.insert(0, "Fold", fold)
            shap_tables[version].append(shap)
            audit_rows.append({"Version": version, "Fold": fold, "Encounters": n_test,
                               "Patients": int(reference.loc[test, "patient_nbr"].nunique()),
                               "Refit_CatBoost_MaxAbsDiff": discrepancy,
                               "Full_Ensemble_AP": float(average_precision_score(
                                   reference.loc[test, "y_true"], saved_blend[test]))})
            print(f"[Fold {fold}] {version} full CatBoost OOF max difference={discrepancy:.3g}", flush=True)

        for name, remove in DIAG_ABLATIONS.items():
            hgb_columns_ablated = [column for column in hgb_columns if column not in remove]
            hgb_risk, selection = hgb_ablation(hospital, hgb_columns_ablated, reference, fold, args)
            hgb_choices.append({"Ablation": name, **selection})
            for version, frame, output in (("Clinical-only", cat_clinical, oof_clinical),
                                           ("CDC", cat_cdc, oof_cdc)):
                columns = [column for column in frame if column not in remove]
                _, cat_risk = catboost_fit(frame, categorical, columns, reference, fold, choices, args)
                output.loc[test, name] = 0.5 * (hgb_risk + cat_risk)
                print(f"[Fold {fold}] {version} {name} completed", flush=True)
        oof_clinical.loc[test].to_csv(args.outdir / f"clinical_oof_fold_{fold}.csv.gz", index=False)
        oof_cdc.loc[test].to_csv(args.outdir / f"cdc_oof_fold_{fold}.csv.gz", index=False)
        pd.DataFrame(hgb_choices).to_csv(args.outdir / "hgb_ablation_selections.csv", index=False)

    clinical_names = ["A0_full", *DIAG_ABLATIONS]
    cdc_names = [*clinical_names, "A5_no_cdc_poor_health"]
    if oof_clinical[clinical_names].isna().any().any() or oof_cdc[cdc_names].isna().any().any():
        raise ValueError("Incomplete clinical or CDC ablation OOF")
    oof_clinical.to_csv(args.outdir / "clinical_ablation_oof_all.csv.gz", index=False)
    oof_cdc.to_csv(args.outdir / "cdc_ablation_oof_all.csv.gz", index=False)
    pd.concat(sample_ids, ignore_index=True).to_csv(args.outdir / "shap_sample_encounters.csv.gz", index=False)
    pd.DataFrame(audit_rows).to_csv(args.outdir / "three_version_oof_audit.csv", index=False)
    clinical_predictions = {name: oof_clinical[name].to_numpy(dtype=float) for name in clinical_names}
    cdc_predictions = {name: oof_cdc[name].to_numpy(dtype=float) for name in cdc_names}
    clinical_summary = metric_tables(reference, clinical_predictions, args.outdir, "clinical_ablation")
    cdc_summary = metric_tables(reference, cdc_predictions, args.outdir, "cdc_ablation")
    clinical_ci = paired_comparisons(reference, clinical_predictions,
        [("A0_full", name) for name in clinical_names[1:]], args.outdir,
        "clinical_ablation_paired_bootstrap.csv", args.bootstrap, args.seed)
    cdc_ci = paired_comparisons(reference, cdc_predictions,
        [("A0_full", name) for name in cdc_names[1:]], args.outdir,
        "cdc_ablation_paired_bootstrap.csv", args.bootstrap, args.seed)
    meps_summary = pd.read_csv(args.meps_result_dir / "ablation_summary.csv")
    meps_ci = pd.read_csv(args.meps_result_dir / "ablation_paired_bootstrap.csv")
    shutil.copyfile(args.meps_result_dir / "ablation_summary.csv", args.outdir / "meps_ablation_summary.csv")
    shutil.copyfile(args.meps_result_dir / "ablation_paired_bootstrap.csv",
                    args.outdir / "meps_ablation_paired_bootstrap.csv")
    shap_tables_global, group_table = save_shap_comparison(shap_tables, args.outdir)
    version_summary = metric_tables(reference, expected, args.outdir, "three_version")
    version_summary = version_summary.rename(columns={"Model": "Version"})
    version_summary.to_csv(args.outdir / "three_version_summary.csv", index=False)
    version_ci = paired_comparisons(reference, expected,
        [("CDC", "Clinical-only"), ("MEPS All-Disease", "Clinical-only"),
         ("MEPS All-Disease", "CDC")], args.outdir,
        "three_version_paired_bootstrap.csv", args.bootstrap, args.seed)

    lookups = {"Clinical-only": clinical_summary.set_index("Model"),
               "CDC": cdc_summary.set_index("Model"),
               "MEPS All-Disease": meps_summary.set_index("Model")}
    map_meps = {**{name: name for name in DIAG_ABLATIONS},
                "External feature(s)": "A7_no_meps_features"}
    comparison_rows = []
    for name in [*DIAG_ABLATIONS, "External feature(s)"]:
        row = {"Ablation": name}
        for version, lookup in lookups.items():
            mapped = (map_meps[name] if version == "MEPS All-Disease" else
                      "A5_no_cdc_poor_health" if version == "CDC" and name == "External feature(s)" else name)
            key = "MEPS AP Drop" if version == "MEPS All-Disease" else f"{version} AP Drop"
            row[key] = (float(lookup.loc["A0_full", "PR_AUC_mean"] - lookup.loc[mapped, "PR_AUC_mean"])
                        if mapped in lookup.index else np.nan)
        comparison_rows.append(row)
    ap_drop = pd.DataFrame(comparison_rows)
    ap_drop.to_csv(args.outdir / "three_version_ap_drop_comparison.csv", index=False)
    (args.outdir / "run.json").write_text(json.dumps({
        "seed": args.seed, "folds": 5, "patients": int(reference.patient_nbr.nunique()),
        "encounters": len(reference), "shap_sample_per_fold": args.shap_sample,
        "bootstrap": args.bootstrap, "teacher": "CDC CatBoost, not historical XGBoost",
        "cdc_teacher_audit": cdc_teacher_audit,
        "hgb_selection": "original patient-disjoint inner 20% AP selection, each ablation",
        "catboost_selection": "saved outer-training choices; fixed across variants",
        "threshold": "top 10% risk per held-out fold",
        "source_paths": {name: str(getattr(args, name).resolve()) for name in
                         ("reference_oof", "clinical_oof", "cdc_oof", "meps_oof", "meps_result_dir",
                          "hospital", "ccs_file", "cdc_data", "catboost_trials")},
        "cdc_diagnosis_ablation_scope": "direct UCI diagnosis fields only; CDC high-BP/high-chol proxy remains",
        "reused_meps_shap_and_ablation": True,
        "meps_refit_max_difference": meps_config["A0_A7_verification"]["A0_refit_max_abs_diff"],
    }, indent=2) + "\n", encoding="utf-8")
    write_report(args, version_summary, group_table, ap_drop, shap_tables_global,
                 cdc_ci, clinical_ci, meps_ci, version_ci, audit_rows)
    print_results(args, version_summary, shap_tables_global, clinical_summary, cdc_summary,
                  meps_summary, clinical_ci, cdc_ci, meps_ci, version_ci)


def print_results(args, version_summary, shap_tables_global, clinical_summary, cdc_summary,
                  meps_summary, clinical_ci, cdc_ci, meps_ci, version_ci):
    for version, table in shap_tables_global.items():
        print(f"\n{version} Top 10 SHAP\n" + table.head(10)[["Rank", "Feature", "MeanAbsSHAP_logodds"]].to_string(index=False), flush=True)
        external = table.loc[table.Group.eq("External")]
        if len(external):
            print(f"{version} external SHAP ranks\n" + external[["Rank", "Feature", "MeanAbsSHAP_logodds"]].to_string(index=False), flush=True)
    for version, summary, ci in (("Clinical-only", clinical_summary, clinical_ci),
                                 ("CDC", cdc_summary, cdc_ci),
                                 ("MEPS All-Disease", meps_summary, meps_ci)):
        print(f"\n{version} ablation AP / AP drop\n", flush=True)
        baseline_ap = summary.set_index("Model").loc["A0_full", "PR_AUC_mean"]
        print(summary[["Model", "PR_AUC_mean"]].assign(AP_Drop=lambda x: baseline_ap - x.PR_AUC_mean).to_string(index=False), flush=True)
        print(ci[["Control", "Delta_PR_AUC", "PR_AUC_CI95_Lower", "PR_AUC_CI95_Upper"]].to_string(index=False), flush=True)
        positive = ci.loc[ci.PR_AUC_CI95_Lower.gt(0), "Control"].tolist()
        print(f"AP-drop CI fully above zero: {positive if positive else 'none'}", flush=True)
    print("\nThree-version AP / metrics\n" + version_summary.to_string(index=False), flush=True)
    print("\nThree-version external AP comparison\n" + version_ci[["Treatment", "Control", "Delta_PR_AUC", "PR_AUC_CI95_Lower", "PR_AUC_CI95_Upper"]].to_string(index=False), flush=True)
    for version in ("CDC", "MEPS All-Disease"):
        contrast = version_ci.loc[version_ci.Treatment.eq(version) &
                                  version_ci.Control.eq("Clinical-only")].iloc[0]
        external = shap_tables_global[version].loc[lambda x: x.Group.eq("External")]
        if len(external) and contrast.PR_AUC_CI95_Lower <= 0 <= contrast.PR_AUC_CI95_Upper:
            print(f"{version}: external features have SHAP attribution, but paired AP gain "
                  "versus Clinical-only is not established (95% CI includes zero).", flush=True)
    print("\nPPT: use shap_three_models.png, three_version_summary.csv, and three_version_ap_drop_comparison.csv; "
          "SHAP attribution alone does not establish external AP gain.", flush=True)
    print(f"Saved to {args.outdir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hospital", type=Path, default=ROOT / "data/raw/uci/diabetic_data.csv")
    parser.add_argument("--ccs-file", type=Path, default=ROOT / "data/raw/ahrq/Single_Level_CCS_2015.zip")
    parser.add_argument("--cdc-data", type=Path, default=ROOT / "data/raw/cdc/diabetes_012_health_indicators_BRFSS2015.csv")
    parser.add_argument("--reference-oof", type=Path, default=ROOT / "results/meps_event_ccs_group_hgb_seed777/oof_all.csv")
    parser.add_argument("--clinical-oof", type=Path, default=ROOT / "results/ccs_catboost_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--cdc-oof", type=Path, default=ROOT / "results/ccs_cdc_catboost_teacher_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--meps-oof", type=Path, default=ROOT / "results/meps_all_disease_30d_transfer_seed777/oof_all.csv.gz")
    parser.add_argument("--meps-result-dir", type=Path, default=ROOT / "results/final_feature_importance_ablation_seed777")
    parser.add_argument("--catboost-trials", type=Path, default=ROOT / "results/ccs_catboost_5fold_seed777/catboost_inner_trials.csv")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/final_feature_importance_ablation_seed777/three_version_comparison")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--min-frequency", type=int, default=100)
    parser.add_argument("--shap-sample", type=int, default=1000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--report-only", action="store_true",
                        help="Finish report and terminal summary from completed artifacts; no training or bootstrap")
    args = parser.parse_args()
    args.cdc = args.cdc_data  # Existing CatBoost teacher helper expects this argument.
    run(args)


if __name__ == "__main__":
    main()
