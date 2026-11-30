#!/usr/bin/env python3
"""Final MEPS CatBoost SHAP, retraining ablations, and component comparison.

Uses the original seed-777 patient-disjoint outer folds. Full and clinical-only
OOF predictions are verified and reused. A1-A6 retrain affected UCI branches;
A7 reuses the genuine prior no-MEPS CatBoost training. No test-label selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.meps_30d_transfer import (  # noqa: E402
    common_matrix_meps, common_matrix_uci, group_support, load_events,
)
from diabetes_project.paper_comparison import (  # noqa: E402
    catboost_shap_sample, top_fraction_metrics,
)
from analyze_diagnosis_raw_ccs_5fold import bootstrap_metrics  # noqa: E402
from run_ccs_catboost_5fold import prepare_features  # noqa: E402
from run_ccs_ensemble_imbalance_5fold import aligned_baseline, selected_catboost_trials  # noqa: E402
from run_dual_external_meps_nhanes import hospital_frame, load_reference  # noqa: E402
from run_meps_30d_joint_transfer import fit_meps_teacher  # noqa: E402
from run_nested_hgb_blend import choose_hgb, encode_frames, hgb_model  # noqa: E402
from run_paper_fair_comparison import fit_catboost  # noqa: E402
from run_cms_meps_cdc_catboost import aligned_saved  # noqa: E402

KEYS = ["encounter_id", "patient_nbr", "y_true", "Fold"]
RAW_DIAG = ["diag_1", "diag_2", "diag_3"]
CCS_DIAG = ["ccs_diag_1", "ccs_diag_2", "ccs_diag_3"]
MEPS = ["meps_30d_teacher_risk", "meps_ccs_log_support"]
ABLATIONS = {
    "A1_no_number_inpatient": {"hgb_remove": ["number_inpatient"], "cat_remove": ["number_inpatient"]},
    "A2_no_raw_diagnoses": {"hgb_remove": RAW_DIAG, "cat_remove": RAW_DIAG},
    "A3_no_ccs_diagnoses": {"hgb_remove": CCS_DIAG,
                              "cat_remove": CCS_DIAG + ["meps_ccs_log_support"],
                              "diagnosis_free_meps_teacher": True},
    "A4_no_raw_or_ccs_diagnoses": {"hgb_remove": RAW_DIAG + CCS_DIAG,
                                     "cat_remove": RAW_DIAG + CCS_DIAG + ["meps_ccs_log_support"],
                                     "diagnosis_free_meps_teacher": True},
    "A5_no_meps_teacher_risk": {"hgb_remove": [], "cat_remove": [MEPS[0]]},
    "A6_no_meps_ccs_log_support": {"hgb_remove": [], "cat_remove": [MEPS[1]]},
    "A7_no_meps_features": {"hgb_remove": [], "cat_remove": MEPS},
}
ALL = ["A0_full", *ABLATIONS]
COMPONENTS = {
    "HGB_Raw_CCS": "ccs_only_hgb",
    "CatBoost_Raw_CCS": "catboost_raw_plus_ccs",
    "CatBoost_Raw_CCS_MEPS": "all_disease_meps_teacher_catboost",
    "Clinical_Ensemble": "ccs_hgb_catboost_raw_plus_ccs_50",
    "MEPS_Ensemble": "all_disease_meps_teacher_hgb50",
}


def verified_saved(args, reference):
    clinical = aligned_baseline(reference, args.clinical_oof)
    external = aligned_saved(reference, args.external_oof,
                             [*COMPONENTS.values()])
    for name in ("ccs_only_hgb", "catboost_raw_plus_ccs", "ccs_hgb_catboost_raw_plus_ccs_50"):
        if not np.allclose(clinical[name], external[name], atol=1e-12, rtol=0):
            raise ValueError(f"Saved clinical and external OOF disagree for {name}")
    if not np.allclose(external.all_disease_meps_teacher_hgb50,
                       (external.ccs_only_hgb + external.all_disease_meps_teacher_catboost) / 2,
                       atol=1e-12, rtol=0):
        raise ValueError("Saved MEPS ensemble is not the fixed 50:50 blend")
    return external


def source_features(args, reference):
    hospital, hgb_columns = hospital_frame(args, reference)
    cat, categorical = prepare_features(args, reference)["append"]
    if len(hgb_columns) != 49 or len(cat.columns) != 49:
        raise ValueError("Final model must have 49 raw+CCS UCI inputs per branch")
    if not set(RAW_DIAG + CCS_DIAG).issubset(hgb_columns) or not set(RAW_DIAG + CCS_DIAG).issubset(cat):
        raise ValueError("Final raw/CCS diagnosis inputs are missing")
    events, linked, groups = load_events(args.meps_events, args.meps_event_ccs, args.top_groups)
    if events.empty or linked.empty or events.readmission_30d.nunique() != 2:
        raise ValueError("MEPS all-disease events or 30-day labels are incomplete")
    uci_common = common_matrix_uci(hospital, groups)
    meps_common, _ = common_matrix_meps(events, linked, groups)
    targets = events.readmission_30d.to_numpy(dtype=int)
    persons = events.person_key.to_numpy()
    risk, audit_full = fit_meps_teacher(meps_common, targets, persons, uci_common, args)
    support = group_support(uci_common, meps_common, groups)
    cat[MEPS[0]] = risk
    cat[MEPS[1]] = support
    shared = [column for column in meps_common if not column.startswith("group_CCS_")]
    if any(column.startswith("group_") for column in shared) or not shared:
        raise ValueError("Diagnosis-free MEPS teacher still contains CCS indicators")
    no_diag_risk, audit_no_diag = fit_meps_teacher(
        meps_common[shared], targets, persons, uci_common[shared], args,
    )
    if not np.isfinite(cat[MEPS].to_numpy(dtype=float)).all() or not np.isfinite(no_diag_risk).all():
        raise ValueError("Nonfinite MEPS teacher features")
    audit = {"events": len(events), "people": int(events.person_key.nunique()),
             "positives": int(targets.sum()), "linked_ccs": len(linked), "groups": len(groups),
             "teacher_validation": audit_full, "diagnosis_free_teacher_validation": audit_no_diag,
             "diagnosis_free_teacher_inputs": shared}
    return hospital, hgb_columns, cat, categorical, no_diag_risk, audit


def feature_sets(hgb_columns, cat_columns):
    output = {"A0_full": {"hgb": hgb_columns, "catboost": cat_columns}}
    for name, policy in ABLATIONS.items():
        hgb = [column for column in hgb_columns if column not in policy["hgb_remove"]]
        cat = [column for column in cat_columns if column not in policy["cat_remove"]]
        if len(hgb) == len(hgb_columns) - len(policy["hgb_remove"]) and \
                len(cat) == len(cat_columns) - len(policy["cat_remove"]):
            output[name] = {"hgb": hgb, "catboost": cat}
        else:
            raise ValueError(f"Ablation feature definition is inconsistent for {name}")
    return output


def hgb_ablation(hospital, columns, reference, fold, args):
    outer = np.flatnonzero(reference.Fold.to_numpy() != fold)
    test = np.flatnonzero(reference.Fold.to_numpy() == fold)
    y = reference.y_true.to_numpy(dtype=int)
    patients = reference.patient_nbr.to_numpy()
    inner_rel, val_rel = next(GroupShuffleSplit(
        n_splits=1, test_size=.2, random_state=args.seed + fold,
    ).split(hospital.iloc[outer], y[outer], patients[outer]))
    inner, val = outer[inner_rel], outer[val_rel]
    if set(patients[inner]) & set(patients[val]) or set(patients[outer]) & set(patients[test]):
        raise ValueError("HGB inner or outer patient overlap")
    x_inner, x_val, _ = encode_frames(hospital.iloc[inner], hospital.iloc[val],
                                      hospital.iloc[val], columns, args.min_frequency)
    val_ap, params, iterations, _ = choose_hgb(
        x_inner, x_val, y[inner], y[val], args.seed + fold,
    )
    x_outer, _, x_test = encode_frames(hospital.iloc[outer], hospital.iloc[outer],
                                       hospital.iloc[test], columns, args.min_frequency)
    model = hgb_model(args.seed + fold, {**params, "max_iter": iterations}, early_stopping=False)
    model.fit(x_outer, y[outer])
    return model.predict_proba(x_test)[:, 1], {
        "Fold": fold, "Validation_AP": val_ap, "Iterations": iterations,
        "Parameters": json.dumps(params), "Encoded_Features": x_outer.shape[1],
    }


def catboost_fit(frame, categorical, columns, reference, fold, choices, args):
    train = reference.Fold.ne(fold).to_numpy()
    test = reference.Fold.eq(fold).to_numpy()
    model, scores = fit_catboost(
        frame.loc[train, columns].reset_index(drop=True),
        reference.loc[train, "y_true"].to_numpy(dtype=int),
        frame.loc[test, columns].reset_index(drop=True),
        [column for column in categorical if column in columns], choices.loc[fold], args,
    )
    return model, scores


def shap_group(name):
    if name in RAW_DIAG:
        return "Raw ICD-9 diagnoses"
    if name in CCS_DIAG:
        return "CCS diagnoses"
    if name in MEPS:
        return "MEPS external"
    return "Other clinical features"


def save_shap(shap_folds, outdir):
    by_fold = pd.concat(shap_folds, ignore_index=True)
    by_fold["Rank"] = by_fold.groupby("Fold").MeanAbsSHAP_logodds.rank(
        method="first", ascending=False).astype(int)
    by_fold.to_csv(outdir / "shap_by_fold.csv", index=False)
    global_rows = []
    for feature, part in by_fold.groupby("Feature", sort=False):
        weights = part.Explained_Rows.to_numpy(dtype=float)
        global_rows.append({"Feature": feature,
                            "MeanAbsSHAP_logodds": float(np.average(part.MeanAbsSHAP_logodds, weights=weights)),
                            "MeanSHAP_logodds": float(np.average(part.MeanSHAP_logodds, weights=weights)),
                            "Explained_Rows": int(weights.sum()), "Group": shap_group(feature)})
    global_table = pd.DataFrame(global_rows).sort_values("MeanAbsSHAP_logodds", ascending=False)
    global_table["Rank"] = np.arange(1, len(global_table) + 1)
    global_table.to_csv(outdir / "shap_global.csv", index=False)
    groups = global_table.groupby("Group", as_index=False).agg(
        SumMeanAbsSHAP_logodds=("MeanAbsSHAP_logodds", "sum"),
        Feature_Count=("Feature", "size"),
    )
    groups["Share_of_Total_MeanAbsSHAP"] = groups.SumMeanAbsSHAP_logodds / groups.SumMeanAbsSHAP_logodds.sum()
    groups.to_csv(outdir / "shap_feature_groups.csv", index=False)
    top = global_table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.barh(top.Feature, top.MeanAbsSHAP_logodds, color="#17648a")
    ax.set_xlabel("Mean absolute SHAP value (raw log-odds)", fontsize=13)
    ax.set_title("Final MEPS CatBoost: top 15 SHAP features", fontsize=17)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "shap_top15.png", dpi=170)
    plt.close(fig)
    return global_table, groups


def metric_tables(reference, probabilities, outdir, prefix):
    rows = []
    for name, scores in probabilities.items():
        for fold in range(1, 6):
            test = reference.Fold.eq(fold).to_numpy()
            rows.append({"Model": name, "Fold": fold,
                         **top_fraction_metrics(reference.y_true.to_numpy()[test], scores[test])})
    folds = pd.DataFrame(rows)
    folds.to_csv(outdir / f"{prefix}_fold_metrics.csv", index=False)
    summary = folds.groupby("Model", sort=False).agg(
        Folds=("Fold", "size"), PR_AUC_mean=("PR_AUC", "mean"), PR_AUC_std=("PR_AUC", "std"),
        AUROC_mean=("AUROC", "mean"), AUROC_std=("AUROC", "std"),
        Precision_mean=("Precision", "mean"), Precision_std=("Precision", "std"),
        Recall_mean=("Recall", "mean"), Recall_std=("Recall", "std"),
        F1_mean=("F1_score", "mean"), F1_std=("F1_score", "std"),
        Brier_mean=("Brier_Score", "mean"), Brier_std=("Brier_Score", "std"),
    ).reset_index()
    summary["Pooled_OOF_PR_AUC"] = [average_precision_score(reference.y_true, probabilities[name])
                                     for name in summary.Model]
    summary.to_csv(outdir / f"{prefix}_summary.csv", index=False)
    return summary


def paired_comparisons(reference, predictions, pairs, outdir, filename, reps, seed):
    observed = metric_tables(reference, predictions, outdir, "_paired_work")
    lookup = observed.set_index("Model")
    rows = []
    for treatment, control in pairs:
        rows.append({"Model": "Ensemble", "Treatment": treatment, "Control": control,
                     "Delta_PR_AUC": lookup.loc[treatment, "PR_AUC_mean"] - lookup.loc[control, "PR_AUC_mean"],
                     "Delta_AUROC": lookup.loc[treatment, "AUROC_mean"] - lookup.loc[control, "AUROC_mean"],
                     "Delta_F1": lookup.loc[treatment, "F1_mean"] - lookup.loc[control, "F1_mean"],
                     "Delta_Brier": lookup.loc[treatment, "Brier_mean"] - lookup.loc[control, "Brier_mean"]})
    table = pd.DataFrame(rows)
    namespaced = {f"Ensemble | {name}": scores for name, scores in predictions.items()}
    result = bootstrap_metrics(reference, namespaced, table, reps, seed)
    result.to_csv(outdir / filename, index=False)
    for name in ("_paired_work_fold_metrics.csv", "_paired_work_summary.csv"):
        (outdir / name).unlink()
    return result


def plot_ablation(summary, bootstrap, outdir):
    lookup = summary.set_index("Model")
    rows = []
    for name in ALL[1:]:
        row = bootstrap.loc[bootstrap.Control.eq(name)].iloc[0]
        rows.append((name, lookup.loc["A0_full", "PR_AUC_mean"] - lookup.loc[name, "PR_AUC_mean"],
                     row.PR_AUC_CI95_Lower, row.PR_AUC_CI95_Upper))
    labels, drops, low, high = zip(*rows)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    ax.barh(y, drops, color="#17648a")
    ax.errorbar(drops, y, xerr=[np.array(drops) - low, np.array(high) - drops],
                fmt="none", ecolor="#ad3b30", capsize=4)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("AP drop: full model minus ablated model (95% patient bootstrap CI)")
    ax.set_title("Final MEPS ensemble: retraining feature ablations")
    fig.tight_layout()
    fig.savefig(outdir / "ablation_ap_drop.png", dpi=170)
    plt.close(fig)


def write_report(args, summary, bootstrap, components, component_ci, shap, groups, checks, audit, features):
    def table(frame, cols):
        values = frame[cols].copy()
        for col in values.select_dtypes(include="number"):
            values[col] = values[col].map(lambda x: f"{x:.6f}" if pd.notna(x) else "")
        lines = ["| " + " | ".join(cols) + " |",
                 "| " + " | ".join("---" for _ in cols) + " |"]
        lines += ["| " + " | ".join(str(value) for value in row) + " |"
                  for row in values.itertuples(index=False, name=None)]
        return "\n".join(lines)

    metric_cols = ["Model", "PR_AUC_mean", "AUROC_mean", "Precision_mean", "Recall_mean", "F1_mean", "Brier_mean"]
    ci_cols = ["Treatment", "Control", "Delta_PR_AUC", "PR_AUC_CI95_Lower", "PR_AUC_CI95_Upper"]
    text = (
        "# Final feature importance and ablation (seed 777)\n\n"
        "UCI 99,343 encounters / 69,990 patients; patient-disjoint five outer folds. "
        "PR-AUC is sklearn average precision; six metrics are five-fold arithmetic means. "
        "Precision, recall, and F1 use the top 10% risk per outer fold. "
        "All paired intervals use 2,000 patient-within-fold bootstrap draws.\n\n"
        "## Architecture and OOF verification\n\n"
        "HGB receives 46 raw discharge fields plus 3 CCS diagnoses. CatBoost receives the same 49 UCI "
        "fields plus `meps_30d_teacher_risk` and `meps_ccs_log_support` (51 fields). "
        "Final risk is 0.5 × HGB + 0.5 × CatBoost, without recalibration. "
        f"Saved A0/AP={checks['A0_AP']:.6f}; saved A7/AP={checks['A7_AP']:.6f}. "
        f"Maximum refitted A0 CatBoost OOF probability difference: {checks['A0_refit_max_abs_diff']:.3g}. "
        "A0 and A7 use verified prior OOF, not a test-time feature deletion.\n\n"
        "## CatBoost TreeSHAP\n\n"
        "Explanations use up to 1,000 held-out encounters per fold. Native CatBoost SHAP values sum to "
        "RawFormulaVal; units are raw log-odds, not probability. This explains the CatBoost branch only. "
        "The four groups are exactly: `diag_1/2/3`; `ccs_diag_1/2/3`; the two MEPS columns; "
        "all remaining input columns. Group shares sum mean absolute SHAP, not per-person causal effects.\n\n"
        + table(shap.head(15), ["Rank", "Feature", "MeanAbsSHAP_logodds", "Group"])
        + "\n\nMEPS features regardless of rank:\n\n"
        + table(shap.loc[shap.Feature.isin(MEPS)], ["Rank", "Feature", "MeanAbsSHAP_logodds"])
        + "\n\nGroup attribution:\n\n"
        + table(groups, ["Group", "SumMeanAbsSHAP_logodds", "Share_of_Total_MeanAbsSHAP"])
        + "\n\n## Retraining feature ablation\n\n"
        "A1–A4 retrain both HGB and CatBoost. A5–A6 retrain CatBoost only; HGB is the saved full model. "
        "A7 reuses the previously trained no-MEPS CatBoost and must reproduce the clinical-only OOF. "
        "CatBoost retains the original outer-train-only selected hyperparameters in every variant; "
        "HGB repeats the original patient-disjoint inner validation and candidate selection. "
        "A2 removes raw diagnosis codes but retains their CCS representations and MEPS features. "
        "For A3/A4, removing CCS also removes `meps_ccs_log_support` and refits the MEPS teacher "
        "using only age, sex, race, and length of stay; this prevents CCS information returning through external features. "
        "`number_diagnoses` is a native UCI count, not computed from the three diagnosis code fields, "
        "and remains in A2–A4. Therefore these tests remove specified diagnosis code fields, not all "
        "possible diagnosis information. A3/A4 also change the teacher representation and should be interpreted "
        "as removing CCS and its descendants together. No UCI test labels enter tuning.\n\n"
        + table(summary, metric_cols) + "\n\nAP drop is A0 minus each ablation; positive means the ablation performed worse.\n\n"
        + table(bootstrap, ci_cols)
        + "\n\n## Ensemble component ablation (saved OOF, no retraining)\n\n"
        + table(components, metric_cols) + "\n\n" + table(component_ci, ci_cols)
        + "\n\n## Limitations\n\n"
        "SHAP attribution is neither causal effect nor retraining ablation. Small AP differences should be "
        "read with paired intervals; intervals were not adjusted for multiple comparisons. "
        "The MEPS teacher uses externally labeled events and cannot establish that its signal transports "
        "causally to UCI. A3/A4 are broader than deleting one column because CCS-dependent MEPS features "
        "must also be changed.\n\n"
        "## English slide-ready summary\n\n"
        f"- Full MEPS ensemble: five-fold AP {checks['A0_AP']:.4f}; clinical-only ensemble: {checks['A7_AP']:.4f}.\n"
        "- TreeSHAP ranks held-out CatBoost features in raw log-odds; feature removal is assessed separately by retraining.\n"
        "- Patient-level paired bootstrap intervals quantify AP changes under the fixed five-fold split.\n\n"
        "## Reproduce\n\n```bash\n"
        "cd /media/synology/G/314554044/diabetes_project\n"
        "python scripts/experiments/run_final_feature_importance_ablation.py "
        "--threads 8 --bootstrap 2000 --shap-sample 1000\n```\n"
    )
    (args.outdir / "FINAL_FEATURE_IMPORTANCE_ABLATION_REPORT.md").write_text(text, encoding="utf-8")


def run(args):
    if args.seed != 777 or args.bootstrap < 1 or args.threads < 1 or not 1 <= args.shap_sample <= 1000:
        raise ValueError("Use seed 777, positive bootstrap/threads and 1..1000 SHAP rows per fold")
    reference = load_reference(args.reference_oof)
    saved = verified_saved(args, reference)
    clinical = saved.ccs_hgb_catboost_raw_plus_ccs_50.to_numpy(dtype=float)
    full = saved.all_disease_meps_teacher_hgb50.to_numpy(dtype=float)
    def mean_ap(scores):
        return float(np.mean([average_precision_score(reference.loc[reference.Fold.eq(fold), "y_true"],
                                                    scores[reference.Fold.eq(fold).to_numpy()])
                              for fold in range(1, 6)]))
    checks = {"A0_AP": mean_ap(full), "A7_AP": mean_ap(clinical)}
    if abs(checks["A0_AP"] - .2475255471140192) > 1e-8 or \
            abs(checks["A7_AP"] - .24738777518962074) > 1e-8:
        raise ValueError(f"Saved final/clinical AP differs from expected values: {checks}")
    for path in (args.hospital, args.ccs_file, args.meps_events, args.meps_event_ccs, args.catboost_trials):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.audit_only:
        print(f"[Audit] exact OOF match; {len(reference):,} rows, {reference.patient_nbr.nunique():,} "
              f"patients; A0 AP={checks['A0_AP']:.6f}, A7 AP={checks['A7_AP']:.6f}", flush=True)
        return

    args.outdir.mkdir(parents=True, exist_ok=True)
    hospital, hgb_columns, cat, categorical, no_diag_risk, source_audit = source_features(args, reference)
    features = feature_sets(hgb_columns, cat.columns.tolist())
    (args.outdir / "feature_sets.json").write_text(json.dumps(features, indent=2) + "\n", encoding="utf-8")
    (args.outdir / "source_audit.json").write_text(json.dumps(source_audit, indent=2) + "\n", encoding="utf-8")
    cat_no_diag = cat.copy()
    cat_no_diag[MEPS[0]] = no_diag_risk
    choices = selected_catboost_trials(args.catboost_trials)
    oof = reference[KEYS].copy()
    oof["A0_full"] = full
    oof["A7_no_meps_features"] = clinical
    hgb_choices = []
    shap_folds = []
    max_refit_diff = 0.0
    y = reference.y_true.to_numpy(dtype=int)

    for fold in range(1, 6):
        test = reference.Fold.eq(fold).to_numpy()
        model, p_full = catboost_fit(cat, categorical, features["A0_full"]["catboost"],
                                     reference, fold, choices, args)
        expected_cat = saved.loc[test, "all_disease_meps_teacher_catboost"].to_numpy(dtype=float)
        difference = float(np.max(np.abs(p_full - expected_cat)))
        max_refit_diff = max(max_refit_diff, difference)
        print(f"[Fold {fold}] A0 CatBoost refit max OOF difference={difference:.3g}", flush=True)
        if difference > 1e-8:
            (args.outdir / "verification_error.json").write_text(json.dumps({
                "fold": fold, "max_abs_probability_difference": difference,
                "message": "Stop: refitted A0 differs from original final MEPS OOF",
            }, indent=2) + "\n")
            raise ValueError("A0 refit differs from saved full model; ablation cannot be compared safely")
        x_test = cat.loc[test, features["A0_full"]["catboost"]].reset_index(drop=True)
        shap = catboost_shap_sample(model, x_test, categorical, args.shap_sample,
                                    args.seed + fold * 100)
        shap.insert(0, "Fold", fold)
        shap_folds.append(shap)

        for name, policy in ABLATIONS.items():
            if name == "A7_no_meps_features":
                continue  # Saved clinical CatBoost was already trained without either MEPS feature.
            hgb_probability = saved.loc[test, "ccs_only_hgb"].to_numpy(dtype=float)
            if policy["hgb_remove"]:
                hgb_probability, selection = hgb_ablation(
                    hospital, features[name]["hgb"], reference, fold, args,
                )
                hgb_choices.append({"Ablation": name, **selection})
            frame = cat_no_diag if policy.get("diagnosis_free_meps_teacher") else cat
            _, cat_probability = catboost_fit(frame, categorical, features[name]["catboost"],
                                               reference, fold, choices, args)
            oof.loc[test, name] = 0.5 * (hgb_probability + cat_probability)
            print(f"[Fold {fold}] {name} AP={average_precision_score(y[test], oof.loc[test, name]):.6f}",
                  flush=True)
        oof.loc[test, KEYS + ALL].to_csv(args.outdir / f"ablation_oof_fold_{fold}.csv.gz", index=False)
        pd.DataFrame(hgb_choices).to_csv(args.outdir / "hgb_ablation_selections.csv", index=False)
        pd.concat(shap_folds, ignore_index=True).to_csv(args.outdir / "shap_by_fold_partial.csv", index=False)

    checks["A0_refit_max_abs_diff"] = max_refit_diff
    if oof[ALL].isna().any().any() or len(oof) != 99343 or oof.patient_nbr.nunique() != 69990:
        raise ValueError("Ablation OOF is incomplete or uses the wrong cohort")
    oof.to_csv(args.outdir / "ablation_oof_all.csv.gz", index=False)
    ablation = metric_tables(reference, {name: oof[name].to_numpy(dtype=float) for name in ALL},
                             args.outdir, "ablation")
    ablation_ci = paired_comparisons(reference,
        {name: oof[name].to_numpy(dtype=float) for name in ALL},
        [("A0_full", name) for name in ALL[1:]], args.outdir,
        "ablation_paired_bootstrap.csv", args.bootstrap, args.seed)
    ablation["AP_Drop_from_A0"] = checks["A0_AP"] - ablation.PR_AUC_mean
    ablation.to_csv(args.outdir / "ablation_summary.csv", index=False)
    plot_ablation(ablation, ablation_ci, args.outdir)

    component_predictions = {name: saved[column].to_numpy(dtype=float)
                             for name, column in COMPONENTS.items()}
    component = metric_tables(reference, component_predictions, args.outdir, "ensemble_components")
    component_pairs = [("Clinical_Ensemble", "HGB_Raw_CCS"),
                       ("Clinical_Ensemble", "CatBoost_Raw_CCS"),
                       ("MEPS_Ensemble", "CatBoost_Raw_CCS_MEPS"),
                       ("MEPS_Ensemble", "Clinical_Ensemble")]
    component_ci = paired_comparisons(reference, component_predictions, component_pairs,
                                       args.outdir, "ensemble_components_bootstrap.csv",
                                       args.bootstrap, args.seed)
    global_shap, shap_groups = save_shap(shap_folds, args.outdir)
    (args.outdir / "run.json").write_text(json.dumps({
        "seed": args.seed, "cohort_rows": len(reference), "patients": int(reference.patient_nbr.nunique()),
        "outer_folds": 5, "bootstrap": args.bootstrap, "shap_sample_per_fold": args.shap_sample,
        "source_paths": {name: str(getattr(args, name).resolve()) for name in
                         ("reference_oof", "clinical_oof", "external_oof", "hospital", "ccs_file",
                          "meps_events", "meps_event_ccs", "catboost_trials")},
        "A0_A7_verification": checks,
        "hgb_selection": "patient-disjoint inner 20%; five original candidates by AP; outer train refit",
        "catboost_selection": "saved outer-train-only raw+CCS choices, fixed across all MEPS/ablation fits",
        "threshold": "top 10% risk within each outer test fold",
        "shap_output": "CatBoost native ShapValues; raw log-odds; held-out test rows",
        "no_class_weight_or_resampling": True,
    }, indent=2) + "\n", encoding="utf-8")
    write_report(args, ablation, ablation_ci, component, component_ci,
                 global_shap, shap_groups, checks, source_audit, features)
    print("\nFinal CatBoost Top 10 SHAP\n" + global_shap.head(10).to_string(index=False), flush=True)
    print("\nMEPS feature SHAP ranks\n" + global_shap.loc[global_shap.Feature.isin(MEPS)].to_string(index=False), flush=True)
    print("\nFull and ablation AP / AP drop\n" + ablation[["Model", "PR_AUC_mean", "AP_Drop_from_A0"]].to_string(index=False), flush=True)
    print("\nAblation paired 95% CI\n" + ablation_ci[["Control", "Delta_PR_AUC", "PR_AUC_CI95_Lower", "PR_AUC_CI95_Upper"]].to_string(index=False), flush=True)
    print("\nFive ensemble components AP\n" + component[["Model", "PR_AUC_mean"]].to_string(index=False), flush=True)
    print(f"\nOOF checks: A0 AP={checks['A0_AP']:.6f}; A7 AP={checks['A7_AP']:.6f}; "
          f"A0 refit max probability difference={max_refit_diff:.3g}", flush=True)
    print("\nPPT Top 8 SHAP\n" + global_shap.head(8)[["Feature", "MeanAbsSHAP_logodds"]].to_string(index=False), flush=True)
    print("\nPPT Top 5 AP drops\n" + ablation.loc[ablation.Model.ne("A0_full")].nlargest(5, "AP_Drop_from_A0")[["Model", "AP_Drop_from_A0"]].to_string(index=False), flush=True)
    print(f"Saved to {args.outdir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hospital", type=Path, default=ROOT / "data/raw/uci/diabetic_data.csv")
    parser.add_argument("--ccs-file", type=Path, default=ROOT / "data/raw/ahrq/Single_Level_CCS_2015.zip")
    parser.add_argument("--reference-oof", type=Path, default=ROOT / "results/meps_event_ccs_group_hgb_seed777/oof_all.csv")
    parser.add_argument("--clinical-oof", type=Path, default=ROOT / "results/ccs_catboost_5fold_seed777/oof_all.csv.gz")
    parser.add_argument("--external-oof", type=Path, default=ROOT / "results/meps_all_disease_30d_transfer_seed777/oof_all.csv.gz")
    parser.add_argument("--catboost-trials", type=Path, default=ROOT / "results/ccs_catboost_5fold_seed777/catboost_inner_trials.csv")
    parser.add_argument("--meps-events", type=Path, default=ROOT / "data/processed/meps_events_all_disease_2008_2012/meps_all_disease_event_30d_model.csv")
    parser.add_argument("--meps-event-ccs", type=Path, default=ROOT / "data/processed/meps_events_all_disease_2008_2012/meps_inpatient_event_ccs.csv")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/final_feature_importance_ablation_seed777")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--teacher-iterations", type=int, default=400)
    parser.add_argument("--top-groups", type=int, default=64)
    parser.add_argument("--min-frequency", type=int, default=100)
    parser.add_argument("--shap-sample", type=int, default=1000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
