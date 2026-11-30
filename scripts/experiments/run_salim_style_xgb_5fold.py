#!/usr/bin/env python3
"""Salim-inspired XGBoost on the project's fixed patient-disjoint UCI folds.

The publication gives preprocessing categories and a three-fold tuning method,
but does not release source code, exact mapping tables, or grid values. This
script records its explicit approximations and must not be cited as an exact
reproduction of Salim and Ibrahim's published numeric results.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from diabetes_project.features import make_preprocessor  # noqa: E402
from diabetes_project.paper_comparison import make_paper_catboost_features, top_fraction_metrics  # noqa: E402
from run_xgb_5fold_recheck import read_split  # noqa: E402

PAPER = "https://doi.org/10.3390/healthcare14091185"
DIAG = ("diag_1", "diag_2", "diag_3")


def diagnostic_flags(cohort):
    codes = cohort.loc[:, DIAG].copy()
    numeric = pd.DataFrame(index=cohort.index)
    for column in DIAG:
        numeric[column] = pd.to_numeric(codes[column].astype(str).str.strip(), errors="coerce")
    groups = {
        "circulatory": (390, 460), "respiratory": (460, 520),
        "digestive": (520, 580), "diabetes": (250, 251),
        "injury": (800, 1000), "cancer": (140, 240),
    }
    result = pd.DataFrame(index=cohort.index)
    matched = np.zeros((len(cohort), len(DIAG)), dtype=bool)
    for name, (low, high) in groups.items():
        present = numeric.ge(low) & numeric.lt(high)
        result[f"has_{name}"] = present.any(axis=1).astype(int)
        matched |= present.to_numpy()
    valid = codes.notna() & codes.astype(str).ne("") & codes.astype(str).ne("?")
    result["has_other_diagnosis"] = (valid.to_numpy() & ~matched).any(axis=1).astype(int)
    return result


def build_base(cohort):
    frame, _ = make_paper_catboost_features(cohort, raw_icd=True)
    frame = frame.drop(columns=["payer_code", *DIAG])
    frame = pd.concat([frame, diagnostic_flags(cohort)], axis=1)
    # The paper names these groups but does not publish the complete ID mapping.
    admission = pd.to_numeric(cohort.admission_type_id, errors="coerce")
    frame["admission_type_id"] = admission.map({1: "Emergency", 2: "Urgent", 3: "Elective"}).fillna("Other")
    disposition = pd.to_numeric(cohort.discharge_disposition_id, errors="coerce")
    frame["discharge_disposition_id"] = np.select(
        [disposition.isin([1, 6, 8]), disposition.isin([11, 13, 14, 19, 20, 21])],
        ["Home", "Expired"], default="Transfer_or_other",
    )
    source = pd.to_numeric(cohort.admission_source_id, errors="coerce")
    frame["admission_source_id"] = np.select(
        [source.eq(7), source.isin([1, 2, 3]), source.isin([4, 5, 6, 10, 18, 19, 20, 21, 22, 23, 24, 25, 26])],
        ["Emergency Room", "Physician Referral", "Transfer"], default="Other",
    )
    return frame


def specialist_frame(frame, fit_index):
    output = frame.copy()
    top = (output.iloc[fit_index].medical_specialty.value_counts()
           .head(10).index)
    output["medical_specialty"] = output.medical_specialty.where(
        output.medical_specialty.isin(top), "Other")
    return output


def xgb(args, params, weight):
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        device=args.device, random_state=args.seed, n_jobs=args.threads,
        scale_pos_weight=weight, **params,
    )


def run(args):
    cohort, folds = read_split(args.input, args.reference_oof)
    frame = build_base(cohort)
    labels = cohort.target.to_numpy(dtype=int)
    patients = cohort.patient_nbr.to_numpy()
    args.outdir.mkdir(parents=True, exist_ok=True)
    grid = [dict(n_estimators=n, max_depth=d, learning_rate=lr) for n, d, lr in
            itertools.product((200, 400), (3, 5), (0.05, 0.1))]
    rows, predictions, selections = [], [], []
    for fold in range(1, 6):
        outer = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        inner_splits = list(StratifiedGroupKFold(
            n_splits=3, shuffle=True, random_state=args.seed + fold,
        ).split(frame.iloc[outer], labels[outer], patients[outer]))
        transformed = []
        for train_rel, val_rel in inner_splits:
            train, val = outer[train_rel], outer[val_rel]
            if set(patients[train]) & set(patients[val]):
                raise ValueError("Inner patient overlap")
            fit_frame = specialist_frame(frame, train)
            prep = make_preprocessor(fit_frame.iloc[train], list(fit_frame))
            x_train = prep.fit_transform(fit_frame.iloc[train])
            x_val = prep.transform(fit_frame.iloc[val])
            weight = float(np.sum(labels[train] == 0) / np.sum(labels[train] == 1))
            transformed.append((x_train, labels[train], x_val, labels[val], weight))
        trial_rows = []
        for params in grid:
            scores = []
            for x_train, y_train, x_val, y_val, weight in transformed:
                candidate = xgb(args, params, weight)
                candidate.fit(x_train, y_train, verbose=False)
                scores.append(roc_auc_score(y_val, candidate.predict_proba(x_val)[:, 1]))
            trial_rows.append({"Fold": fold, **params, "InnerAUROC": float(np.mean(scores))})
        best = max(trial_rows, key=lambda r: r["InnerAUROC"])
        pd.DataFrame(trial_rows).to_csv(args.outdir / f"inner_trials_fold_{fold}.csv", index=False)
        params = {name: best[name] for name in ("n_estimators", "max_depth", "learning_rate")}
        outer_frame = specialist_frame(frame, outer)
        prep = make_preprocessor(outer_frame.iloc[outer], list(outer_frame))
        x_outer = prep.fit_transform(outer_frame.iloc[outer])
        x_test = prep.transform(outer_frame.iloc[test])
        weight = float(np.sum(labels[outer] == 0) / np.sum(labels[outer] == 1))
        final = xgb(args, params, weight)
        final.fit(x_outer, labels[outer], verbose=False)
        probability = final.predict_proba(x_test)[:, 1]
        metrics = top_fraction_metrics(labels[test], probability)
        rows.append({"Fold": fold, **metrics})
        selections.append({"Fold": fold, **params, "InnerAUROC": best["InnerAUROC"],
                           "ScalePosWeight": weight})
        predictions.append(pd.DataFrame({
            "encounter_id": cohort.encounter_id.iloc[test].to_numpy(),
            "patient_nbr": patients[test], "y_true": labels[test],
            "Fold": fold, "probability": probability,
        }))
        print(f"[Fold {fold}] AP={metrics['PR_AUC']:.6f} AUROC={metrics['AUROC']:.6f} params={params}", flush=True)
        pd.DataFrame(rows).to_csv(args.outdir / "fold_metrics.csv", index=False)
        pd.DataFrame(selections).to_csv(args.outdir / "selections.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(args.outdir / "oof_all.csv.gz", index=False)
    table = pd.DataFrame(rows)
    oof = pd.concat(predictions, ignore_index=True)
    summary = pd.DataFrame([{
        "Model": "salim_style_xgb_approximation", "Folds": 5,
        "PR_AUC_mean": table.PR_AUC.mean(), "PR_AUC_std": table.PR_AUC.std(ddof=1),
        "AUROC_mean": table.AUROC.mean(), "Precision_mean": table.Precision.mean(),
        "Recall_mean": table.Recall.mean(), "F1_mean": table.F1_score.mean(),
        "Brier_mean": table.Brier_Score.mean(),
        "Pooled_PR_AUC": average_precision_score(oof.y_true, oof.probability),
    }])
    summary.to_csv(args.outdir / "summary.csv", index=False)
    (args.outdir / "run.json").write_text(json.dumps({
        "source": PAPER, "status": "paper-derived approximation; original code and exact grid/mapping unavailable",
        "cohort_rows": len(cohort), "patients": int(cohort.patient_nbr.nunique()),
        "reference_oof": str(args.reference_oof.resolve()), "seed": args.seed,
        "features": list(frame), "feature_count": len(frame.columns),
        "feature_gap": "Article reports 55 predictors; this documented approximation has a different count",
        "grid": grid, "inner_selection": "three-fold StratifiedGroupKFold, mean AUROC",
        "weight": "negatives / positives in each training partition",
        "threshold": "top 10 percent per outer test fold", "device": args.device,
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/uci/diabetic_data.csv")
    parser.add_argument("--reference-oof", type=Path,
                        default=ROOT / "results/meps_ccs_group_hgb_seed777/oof_all.csv")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/salim_style_xgb_5fold_seed777")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.seed != 777:
        parser.error("The reference split is fixed to seed 777")
    run(args)


if __name__ == "__main__":
    main()
