#!/usr/bin/env python3
"""XGBoost on Rajpoot's 46 discharge fields with this project's fixed five folds.

Rajpoot's reproduction specifies the feature recoding, but no XGBoost model.
The XGBoost recipe here follows this project's unweighted XGB baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from diabetes_project.features import make_preprocessor  # noqa: E402
from diabetes_project.paper_comparison import make_paper_catboost_features, top_fraction_metrics  # noqa: E402
from run_xgb_5fold_recheck import read_split  # noqa: E402


def model(args, trees, early_stopping=False):
    settings = dict(
        n_estimators=trees, max_depth=args.max_depth,
        learning_rate=args.learning_rate, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=3, reg_lambda=1, scale_pos_weight=1,
        objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
        device=args.device, random_state=args.seed, n_jobs=args.threads,
    )
    if early_stopping:
        settings["early_stopping_rounds"] = args.early_stopping_rounds
    return XGBClassifier(**settings)


def run(args):
    cohort, folds = read_split(args.input, args.reference_oof)
    frame, _ = make_paper_catboost_features(cohort, raw_icd=False)
    features = list(frame)
    labels = cohort.target.to_numpy(dtype=int)
    patients = cohort.patient_nbr.to_numpy()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rows, predictions, choices = [], [], []
    for fold in range(1, 6):
        outer = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        inner_rel, val_rel = next(GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=args.seed + fold,
        ).split(frame.iloc[outer], labels[outer], groups=patients[outer]))
        inner, val = outer[inner_rel], outer[val_rel]
        if set(patients[inner]) & set(patients[val]) or set(patients[outer]) & set(patients[test]):
            raise ValueError("Patient overlap between training, validation or test")

        inner_prep = make_preprocessor(frame.iloc[inner], features)
        x_inner = inner_prep.fit_transform(frame.iloc[inner])
        x_val = inner_prep.transform(frame.iloc[val])
        tuning = model(args, args.max_trees, early_stopping=True)
        tuning.fit(x_inner, labels[inner], eval_set=[(x_val, labels[val])], verbose=False)
        trees = int(tuning.best_iteration) + 1
        val_ap = float(average_precision_score(labels[val], tuning.predict_proba(x_val)[:, 1]))

        outer_prep = make_preprocessor(frame.iloc[outer], features)
        x_outer = outer_prep.fit_transform(frame.iloc[outer])
        x_test = outer_prep.transform(frame.iloc[test])
        final = model(args, trees)
        final.fit(x_outer, labels[outer], verbose=False)
        probability = final.predict_proba(x_test)[:, 1]
        metrics = top_fraction_metrics(labels[test], probability, fraction=0.10)
        rows.append({"Fold": fold, **metrics})
        choices.append({"Fold": fold, "Trees": trees, "InnerValidation_AP": val_ap,
                        "InnerTrainRows": len(inner), "ValidationRows": len(val),
                        "OuterTrainRows": len(outer), "TestRows": len(test)})
        predictions.append(pd.DataFrame({
            "encounter_id": cohort.encounter_id.iloc[test].to_numpy(),
            "patient_nbr": patients[test], "y_true": labels[test],
            "Fold": fold, "probability": probability,
        }))
        print(f"[Fold {fold}] AP={metrics['PR_AUC']:.6f} AUROC={metrics['AUROC']:.6f} trees={trees}", flush=True)
        pd.DataFrame(rows).to_csv(args.outdir / "fold_metrics.csv", index=False)
        pd.DataFrame(choices).to_csv(args.outdir / "selections.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(args.outdir / "oof_all.csv.gz", index=False)

    fold_metrics = pd.DataFrame(rows)
    oof = pd.concat(predictions, ignore_index=True)
    summary = pd.DataFrame([{
        "Model": "rajpoot_46_family_xgb", "Folds": 5,
        "PR_AUC_mean": fold_metrics.PR_AUC.mean(),
        "PR_AUC_std": fold_metrics.PR_AUC.std(ddof=1),
        "AUROC_mean": fold_metrics.AUROC.mean(),
        "Precision_mean": fold_metrics.Precision.mean(),
        "Recall_mean": fold_metrics.Recall.mean(),
        "F1_mean": fold_metrics.F1_score.mean(),
        "Brier_mean": fold_metrics.Brier_Score.mean(),
        "Pooled_PR_AUC": average_precision_score(oof.y_true, oof.probability),
    }])
    summary.to_csv(args.outdir / "summary.csv", index=False)
    metadata = {
        "cohort_rows": len(cohort), "patients": int(cohort.patient_nbr.nunique()),
        "seed": args.seed, "reference_oof": str(args.reference_oof.resolve()),
        "input": str(args.input.resolve()), "features": features,
        "diagnosis": "diag_1, diag_2, diag_3 recoded to Rajpoot ICD-9 families",
        "preprocessing": "missing categorical values use __MISSING__; train-fold-only one-hot vocabulary, numeric median/scale",
        "model": "unweighted XGBoost with patient-disjoint inner validation for early stopping; outer-train refit",
        "model_settings": {"max_trees": args.max_trees, "max_depth": args.max_depth,
                           "learning_rate": args.learning_rate,
                           "early_stopping_rounds": args.early_stopping_rounds,
                           "device": args.device, "threads": args.threads},
        "threshold_policy": "top 10% risk in each outer test fold",
        "primary_metric": "sklearn.metrics.average_precision_score; five-fold arithmetic mean",
    }
    (args.outdir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/uci/diabetic_data.csv")
    parser.add_argument("--reference-oof", type=Path,
                        default=ROOT / "results/meps_ccs_group_hgb_seed777/oof_all.csv")
    parser.add_argument("--outdir", type=Path,
                        default=ROOT / "results/rajpoot_feature_xgb_5fold_seed777")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--max-trees", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--early-stopping-rounds", type=int, default=30)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.seed != 777:
        parser.error("The fixed reference folds use seed 777; keep --seed 777 for this comparison")
    run(args)


if __name__ == "__main__":
    main()
