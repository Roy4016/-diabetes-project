#!/usr/bin/env python3
"""Unweighted LR, RF and XGBoost with Salim-style features on fixed UCI folds.

This is a documented paper-derived approximation. Exact feature ID mappings and
the original XGBoost search grid were not released in the cited publication.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from run_salim_style_xgb_5fold import ROOT, build_base, specialist_frame
from run_xgb_5fold_recheck import read_split


def classifier(name, args, params=None):
    if name == "salim_style_lr_unweighted":
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                                  class_weight=None, random_state=args.seed)
    if name == "salim_style_rf_unweighted":
        return RandomForestClassifier(n_estimators=100, class_weight=None,
                                      random_state=args.seed, n_jobs=args.threads)
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        device=args.device, random_state=args.seed, n_jobs=args.threads,
        scale_pos_weight=1, **params,
    )


def run(args):
    cohort, folds = read_split(args.input, args.reference_oof)
    frame = build_base(cohort)
    labels = cohort.target.to_numpy(dtype=int)
    patients = cohort.patient_nbr.to_numpy()
    args.outdir.mkdir(parents=True, exist_ok=True)
    names = ("salim_style_lr_unweighted", "salim_style_rf_unweighted",
             "salim_style_xgb_unweighted")
    grid = [dict(n_estimators=n, max_depth=d, learning_rate=lr) for n, d, lr in
            itertools.product((200, 400), (3, 5), (0.05, 0.1))]
    metrics_rows, predictions, selections = [], [], []
    for fold in range(1, 6):
        outer = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        inner_splits = list(StratifiedGroupKFold(
            n_splits=3, shuffle=True, random_state=args.seed + fold,
        ).split(frame.iloc[outer], labels[outer], patients[outer]))
        inner_data = []
        for train_rel, val_rel in inner_splits:
            train, val = outer[train_rel], outer[val_rel]
            if set(patients[train]) & set(patients[val]):
                raise ValueError("Patient overlap in inner split")
            transformed = specialist_frame(frame, train)
            from diabetes_project.features import make_preprocessor
            prep = make_preprocessor(transformed.iloc[train], list(transformed))
            x_train = prep.fit_transform(transformed.iloc[train])
            x_val = prep.transform(transformed.iloc[val])
            inner_data.append((x_train, labels[train], x_val, labels[val]))
        trials = []
        for params in grid:
            scores = []
            for x_train, y_train, x_val, y_val in inner_data:
                model = classifier("salim_style_xgb_unweighted", args, params)
                model.fit(x_train, y_train, verbose=False)
                scores.append(roc_auc_score(y_val, model.predict_proba(x_val)[:, 1]))
            trials.append({"Fold": fold, **params, "InnerAUROC": float(np.mean(scores))})
        best = max(trials, key=lambda item: item["InnerAUROC"])
        pd.DataFrame(trials).to_csv(args.outdir / f"xgb_inner_trials_fold_{fold}.csv", index=False)
        selections.append(best)

        transformed = specialist_frame(frame, outer)
        from diabetes_project.features import make_preprocessor
        prep = make_preprocessor(transformed.iloc[outer], list(transformed))
        x_outer = prep.fit_transform(transformed.iloc[outer])
        x_test = prep.transform(transformed.iloc[test])
        for name in names:
            params = {key: best[key] for key in ("n_estimators", "max_depth", "learning_rate")} if name.endswith("xgb_unweighted") else None
            model = classifier(name, args, params)
            if name.endswith("xgb_unweighted"):
                model.fit(x_outer, labels[outer], verbose=False)
            else:
                model.fit(x_outer, labels[outer])
            probability = model.predict_proba(x_test)[:, 1]
            from diabetes_project.paper_comparison import top_fraction_metrics
            metrics = top_fraction_metrics(labels[test], probability)
            metrics_rows.append({"Model": name, "Fold": fold, **metrics})
            predictions.append(pd.DataFrame({
                "encounter_id": cohort.encounter_id.iloc[test].to_numpy(),
                "patient_nbr": patients[test], "y_true": labels[test],
                "Fold": fold, "Model": name, "probability": probability,
            }))
            print(f"[Fold {fold}] {name} AP={metrics['PR_AUC']:.6f} AUROC={metrics['AUROC']:.6f}", flush=True)
        pd.DataFrame(metrics_rows).to_csv(args.outdir / "fold_metrics.csv", index=False)
        pd.DataFrame(selections).to_csv(args.outdir / "xgb_selections.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(args.outdir / "oof_all.csv.gz", index=False)
    table = pd.DataFrame(metrics_rows)
    oof = pd.concat(predictions, ignore_index=True)
    summary = table.groupby("Model", as_index=False).agg(
        Folds=("Fold", "nunique"), PR_AUC_mean=("PR_AUC", "mean"),
        PR_AUC_std=("PR_AUC", "std"), AUROC_mean=("AUROC", "mean"),
        Precision_mean=("Precision", "mean"), Recall_mean=("Recall", "mean"),
        F1_mean=("F1_score", "mean"), Brier_mean=("Brier_Score", "mean"),
    )
    pooled = oof.groupby("Model").apply(
        lambda group: average_precision_score(group.y_true, group.probability),
        include_groups=False,
    ).rename("Pooled_PR_AUC")
    summary = summary.join(pooled, on="Model")
    summary.to_csv(args.outdir / "summary.csv", index=False)
    (args.outdir / "run.json").write_text(json.dumps({
        "status": "paper-derived approximation, not exact Salim/Ibrahim reproduction",
        "source": "https://doi.org/10.3390/healthcare14091185",
        "class_weight": "none for LR and RF; XGBoost scale_pos_weight=1",
        "cohort_rows": len(cohort), "patients": int(cohort.patient_nbr.nunique()),
        "reference_oof": str(args.reference_oof.resolve()), "seed": args.seed,
        "features": list(frame), "feature_count": len(frame.columns),
        "known_gap": "Paper states 55 predictors but does not release exact mappings/grid; this implementation has a different count",
        "xgb_grid": grid, "xgb_selection": "three-fold patient-disjoint inner AUROC",
        "lr": "LogisticRegression(C=1, lbfgs, max_iter=1000)",
        "rf": "RandomForestClassifier(n_estimators=100, sklearn defaults otherwise)",
        "threshold": "top 10 percent of risk per outer test fold",
        "device": args.device,
    }, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/uci/diabetic_data.csv")
    parser.add_argument("--reference-oof", type=Path,
                        default=ROOT / "results/meps_ccs_group_hgb_seed777/oof_all.csv")
    parser.add_argument("--outdir", type=Path,
                        default=ROOT / "results/salim_style_unweighted_5fold_seed777")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.seed != 777:
        parser.error("The reference split is fixed to seed 777")
    run(args)


if __name__ == "__main__":
    main()
